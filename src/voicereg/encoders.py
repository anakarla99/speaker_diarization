"""Frozen encoder zoo + SIZE MEASUREMENT.

Every encoder is a pretrained speaker-verification network, downloaded at a
pinned revision, put in eval mode with gradients disabled, and never
modified. Each takes 16 kHz mono windows and returns one raw (un-normalised)
embedding per window. Normalisation is a matching-time choice, not ours.

Model size is the project's independent variable, so `measure_all()`
measures it ON THIS MACHINE; nothing here is quoted from a paper.

Sources (chosen to match the requested architectures and sizes):
  WeSpeaker  (Hugging Face)  ECAPA-TDNN-512, ECAPA-TDNN-1024, ResNet34 control
  3D-Speaker (ModelScope)    Res2Net, ResNet34, ERes2Net, CAM++

Setup: see scripts/install_encoders.sh. In short, wespeaker is installed
with --no-deps (its CLI pulls in whisper, transformers, s3prl, umap, ...;
we only need the model classes) and 3D-Speaker's `speakerlab` is a pinned
clone under third_party/ (it has no setup.py; the PyPI `speakerlab` is an
unofficial fork and is NOT used).
"""

from __future__ import annotations

import copy
import csv
import datetime as dt
import importlib
import importlib.util
import io
import json
import logging
import os
import platform
import statistics
import subprocess
import sys
import time
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol, Sequence, runtime_checkable

import numpy as np

from voicereg.config import MODELS_DIR, RESULTS_DIR, SAMPLE_RATE, THIRD_PARTY_DIR, WINDOW_S

log = logging.getLogger(__name__)

THREED_SPEAKER_ENV = "VOICEREG_3DSPEAKER_DIR"


# --------------------------------------------------------------------------
# Protocol
# --------------------------------------------------------------------------


@runtime_checkable
class SpeakerEncoder(Protocol):
    name: str
    embedding_dim: int

    def embed(self, windows: np.ndarray) -> np.ndarray:
        """(n_windows, n_samples) float32 @ 16 kHz -> (n_windows, embedding_dim) float32."""
        ...


# --------------------------------------------------------------------------
# Feature front end
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Fbank:
    """Kaldi-compatible log-mel fbank + per-window mean normalisation.

    Reproduces each toolkit's own inference front end exactly, since the
    networks were trained on it:
      WeSpeaker:  waveform scaled to int16 range, Hamming window
      3D-Speaker: waveform in [-1, 1], Kaldi default (Povey) window
    Both: 80 bins, 25 ms / 10 ms, no dither, no energy, mean subtraction.
    """

    window_type: str
    int16_scale: bool
    num_mel_bins: int = 80
    frame_length_ms: float = 25.0
    frame_shift_ms: float = 10.0

    def __call__(self, windows: "torch.Tensor") -> "torch.Tensor":
        """(n, samples) -> (n, frames, num_mel_bins), on the input's device."""
        import torch
        import torchaudio.compliance.kaldi as kaldi

        feats = []
        for w in windows:
            x = w.unsqueeze(0)
            if self.int16_scale:
                x = x * 32768.0
            f = kaldi.fbank(
                x,
                num_mel_bins=self.num_mel_bins,
                frame_length=self.frame_length_ms,
                frame_shift=self.frame_shift_ms,
                dither=0.0,
                energy_floor=0.0,
                sample_frequency=SAMPLE_RATE,
                window_type=self.window_type,
                use_energy=False,
            )
            feats.append(f - f.mean(dim=0, keepdim=True))
        return torch.stack(feats)


WESPEAKER_FBANK = Fbank(window_type="hamming", int16_scale=True)
THREED_SPEAKER_FBANK = Fbank(window_type="povey", int16_scale=False)


# --------------------------------------------------------------------------
# Encoder implementation
# --------------------------------------------------------------------------


class TorchEncoder:
    """A frozen torch network behind an fbank front end. Satisfies SpeakerEncoder."""

    def __init__(self, name: str, model: "torch.nn.Module", frontend: Callable,
                 embedding_dim: int, device: str = "cpu", batch_size: int = 64) -> None:
        import torch

        self.name = name
        self.embedding_dim = embedding_dim
        self.frontend = frontend
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.model = freeze(model).to(self.device)

    def features(self, windows: np.ndarray) -> "torch.Tensor":
        import torch

        x = torch.as_tensor(np.asarray(windows, dtype=np.float32), device=self.device)
        if x.ndim != 2:
            raise ValueError(f"windows must be (n_windows, n_samples), got {tuple(x.shape)}")
        return self.frontend(x)

    def embed(self, windows: np.ndarray) -> np.ndarray:
        import torch

        windows = np.asarray(windows, dtype=np.float32)
        if windows.ndim != 2:
            raise ValueError(f"windows must be (n_windows, n_samples), got {windows.shape}")
        if len(windows) == 0:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        out = []
        with torch.inference_mode():
            for i in range(0, len(windows), self.batch_size):
                y = forward(self.model, self.features(windows[i:i + self.batch_size]))
                out.append(y.float().cpu().numpy())
        return np.concatenate(out)


def freeze(model: "torch.nn.Module") -> "torch.nn.Module":
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def forward(model: "torch.nn.Module", feats: "torch.Tensor") -> "torch.Tensor":
    y = model(feats)
    # Some WeSpeaker nets return (embed_a, embed_b); the last is the embedding.
    return y[-1] if isinstance(y, tuple) else y


# --------------------------------------------------------------------------
# Registry of pretrained checkpoints
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class EncoderSpec:
    name: str                       # stable id; used as the embedding cache key
    architecture: str
    toolkit: str                    # "wespeaker" | "3d-speaker"
    hub: str                        # "huggingface" | "modelscope"
    repo_id: str
    revision: str                   # pinned: commit hash or tag
    checkpoint_file: str
    model_class: str                # "module.path:ClassName"
    model_kwargs: dict[str, Any]
    embedding_dim: int
    frontend: Fbank
    training_data: str
    note: str = ""
    # Checkpoint keys not used at inference (the training-loss head).
    ignorable_keys: tuple[str, ...] = field(default=("projection.",))


# Order: smallest first by the intended architecture size. measure_all()
# re-sorts by the MEASURED parameter count.
REGISTRY: tuple[EncoderSpec, ...] = (
    EncoderSpec(
        name="res2net",
        architecture="Res2Net34",
        toolkit="3d-speaker",
        hub="modelscope",
        repo_id="iic/speech_res2net_sv_zh-cn_3dspeaker_16k",
        revision="v1.0.0",
        checkpoint_file="res2net_model.ckpt",
        model_class="speakerlab.models.res2net.Res2Net:Res2Net",
        model_kwargs={"feat_dim": 80, "embedding_size": 192, "m_channels": 32},
        embedding_dim=192,
        frontend=THREED_SPEAKER_FBANK,
        training_data="3D-Speaker (Mandarin)",
        note="no VoxCeleb-trained Res2Net checkpoint is published",
    ),
    EncoderSpec(
        name="resnet34",
        architecture="ResNet34",
        toolkit="3d-speaker",
        hub="modelscope",
        repo_id="iic/speech_resnet34_sv_zh-cn_3dspeaker_16k",
        revision="v1.0.0",
        checkpoint_file="resnet_model.ckpt",
        model_class="speakerlab.models.resnet.ResNet:ResNet",
        model_kwargs={"feat_dim": 80, "embedding_size": 192, "m_channels": 32},
        embedding_dim=192,
        frontend=THREED_SPEAKER_FBANK,
        training_data="3D-Speaker (Mandarin)",
    ),
    EncoderSpec(
        name="eres2net",
        architecture="ERes2Net",
        toolkit="3d-speaker",
        hub="modelscope",
        repo_id="iic/speech_eres2net_sv_en_voxceleb_16k",
        revision="v1.0.2",
        checkpoint_file="pretrained_eres2net.ckpt",
        model_class="speakerlab.models.eres2net.ERes2Net:ERes2Net",
        model_kwargs={"feat_dim": 80, "embedding_size": 192},
        embedding_dim=192,
        frontend=THREED_SPEAKER_FBANK,
        training_data="VoxCeleb",
    ),
    EncoderSpec(
        name="campplus",
        architecture="CAM++",
        toolkit="3d-speaker",
        hub="modelscope",
        repo_id="iic/speech_campplus_sv_en_voxceleb_16k",
        revision="v1.0.2",
        checkpoint_file="campplus_voxceleb.bin",
        model_class="speakerlab.models.campplus.DTDNN:CAMPPlus",
        model_kwargs={"feat_dim": 80, "embedding_size": 512},
        embedding_dim=512,
        frontend=THREED_SPEAKER_FBANK,
        training_data="VoxCeleb",
    ),
    EncoderSpec(
        name="ecapa512",
        architecture="ECAPA-TDNN-512",
        toolkit="wespeaker",
        hub="huggingface",
        repo_id="Wespeaker/wespeaker-voxceleb-ecapa-tdnn512",
        revision="89426e111abc9ffcc40279baf808e087693c6e9b",
        checkpoint_file="avg_model.pt",
        model_class="wespeaker.models.ecapa_tdnn:ECAPA_TDNN_GLOB_c512",
        model_kwargs={"feat_dim": 80, "embed_dim": 192, "pooling_func": "ASTP"},
        embedding_dim=192,
        frontend=WESPEAKER_FBANK,
        training_data="VoxCeleb",
    ),
    EncoderSpec(
        name="ecapa1024",
        architecture="ECAPA-TDNN-1024",
        toolkit="wespeaker",
        hub="huggingface",
        repo_id="Wespeaker/wespeaker-voxceleb-ecapa-tdnn1024",
        revision="dfdb66dd15272f20ab02fe486f4d1f711fd49f48",
        checkpoint_file="avg_model.pt",
        model_class="wespeaker.models.ecapa_tdnn:ECAPA_TDNN_GLOB_c1024",
        model_kwargs={"feat_dim": 80, "embed_dim": 192, "pooling_func": "ASTP"},
        embedding_dim=192,
        frontend=WESPEAKER_FBANK,
        training_data="VoxCeleb",
    ),
    # Control, not one of the six: same architecture as `resnet34` but
    # trained on VoxCeleb, so the Mandarin-vs-VoxCeleb training-data effect
    # can be separated from the size effect. Delete if unwanted.
    EncoderSpec(
        name="resnet34-vox",
        architecture="ResNet34",
        toolkit="wespeaker",
        hub="huggingface",
        repo_id="Wespeaker/wespeaker-voxceleb-resnet34",
        revision="ff1ac5bca8ef11e90662b879aa923979e0bd277b",
        checkpoint_file="avg_model.pt",
        model_class="wespeaker.models.resnet:ResNet34",
        model_kwargs={"feat_dim": 80, "embed_dim": 256, "pooling_func": "TSTP",
                      "two_emb_layer": False},
        embedding_dim=256,
        frontend=WESPEAKER_FBANK,
        training_data="VoxCeleb",
        note="training-data control for resnet34",
    ),
)

SPECS: dict[str, EncoderSpec] = {s.name: s for s in REGISTRY}


def resolve_name(name: str) -> str:
    """Registry name for a name or architecture, ignoring case ("cam++" -> "campplus").
    Registry names win; for a shared architecture, the first entry wins."""
    wanted = name.strip().lower()
    if wanted in SPECS:
        return wanted
    for spec in REGISTRY:
        if spec.architecture.lower() == wanted:
            return spec.name
    raise ValueError(f"unknown encoder {name!r}; known: {sorted(SPECS)}")


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def _import_wespeaker_models() -> None:
    """Make `wespeaker.models.*` importable WITHOUT running wespeaker/__init__.py,
    which imports the CLI and with it whisper, transformers, s3prl, umap, ..."""
    if "wespeaker" in sys.modules:
        return
    spec = importlib.util.find_spec("wespeaker")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError(
            "wespeaker not installed; see scripts/install_encoders.sh "
            "(pip install --no-deps git+https://github.com/wenet-e2e/wespeaker.git)"
        )
    stub = types.ModuleType("wespeaker")
    stub.__path__ = list(spec.submodule_search_locations)
    sys.modules["wespeaker"] = stub


def threed_speaker_dir() -> Path:
    return Path(os.environ.get(THREED_SPEAKER_ENV, THIRD_PARTY_DIR / "3D-Speaker"))


def _import_3dspeaker() -> None:
    root = threed_speaker_dir()
    if not (root / "speakerlab" / "models").is_dir():
        raise ImportError(
            f"3D-Speaker source not found at {root}; see scripts/install_encoders.sh "
            f"or set {THREED_SPEAKER_ENV}"
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def build_model(spec: EncoderSpec) -> "torch.nn.Module":
    if spec.toolkit == "wespeaker":
        _import_wespeaker_models()
    elif spec.toolkit == "3d-speaker":
        _import_3dspeaker()
    module_path, cls_name = spec.model_class.split(":")
    cls = getattr(importlib.import_module(module_path), cls_name)
    return cls(**spec.model_kwargs)


def fetch_checkpoint(spec: EncoderSpec, models_dir: Path = MODELS_DIR) -> Path:
    """Download (or reuse the cached) checkpoint file at its pinned revision."""
    if spec.hub == "huggingface":
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(spec.repo_id, spec.checkpoint_file, revision=spec.revision,
                               cache_dir=str(models_dir / "huggingface"))
    elif spec.hub == "modelscope":
        from modelscope.hub.file_download import model_file_download

        path = model_file_download(spec.repo_id, spec.checkpoint_file, revision=spec.revision,
                                   cache_dir=str(models_dir / "modelscope"))
    else:
        raise ValueError(f"unknown hub {spec.hub!r}")
    return Path(path)


def load_state_strict(model: "torch.nn.Module", state: dict, ignorable: Sequence[str]) -> None:
    """Load weights, failing on ANY missing key or unexpected key outside
    `ignorable`. A partly-random 'pretrained' encoder must never pass."""
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {k: v for k, v in state.items() if not k.startswith(tuple(ignorable))}
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            f"checkpoint does not match architecture: "
            f"missing={result.missing_keys[:5]} unexpected={result.unexpected_keys[:5]}"
        )


def load_encoder(name: str, device: str = "cpu", models_dir: Path = MODELS_DIR) -> TorchEncoder:
    """Load one encoder. Raises on any problem; see load_available() for skip-on-failure."""
    import torch

    spec = SPECS[name]
    model = build_model(spec)
    ckpt = fetch_checkpoint(spec, models_dir)
    load_state_strict(model, torch.load(ckpt, map_location="cpu", weights_only=False),
                      spec.ignorable_keys)
    return TorchEncoder(spec.name, model, spec.frontend, spec.embedding_dim, device=device)


def load_available(names: Iterable[str] | None = None, device: str = "cpu",
                   models_dir: Path = MODELS_DIR,
                   loader: Callable[..., SpeakerEncoder] | None = None) -> list[SpeakerEncoder]:
    """Load every requested encoder that can be loaded; log and skip the rest.
    Never raises because a checkpoint is unavailable."""
    loader = loader or load_encoder
    out: list[SpeakerEncoder] = []
    for name in (names if names is not None else SPECS):
        try:
            out.append(loader(name, device=device, models_dir=models_dir))
            log.info("encoder %s loaded", name)
        except Exception as exc:  # noqa: BLE001 — skipping is the contract
            log.warning("encoder %s UNAVAILABLE, skipping: %s: %s", name, type(exc).__name__, exc)
    return out


# --------------------------------------------------------------------------
# Size measurement
# --------------------------------------------------------------------------

WINDOW_SAMPLES = int(WINDOW_S * SAMPLE_RATE)
RESULTS_CSV = RESULTS_DIR / "encoder_sizes.csv"

CSV_FIELDS = [
    "name", "architecture", "toolkit", "training_data", "repo_id", "revision",
    "embedding_dim", "params", "macs_3s", "flops_3s",
    "state_dict_bytes", "checkpoint_bytes",
    "cpu_threads", "cpu_rtf", "cpu_rtf_std", "cpu_peak_rss_mb", "cpu_peak_delta_mb",
    "gpu_rtf", "gpu_rtf_std", "gpu_peak_mb",
    "n_windows", "cpu_name", "gpu_name", "torch_version", "measured_at", "note",
]


def count_params(model: "torch.nn.Module") -> int:
    """Parameters of the inference network (training-loss head excluded)."""
    return sum(p.numel() for p in model.parameters())


def state_dict_bytes(model: "torch.nn.Module") -> int:
    """Serialised size of the inference weights: comparable across toolkits,
    unlike the shipped file, which may also carry the training head."""
    import torch

    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes


def count_macs(encoder: TorchEncoder) -> int:
    """thop MACs of the network for one 3 s window (fbank excluded; thop
    counts nn.Module ops only, so functional ops inside a forward are missed)."""
    import torch
    from thop import profile

    model = copy.deepcopy(encoder.model).cpu()  # thop adds buffers; keep the real one clean
    feats = encoder.frontend(torch.zeros(1, WINDOW_SAMPLES) + 1e-4).cpu()
    with torch.inference_mode():
        macs, _ = profile(model, inputs=(feats,), verbose=False)
    return int(macs)


def time_rtf(encoder: SpeakerEncoder, n_windows: int = 50, n_warmup: int = 5,
             seed: int = 0, sync: Callable[[], None] | None = None) -> tuple[float, float]:
    """Real-time factor (processing time / audio time), one window at a time,
    fbank included. Returns (mean, std) over `n_windows` timed windows."""
    rng = np.random.default_rng(seed)
    windows = (0.1 * rng.standard_normal((n_windows + n_warmup, WINDOW_SAMPLES))).astype(np.float32)
    sync = sync or (lambda: None)
    for w in windows[:n_warmup]:
        encoder.embed(w[None])
    sync()
    rtfs = []
    for w in windows[n_warmup:]:
        t0 = time.perf_counter()
        encoder.embed(w[None])
        sync()
        rtfs.append((time.perf_counter() - t0) / WINDOW_S)
    return statistics.fmean(rtfs), (statistics.stdev(rtfs) if len(rtfs) > 1 else 0.0)


def _rss_bytes() -> tuple[int, int]:
    """(current, lifetime peak) resident memory of this process."""
    import psutil

    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None)  # Windows
    if peak is None:
        import resource

        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak = ru if sys.platform == "darwin" else ru * 1024
    return info.rss, peak


def _cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    elif sys.platform.startswith("linux"):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


MB = 1024 * 1024


def measure_cpu(name: str, n_windows: int, threads: int, models_dir: Path,
                loader: Callable[..., TorchEncoder] = load_encoder) -> dict[str, Any]:
    """Static sizes + CPU runtime. Run in a process that cannot see the GPU."""
    import torch

    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # already set in this process
    _, baseline = _rss_bytes()
    enc = loader(name, device="cpu", models_dir=models_dir)
    rtf, rtf_std = time_rtf(enc, n_windows)
    _, peak = _rss_bytes()
    macs = count_macs(enc)
    row: dict[str, Any] = {
        "name": name,
        "embedding_dim": enc.embedding_dim,
        "params": count_params(enc.model),
        "macs_3s": macs,
        "flops_3s": 2 * macs,
        "state_dict_bytes": state_dict_bytes(enc.model),
        "cpu_threads": torch.get_num_threads(),
        "cpu_rtf": rtf,
        "cpu_rtf_std": rtf_std,
        "cpu_peak_rss_mb": peak / MB,
        "cpu_peak_delta_mb": (peak - baseline) / MB,
        "n_windows": n_windows,
        "cpu_name": _cpu_name(),
        "torch_version": torch.__version__,
    }
    if name in SPECS:
        row["checkpoint_bytes"] = fetch_checkpoint(SPECS[name], models_dir).stat().st_size
    return row


def measure_gpu(name: str, n_windows: int, models_dir: Path,
                loader: Callable[..., TorchEncoder] = load_encoder) -> dict[str, Any]:
    """GPU runtime and peak allocated memory (weights + activations)."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device visible")
    torch.cuda.reset_peak_memory_stats()
    enc = loader(name, device="cuda", models_dir=models_dir)
    rtf, rtf_std = time_rtf(enc, n_windows, sync=torch.cuda.synchronize)
    return {
        "gpu_rtf": rtf,
        "gpu_rtf_std": rtf_std,
        "gpu_peak_mb": torch.cuda.max_memory_allocated() / MB,
        "gpu_name": torch.cuda.get_device_name(),
    }


RESULT_MARKER = "VOICEREG_RESULT "


def _worker_env(device: str, threads: int) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    if device == "cpu":
        # GPU disabled for the CPU measurement. "-1", not "": Windows drops
        # empty environment variables, which would leave the GPU visible.
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            env[var] = str(threads)
    return env


def _run_worker(name: str, device: str, n_windows: int, threads: int,
                models_dir: Path) -> dict[str, Any]:
    """Measure in a fresh process: clean peak-memory numbers, and for CPU a
    process in which CUDA is invisible."""
    cmd = [sys.executable, "-m", "voicereg.encoders", name, device,
           str(n_windows), str(threads), str(models_dir)]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=_worker_env(device, threads), check=False)
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(RESULT_MARKER):
            payload = json.loads(line[len(RESULT_MARKER):])
            if "error" in payload:
                raise RuntimeError(payload["error"])
            return payload
    tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
    raise RuntimeError(f"worker exited {proc.returncode}: {' | '.join(tail)}")


def _worker_main(argv: Sequence[str]) -> None:
    name, device, n_windows, threads, models_dir = argv
    try:
        if device == "cpu":
            import torch

            if torch.cuda.is_available():
                raise RuntimeError("CUDA visible in CPU worker; refusing to measure")
            row = measure_cpu(name, int(n_windows), int(threads), Path(models_dir))
        else:
            row = measure_gpu(name, int(n_windows), Path(models_dir))
    except Exception as exc:  # noqa: BLE001 — reported to the parent, which skips
        row = {"error": f"{type(exc).__name__}: {exc}"}
    print(RESULT_MARKER + json.dumps(row), flush=True)


def measure_all(names: Iterable[str] | None = None, out_csv: Path = RESULTS_CSV,
                n_windows: int = 50, cpu_threads: int = 1,
                models_dir: Path = MODELS_DIR, gpu: bool = True,
                runner: Callable[..., dict[str, Any]] = _run_worker) -> list[dict[str, Any]]:
    """Measure every available encoder on this machine; write `out_csv`.

    Per encoder, one fresh process for CPU (CUDA hidden, torch threads
    pinned to `cpu_threads`) and one for GPU. Unavailable encoders are
    logged and skipped; a failed GPU measurement leaves GPU columns empty.
    Rows are sorted by measured parameter count. Progress is saved to
    `<out_csv>.partial`, which replaces `out_csv` only when the run ends.
    """
    out_csv = Path(out_csv)
    partial = out_csv.with_name(out_csv.name + ".partial")
    rows: list[dict[str, Any]] = []
    for name in (names if names is not None else SPECS):
        spec = SPECS.get(name)
        try:
            row = runner(name, "cpu", n_windows, cpu_threads, models_dir)
        except Exception as exc:  # noqa: BLE001
            log.warning("encoder %s UNAVAILABLE, skipping: %s", name, exc)
            continue
        if gpu:
            try:
                row |= runner(name, "cuda", n_windows, cpu_threads, models_dir)
            except Exception as exc:  # noqa: BLE001
                log.warning("encoder %s: GPU measurement failed, GPU columns left empty: %s",
                            name, exc)
        if spec is not None:
            row |= {"architecture": spec.architecture, "toolkit": spec.toolkit,
                    "training_data": spec.training_data, "repo_id": spec.repo_id,
                    "revision": spec.revision, "note": spec.note}
        row["measured_at"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        rows.append(row)
        rows.sort(key=lambda r: r["params"])
        write_csv(rows, partial)  # an interrupted run keeps what it measured
        log.info("encoder %s measured: %s params, cpu_rtf=%.4f", name, row.get("params"),
                 row.get("cpu_rtf", float("nan")))

    if rows:
        partial.replace(out_csv)
    else:
        log.error("no encoder could be measured; %s left untouched", out_csv)
    return rows


def write_csv(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    _worker_main(sys.argv[1:])
