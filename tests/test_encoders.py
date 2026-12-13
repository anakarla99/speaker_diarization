"""Encoder tests on a toy network: no downloads, no real audio."""

from __future__ import annotations

import csv
import logging
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")

from voicereg import encoders  # noqa: E402
from voicereg.encoders import (  # noqa: E402
    REGISTRY,
    SPECS,
    THREED_SPEAKER_FBANK,
    WESPEAKER_FBANK,
    WINDOW_SAMPLES,
    SpeakerEncoder,
    TorchEncoder,
    count_macs,
    count_params,
    load_available,
    load_state_strict,
    measure_all,
    state_dict_bytes,
    time_rtf,
)

DIM = 16


class ToyNet(torch.nn.Module):
    """(batch, frames, 80) -> (batch, DIM)."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(80, DIM)

    def forward(self, x):
        return self.proj(x).mean(dim=1)


def toy_encoder(name: str = "toy", device: str = "cpu", **_) -> TorchEncoder:
    torch.manual_seed(0)
    return TorchEncoder(name, ToyNet(), WESPEAKER_FBANK, DIM, device=device)


def sine_windows(n: int, freq: float = 220.0) -> np.ndarray:
    t = np.arange(WINDOW_SAMPLES) / 16_000
    return np.stack([0.3 * np.sin(2 * np.pi * freq * (k + 1) * t) for k in range(n)]).astype(np.float32)


# --------------------------------------------------------------------------
# Protocol + embedding
# --------------------------------------------------------------------------


def test_torch_encoder_satisfies_protocol():
    assert isinstance(toy_encoder(), SpeakerEncoder)


def test_embed_shape_dtype_and_determinism():
    enc = toy_encoder()
    w = sine_windows(5)
    a, b = enc.embed(w), enc.embed(w)
    assert a.shape == (5, DIM) and a.dtype == np.float32
    np.testing.assert_array_equal(a, b)


def test_embed_batches_match_single_pass():
    enc = toy_encoder()
    w = sine_windows(7)
    full = enc.embed(w)
    enc.batch_size = 3
    np.testing.assert_allclose(enc.embed(w), full, rtol=1e-5, atol=1e-6)


def test_embed_empty_and_bad_shape():
    enc = toy_encoder()
    assert enc.embed(np.zeros((0, WINDOW_SAMPLES), np.float32)).shape == (0, DIM)
    with pytest.raises(ValueError):
        enc.embed(np.zeros(WINDOW_SAMPLES, np.float32))


def test_encoder_is_frozen():
    enc = toy_encoder()
    assert not enc.model.training
    assert not any(p.requires_grad for p in enc.model.parameters())


# --------------------------------------------------------------------------
# Front end
# --------------------------------------------------------------------------


@pytest.mark.parametrize("fbank", [WESPEAKER_FBANK, THREED_SPEAKER_FBANK])
def test_fbank_shape_and_mean_normalisation(fbank):
    feats = fbank(torch.as_tensor(sine_windows(2)))
    assert feats.shape == (2, 298, 80)  # 3 s @ 25/10 ms, snip_edges
    assert feats.mean(dim=1).abs().max() < 1e-4


def test_frontends_differ():
    w = torch.as_tensor(sine_windows(1))
    assert not torch.allclose(WESPEAKER_FBANK(w), THREED_SPEAKER_FBANK(w))


# --------------------------------------------------------------------------
# Registry and loading
# --------------------------------------------------------------------------


def test_registry_names_unique_and_revisions_pinned():
    assert len(SPECS) == len(REGISTRY)
    for spec in REGISTRY:
        assert spec.revision and spec.revision not in {"master", "main"}, spec.name


def test_registry_covers_requested_architectures():
    archs = {s.architecture for s in REGISTRY}
    assert {"Res2Net34", "ResNet34", "ERes2Net", "CAM++",
            "ECAPA-TDNN-512", "ECAPA-TDNN-1024"} <= archs


def test_load_available_skips_and_logs_failures(caplog):
    def loader(name, **kw):
        if name == "broken":
            raise FileNotFoundError("checkpoint gone")
        return toy_encoder(name, **kw)

    with caplog.at_level(logging.WARNING, logger="voicereg.encoders"):
        out = load_available(["a", "broken", "b"], loader=loader)
    assert [e.name for e in out] == ["a", "b"]
    assert "broken" in caplog.text and "UNAVAILABLE" in caplog.text


def test_load_available_on_missing_toolkit_never_raises(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv(encoders.THREED_SPEAKER_ENV, str(tmp_path / "nowhere"))
    with caplog.at_level(logging.WARNING, logger="voicereg.encoders"):
        assert load_available(["res2net"], models_dir=tmp_path) == []
    assert "res2net" in caplog.text


def test_strict_load_accepts_ignorable_head():
    model = ToyNet()
    state = dict(model.state_dict()) | {"projection.weight": torch.zeros(3, 3)}
    load_state_strict(model, state, ignorable=("projection.",))


@pytest.mark.parametrize("mutate", ["drop", "extra"])
def test_strict_load_rejects_mismatch(mutate):
    model = ToyNet()
    state = dict(model.state_dict())
    if mutate == "drop":
        state.pop("proj.bias")
    else:
        state["surprise.weight"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="does not match"):
        load_state_strict(model, state, ignorable=("projection.",))


# --------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------


def test_static_measurements():
    enc = toy_encoder()
    assert count_params(enc.model) == 80 * DIM + DIM
    assert state_dict_bytes(enc.model) > (80 * DIM + DIM) * 4
    # Linear on (1, 298, 80) -> 298 * 80 * DIM MACs
    assert count_macs(enc) == 298 * 80 * DIM
    assert not hasattr(enc.model, "total_ops")  # thop ran on a copy


def test_time_rtf_positive():
    mean, std = time_rtf(toy_encoder(), n_windows=4, n_warmup=1)
    assert 0 < mean < 10 and std >= 0


def test_measure_cpu_on_toy(tmp_path):
    row = encoders.measure_cpu("toy", n_windows=3, threads=1, models_dir=tmp_path,
                               loader=toy_encoder)
    assert row["params"] == 80 * DIM + DIM
    assert row["flops_3s"] == 2 * row["macs_3s"]
    assert row["cpu_threads"] == 1
    assert row["cpu_rtf"] > 0 and row["cpu_peak_rss_mb"] > 0


def test_cpu_worker_env_hides_gpu_and_pins_threads():
    env = encoders._worker_env("cpu", 2)
    assert env["CUDA_VISIBLE_DEVICES"] == "-1"
    assert env["OMP_NUM_THREADS"] == env["MKL_NUM_THREADS"] == "2"
    assert encoders._worker_env("cuda", 2).get("CUDA_VISIBLE_DEVICES") == os.environ.get(
        "CUDA_VISIBLE_DEVICES")


def fake_runner(fail: set[str] = frozenset(), gpu_fail: bool = False):
    sizes = {"ecapa512": 6_000_000, "res2net": 4_000_000, "campplus": 7_000_000}

    def run(name, device, n_windows, threads, models_dir):
        if name in fail:
            raise RuntimeError("worker exited 1: no checkpoint")
        if device == "cpu":
            return {"name": name, "params": sizes[name], "cpu_rtf": 0.01, "cpu_threads": threads}
        if gpu_fail:
            raise RuntimeError("no CUDA device visible")
        return {"gpu_rtf": 0.001, "gpu_peak_mb": 50.0}

    return run


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_measure_all_writes_sorted_csv_and_skips_unavailable(tmp_path, caplog):
    out = tmp_path / "results" / "encoder_sizes.csv"
    with caplog.at_level(logging.WARNING, logger="voicereg.encoders"):
        rows = measure_all(["ecapa512", "campplus", "res2net"], out_csv=out,
                           runner=fake_runner(fail={"campplus"}))
    assert [r["name"] for r in rows] == ["res2net", "ecapa512"]
    assert "campplus" in caplog.text
    on_disk = read_csv(out)
    assert [r["name"] for r in on_disk] == ["res2net", "ecapa512"]
    assert on_disk[0]["training_data"] == SPECS["res2net"].training_data
    assert on_disk[0]["gpu_rtf"] == "0.001"
    assert list(on_disk[0]) == encoders.CSV_FIELDS


def test_measure_all_keeps_row_when_gpu_fails(tmp_path, caplog):
    out = tmp_path / "s.csv"
    with caplog.at_level(logging.WARNING, logger="voicereg.encoders"):
        rows = measure_all(["res2net"], out_csv=out, runner=fake_runner(gpu_fail=True))
    assert len(rows) == 1 and "gpu_rtf" not in rows[0]
    assert read_csv(out)[0]["gpu_rtf"] == ""
    assert "GPU measurement failed" in caplog.text


def test_measure_all_failure_never_clobbers_existing_results(tmp_path):
    out = tmp_path / "s.csv"
    out.write_text("previous good results", encoding="utf-8")
    assert measure_all(["res2net"], out_csv=out, runner=fake_runner(fail={"res2net"})) == []
    assert out.read_text(encoding="utf-8") == "previous good results"


def test_measure_all_interrupted_run_keeps_partial(tmp_path):
    out = tmp_path / "s.csv"
    ok = fake_runner()

    def runner(name, *args):
        if name == "ecapa512":
            raise KeyboardInterrupt
        return ok(name, *args)

    with pytest.raises(KeyboardInterrupt):
        measure_all(["res2net", "ecapa512"], out_csv=out, runner=runner)
    assert not out.exists()
    assert [r["name"] for r in read_csv(tmp_path / "s.csv.partial")] == ["res2net"]
