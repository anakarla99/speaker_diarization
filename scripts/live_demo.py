"""Live microphone demo: who in the room sounds most like whom?

    python scripts/live_demo.py [--encoder res2net] [--device cuda] [--input-device N]

ENROL   each person talks for 25 s. The recording goes through the pipeline's
        own steps: Silero VAD over the whole clip, 3 s windows with a 1.5 s
        hop, windows kept if at least half speech, the frozen encoder, unit
        length. Their mean, re-normalised, is that person's centroid.
LISTEN  every 1.5 s, the last 3 s of microphone audio: VAD, then, if at least
        half of it is speech, its cosine similarity to every centroid.

There is no verdict and no threshold. The pipeline's threshold was tuned on
lecture recordings; this microphone is another channel, so it does not
transfer, and nothing here was tuned for it.

Nothing is written to disk: not the audio, not the centroids (they are
biometric templates), not the labels. All of it is gone when the script ends.
Needs sounddevice: pip install -e ".[demo]".
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass

import numpy as np

from voicereg.config import DEFAULT_CONFIG, SAMPLE_RATE, load_settings
from voicereg.encoders import SPECS, load_encoder, resolve_name
from voicereg.extract import WindowParams, embed_audio, kept_windows, l2_normalise
from voicereg.vad import SpeechMask, load_silero

ENROL_S = 25.0
MIN_WINDOWS = 3
MIN_PEOPLE = 2
BAR_WIDTH = 40
FOOTER = ("No verdict, no threshold: the tuned one is for lecture audio "
          "and does not transfer to this microphone.")


def fail(message: str) -> None:
    print(f"\nERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


# --------------------------------------------------------------------------
# Microphone
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Mic:
    """An input device and the rate it is opened at. If it cannot be opened
    at SAMPLE_RATE, it is opened at its own rate and resampled."""

    device: int
    name: str
    rate: int

    def to_pipeline_rate(self, audio: np.ndarray) -> np.ndarray:
        audio = np.ascontiguousarray(audio, dtype=np.float32).reshape(-1)
        if self.rate == SAMPLE_RATE:
            return audio
        import librosa

        return librosa.resample(audio, orig_sr=self.rate, target_sr=SAMPLE_RATE).astype(np.float32)

    def frames(self, seconds: float) -> int:
        return round(seconds * self.rate)


def list_devices(sd) -> str:
    try:
        return str(sd.query_devices())
    except Exception as exc:  # PortAudio itself may be broken
        return f"(could not list devices: {exc})"


def open_mic(sd, requested: str | None) -> Mic:
    device: int | str | None = None
    if requested is not None:
        device = int(requested) if requested.isdecimal() else requested
    try:
        info = sd.query_devices(device, kind="input")
    except Exception as exc:
        fail(f"no usable input device ({exc}).\nDevices PortAudio can see:\n{list_devices(sd)}\n"
             "Pick one with --input-device <index or name>.")
    if info["max_input_channels"] < 1:
        fail(f"device {info['index']} ({info['name']}) has no input channels.\n"
             f"Devices:\n{list_devices(sd)}")
    index = int(info["index"])
    try:
        sd.check_input_settings(device=index, channels=1, dtype="float32", samplerate=SAMPLE_RATE)
        rate = SAMPLE_RATE
    except Exception:
        rate = int(info["default_samplerate"])
        try:
            sd.check_input_settings(device=index, channels=1, dtype="float32", samplerate=rate)
        except Exception as exc:
            fail(f"device {index} ({info['name']}) opens neither at {SAMPLE_RATE} Hz nor at its "
                 f"own {rate} Hz: {exc}\nDevices:\n{list_devices(sd)}")
        print(f"  {info['name']} does not open at {SAMPLE_RATE} Hz; recording at {rate} Hz "
              f"and resampling.")
    return Mic(index, info["name"], rate)


def check_level(audio: np.ndarray) -> None:
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    if peak < 1e-4:
        print("  WARNING: the recording is silent. Is the microphone muted, or the wrong device?")
    elif peak > 0.99:
        print("  WARNING: the recording clips. Move back from the microphone or lower its gain.")


# --------------------------------------------------------------------------
# The pipeline's steps, on microphone audio
# --------------------------------------------------------------------------


def speech_mask(audio: np.ndarray, detect) -> SpeechMask:
    t0 = time.perf_counter()
    spans = detect(audio)
    return SpeechMask("live", spans, audio.size, time.perf_counter() - t0, from_cache=False)


def enrol_centroid(audio: np.ndarray, detect, encoder, params: WindowParams) -> tuple[np.ndarray | None, int, int]:
    """(centroid or None, windows kept, windows in total), as the pipeline
    keeps and embeds them: VAD over the whole clip, then whole windows."""
    kept = kept_windows(speech_mask(audio, detect), params)
    if kept.sum() < MIN_WINDOWS:
        return None, int(kept.sum()), kept.size
    embeddings, _, _ = embed_audio(encoder, audio, params, kept)  # unit length already
    return l2_normalise(embeddings.mean(axis=0, keepdims=True))[0], int(kept.sum()), kept.size


def speech_fraction(window: np.ndarray, detect) -> float:
    mask = speech_mask(window, detect)
    return float(mask.speech_fraction([0.0], [window.size / SAMPLE_RATE])[0])


def embed_window(window: np.ndarray, encoder) -> np.ndarray:
    return l2_normalise(encoder.embed(window[None, :]))[0]


def time_one_window(encoder, detect, params: WindowParams, n: int = 10) -> tuple[float, float]:
    """Median seconds for the VAD and the encoder on one window, after warm-up."""
    rng = np.random.default_rng(0)
    window = (0.05 * rng.standard_normal(round(params.length_s * SAMPLE_RATE))).astype(np.float32)
    for _ in range(3):
        encoder.embed(window[None, :])
        detect(window)
    vad, enc = [], []
    for _ in range(n):
        t0 = time.perf_counter()
        detect(window)
        t1 = time.perf_counter()
        encoder.embed(window[None, :])  # returns on the CPU, so a GPU run has finished
        enc.append(time.perf_counter() - t1)
        vad.append(t1 - t0)
    return float(np.median(vad)), float(np.median(enc))


# --------------------------------------------------------------------------
# Phases
# --------------------------------------------------------------------------


def record(sd, mic: Mic, seconds: float) -> np.ndarray:
    data = sd.rec(mic.frames(seconds), samplerate=mic.rate, channels=1, dtype="float32",
                  device=mic.device)
    end = time.monotonic() + seconds
    while (left := end - time.monotonic()) > 0:
        print(f"\r  recording... {left:4.1f} s left  ", end="", flush=True)
        time.sleep(0.2)
    sd.wait()
    print("\r  recording... done            ")
    return mic.to_pipeline_rate(data)


def enrol(sd, mic: Mic, detect, encoder, params: WindowParams) -> dict[str, np.ndarray]:
    people: dict[str, np.ndarray] = {}
    print(f"\nENROL: each person talks for {ENROL_S:g} s. At least {MIN_PEOPLE} people.")
    while True:
        prompt = "\nLabel for the next person" + (", or 'done'" if len(people) >= MIN_PEOPLE else "")
        label = input(prompt + ": ").strip()
        if label.lower() == "done":
            if len(people) >= MIN_PEOPLE:
                return people
            print(f"  Need at least {MIN_PEOPLE} people; have {len(people)}.")
            continue
        if not label:
            continue
        if label in people:
            print(f"  '{label}' is already enrolled; pick another label.")
            continue
        while True:
            input(f"  Press Enter, then {label} talks for {ENROL_S:g} s.")
            audio = record(sd, mic, ENROL_S)
            check_level(audio)
            centroid, n_kept, n_all = enrol_centroid(audio, detect, encoder, params)
            if centroid is not None:
                people[label] = centroid
                print(f"  Enrolled {label}: {n_kept} of {n_all} windows were speech.")
                break
            print(f"  Only {n_kept} of {n_all} windows were at least {params.min_speech:.0%} "
                  f"speech; {MIN_WINDOWS} are needed. Not enrolled.")
            if input("  [r]edo the recording or [s]kip this person? ").strip().lower() != "r":
                break


def bar(similarity: float) -> str:
    filled = round(max(0.0, min(1.0, similarity)) * BAR_WIDTH)
    return "#" * filled + "." * (BAR_WIDTH - filled)


def render(people: dict[str, np.ndarray], status: str, scores: dict[str, float] | None,
           first: bool) -> None:
    width = max(len(p) for p in people)
    leader = max(scores, key=scores.get) if scores else None
    lines = [status]
    for label in people:
        if scores is None:
            lines.append(f"  {label:<{width}}      -  " + " " * (BAR_WIDTH + 2))
        else:
            mark = "<- closest" if label == leader else ""
            lines.append(f"  {label:<{width}} {scores[label]:+.3f} |{bar(scores[label])}| {mark}")
    lines.append(FOOTER)
    if not first:
        print(f"\x1b[{len(lines)}F", end="")  # back to the top of the block
    print("\n".join("\x1b[2K" + line for line in lines), flush=True)


def listen(sd, mic: Mic, detect, encoder, params: WindowParams,
           people: dict[str, np.ndarray]) -> None:
    labels = list(people)
    centroids = np.stack([people[p] for p in labels])
    length = round(params.length_s * SAMPLE_RATE)
    hop_frames = mic.frames(params.hop_s)
    buffer = np.zeros(0, dtype=np.float32)
    print(f"\nLISTEN: a reading every {params.hop_s:g} s over the last {params.length_s:g} s. "
          "Ctrl-C to stop.\n")
    first = True
    with sd.InputStream(device=mic.device, samplerate=mic.rate, channels=1, dtype="float32",
                        blocksize=hop_frames) as stream:
        while True:
            chunk, overflowed = stream.read(hop_frames)
            buffer = np.concatenate([buffer, mic.to_pipeline_rate(chunk)])[-length:]
            if buffer.size < length:
                render(people, f"filling the first {params.length_s:g} s...", None, first)
                first = False
                continue
            late = "  (fell behind: audio was dropped)" if overflowed else ""
            fraction = speech_fraction(buffer, detect)
            if fraction < params.min_speech - 1e-9:
                render(people, f"silence (speech {fraction:.0%} of the window){late}", None, first)
            else:
                sims = centroids @ embed_window(buffer, encoder)
                render(people, f"speech {fraction:.0%} of the window{late}",
                       dict(zip(labels, map(float, sims))), first)
            first = False


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def load(name: str, device: str, models_dir) -> object:
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        print("  CUDA is not available; FALLING BACK TO CPU.")
        device = "cpu"
    try:
        return load_encoder(name, device=device, models_dir=models_dir)
    except Exception as exc:
        if device == "cpu":
            fail(f"could not load encoder {name}: {exc}")
        print(f"  Loading {name} on {device} failed ({exc}); FALLING BACK TO CPU.")
        return load_encoder(name, device="cpu", models_dir=models_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--encoder", default="res2net", help="name from voicereg.encoders")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"],
                        help="cuda falls back to cpu if unavailable")
    parser.add_argument("--input-device", default=None, help="microphone index or name")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="for window settings and models_dir")
    args = parser.parse_args()

    os.system("")  # lets the Windows console understand the cursor codes used by render()
    try:
        import sounddevice as sd
    except ImportError:
        fail('sounddevice is not installed: pip install -e ".[demo]"')
    except OSError as exc:  # PortAudio library missing
        fail(f"sounddevice cannot load PortAudio: {exc}")

    settings = load_settings(args.config)
    params = WindowParams(settings.window_s, settings.hop_s, settings.min_speech)
    try:
        name = resolve_name(args.encoder)
    except (KeyError, ValueError):
        fail(f"unknown encoder {args.encoder!r}; known: {', '.join(sorted(SPECS))}")

    mic = open_mic(sd, args.input_device)
    print(f"Microphone: [{mic.device}] {mic.name}, {mic.rate} Hz")
    print(f"Windows: {params.length_s:g} s, hop {params.hop_s:g} s, "
          f"kept if at least {params.min_speech:.0%} speech")
    print(f"Loading {name} and Silero VAD...")
    t0 = time.perf_counter()
    encoder = load(name, args.device, settings.models_dir)
    detect = load_silero()
    print(f"  loaded in {time.perf_counter() - t0:.1f} s, encoder on {encoder.device}")
    vad_s, enc_s = time_one_window(encoder, detect, params)
    print(f"  one {params.length_s:g} s window: VAD {vad_s * 1000:.1f} ms + encoder {enc_s * 1000:.1f} ms "
          f"= {(vad_s + enc_s) * 1000:.1f} ms per reading (a reading is due every {params.hop_s:g} s)")

    people = enrol(sd, mic, detect, encoder, params)
    listen(sd, mic, detect, encoder, params, people)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Nothing was saved.")
        sys.exit(0)
