"""Which known identity is speaking into the microphone right now?

    python scripts/live_mic.py [--module M2_CS202] [--device cuda] [--input-device N]

Needs results/live/ from scripts/save_registry.py. Every 1.5 s, the last 3 s
of microphone audio goes through the same Silero VAD; if at least half of it
is speech, it is embedded with THE REGISTRY'S OWN ENCODER (from build.json;
any other would give incomparable vectors) and compared with every identity
by Identity.similarity(), the max over its centroids, as the pipeline does.

The threshold line is the one the registry was linked at. It was tuned on
lecture recordings, so on this microphone it is shown for reference: a MATCH
here is not evidence of the same reliability. Nothing is written to disk.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

import live_demo as mic_tools  # same folder: microphone, VAD and encoder helpers
from voicereg.config import PROJECT_ROOT, SAMPLE_RATE, load_settings
from voicereg.extract import WindowParams
from voicereg.registry import Identity, Registry
from voicereg.vad import load_silero

LIVE = PROJECT_ROOT / "results" / "live"
TOP = 5
BAR_WIDTH = 40


def fail(message: str) -> None:
    print(f"\nERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


def load_live() -> tuple[Registry, dict, dict]:
    paths = [LIVE / "registry.json", LIVE / "identity_names.json", LIVE / "build.json"]
    absent = [p.name for p in paths if not p.exists()]
    if absent:
        fail(f"missing in {LIVE}: {', '.join(absent)}. Run: python scripts/save_registry.py")
    registry = Registry.load(paths[0])
    names = json.loads(paths[1].read_text(encoding="utf-8"))
    build = json.loads(paths[2].read_text(encoding="utf-8"))
    unknown = {i.code for i in registry} - set(names)
    if unknown:
        fail(f"identity_names.json does not match the registry ({len(unknown)} codes missing); "
             "re-run save_registry.py")
    return registry, names, build


def label(identity: Identity, names: dict) -> str:
    who = names.get(identity.code)
    if who is None:
        return f"{identity.code} (unpaired)"
    return f"{who['roster_code']} {who['role']} ({identity.code})"


def bar(similarity: float, threshold: float) -> str:
    cells = ["#" if i < round(max(0.0, min(1.0, similarity)) * BAR_WIDTH) else "." for i in range(BAR_WIDTH)]
    cells[min(BAR_WIDTH - 1, round(threshold * BAR_WIDTH))] = "|"  # the threshold, in every bar
    return "".join(cells)


def render(lines: list[str], first: bool) -> None:
    if not first:
        print(f"\x1b[{len(lines)}F", end="")
    print("\n".join("\x1b[2K" + line for line in lines), flush=True)


def screen(status: str, ranked: list[tuple[float, Identity]] | None, names: dict,
           threshold: float, scope: str) -> list[str]:
    width = 34
    lines = [status, f"  candidates: {scope}"]
    rows: list[str] = []
    if ranked is None:
        rows = [""] * (TOP + 1)
        lines += rows + ["  margin 1st-2nd:   -", "  -"]
    else:
        drawn = False
        for sim, identity in ranked[:TOP]:
            if not drawn and sim <= threshold:
                rows.append(f"  {'-' * width} threshold {threshold:.3f} {'-' * 20}")
                drawn = True
            rows.append(f"  {label(identity, names):<{width}} {sim:+.3f} {bar(sim, threshold)}")
        if not drawn:
            rows.append(f"  {'-' * width} threshold {threshold:.3f} {'-' * 20}")
        rows += [""] * (TOP + 1 - len(rows))  # same height every refresh, for a small cohort too
        top = ranked[0][0]
        margin = top - ranked[1][0] if len(ranked) > 1 else float("nan")
        verdict = (f"  MATCH  {label(ranked[0][1], names)}" if top > threshold
                   else f"  nothing clears {threshold:.3f}")
        lines += rows + [f"  margin 1st-2nd: {margin:.3f}", verdict]
    lines.append(f"  Threshold tuned on lecture audio; on this microphone it is a reference only.")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--module", default=None, help="only this module's cohort (the cohort prior)")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--input-device", default=None, help="microphone index or name")
    args = ap.parse_args()

    os.system("")  # cursor codes on the Windows console
    try:
        import sounddevice as sd
    except ImportError:
        fail('sounddevice is not installed: pip install -e ".[demo]"')

    registry, names, build = load_live()
    params = WindowParams(build["window_s"], build["hop_s"], build["min_speech"])
    threshold = float(build["threshold"])
    if args.module is None:
        candidates, scope = list(registry), f"whole registry, {len(registry)} identities"
    else:
        candidates = registry.cohort_for(args.module)
        if not candidates:
            known = sorted({m for i in registry for m in i.modules})
            fail(f"no identity was heard in module {args.module!r}. Modules: {', '.join(known)}")
        scope = f"cohort of {args.module}, {len(candidates)} identities"
    print(f"Registry: {len(registry)} identities from {build['n_sessions']} sessions of {build['config']}, "
          f"{build['encoder']}, threshold {threshold} ({build['threshold_from']})")

    mic = mic_tools.open_mic(sd, args.input_device)
    if mic.rate != SAMPLE_RATE:
        print(f"  (resampling {mic.rate} Hz to {SAMPLE_RATE} Hz)")
    print(f"Microphone: [{mic.device}] {mic.name}")
    print(f"Loading {build['encoder']} (the registry's encoder) and Silero VAD...")
    t0 = time.perf_counter()
    encoder = mic_tools.load(build["encoder"], args.device, load_settings().models_dir)
    detect = load_silero()
    print(f"  loaded in {time.perf_counter() - t0:.1f} s, encoder on {encoder.device}")
    vad_s, enc_s = mic_tools.time_one_window(encoder, detect, params)
    print(f"  one window: VAD {vad_s * 1000:.1f} ms + encoder {enc_s * 1000:.1f} ms, "
          f"plus {len(candidates)} similarities")

    length = round(params.length_s * SAMPLE_RATE)
    hop = mic.frames(params.hop_s)
    buffer = np.zeros(0, dtype=np.float32)
    print(f"\nListening: a prediction every {params.hop_s:g} s. Ctrl-C to stop.\n")
    first = True
    with sd.InputStream(device=mic.device, samplerate=mic.rate, channels=1, dtype="float32",
                        blocksize=hop) as stream:
        while True:
            chunk, overflowed = stream.read(hop)
            buffer = np.concatenate([buffer, mic.to_pipeline_rate(chunk)])[-length:]
            late = "  (fell behind: audio dropped)" if overflowed else ""
            if buffer.size < length:
                lines = screen(f"filling the first {params.length_s:g} s...", None, names, threshold, scope)
            else:
                fraction = mic_tools.speech_fraction(buffer, detect)
                if fraction < params.min_speech - 1e-9:
                    lines = screen(f"silence (speech {fraction:.0%}){late}", None, names, threshold, scope)
                else:
                    vec = mic_tools.embed_window(buffer, encoder)  # unit length
                    ranked = sorted(((i.similarity(vec), i) for i in candidates),
                                    key=lambda t: t[0], reverse=True)
                    lines = screen(f"speech {fraction:.0%}{late}", ranked, names, threshold, scope)
            render(lines, first)
            first = False


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Nothing was saved.")
        sys.exit(0)
