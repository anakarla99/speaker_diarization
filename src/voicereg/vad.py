"""Voice activity: which parts of a session are speech. Cached per session.

Silero VAD is a pretrained network, used frozen: its weights ship inside the
pinned `silero-vad` package and are run as an inference-only ONNX graph.
Nothing is trained or adapted here.

The mask does not depend on the speaker encoder or on the window length, so
there is one per session, <vad_dir>/<session_id>.npz, shared by all of them.
It says when somebody speaks, never who.
"""

from __future__ import annotations

import importlib.metadata
import json
import logging
import re
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from voicereg.config import SAMPLE_RATE

log = logging.getLogger(__name__)

SILERO_VERSION = "6.3"  # pinned in pyproject.toml; other weights give another mask
SILERO_PARAMS = {       # the package's own defaults, fixed here so they cannot drift
    "threshold": 0.5,
    "min_speech_duration_ms": 250,
    "min_silence_duration_ms": 100,
    "speech_pad_ms": 30,
}
MASK_KEY = json.dumps({"vad": "silero-vad", "version": SILERO_VERSION, **SILERO_PARAMS},
                      sort_keys=True)

SAFE_FILENAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

# 16 kHz mono audio -> (n, 2) start and end of each stretch of speech, seconds.
SpeechDetector = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True, eq=False)
class SpeechMask:
    """Speech in one session, as stretches in time order without overlap."""

    session_id: str
    spans: np.ndarray = field(repr=False)  # (n, 2) seconds from session start
    n_samples: int  # length of the recording at SAMPLE_RATE
    vad_s: float    # time the detector took, when first run
    from_cache: bool

    def speech_fraction(self, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """Share of each window [start, end] that is speech, 0 to 1."""
        starts, ends = np.asarray(starts, dtype=float), np.asarray(ends, dtype=float)
        if len(self.spans) == 0:
            return np.zeros(len(starts))
        # Speech heard up to time t: rises inside a span, flat between spans.
        edges = self.spans.ravel()
        heard = np.repeat(np.cumsum(np.diff(self.spans, axis=1).ravel()), 2)
        heard[0::2] = np.concatenate([[0.0], heard[1:-1:2]])
        return (np.interp(ends, edges, heard) - np.interp(starts, edges, heard)) / (ends - starts)


def load_silero() -> SpeechDetector:
    """The frozen Silero VAD, on one CPU thread."""
    import torch

    installed = importlib.metadata.version("silero-vad")
    if installed != SILERO_VERSION:
        raise RuntimeError(f"silero-vad {installed} is installed but masks are cached for "
                           f"{SILERO_VERSION}; run: pip install silero-vad=={SILERO_VERSION}")
    # Importing silero_vad limits torch to one thread for the whole process,
    # which would slow down every encoder run on the CPU.
    threads = torch.get_num_threads()
    try:
        from silero_vad import get_speech_timestamps_sequence, load_silero_vad
    finally:
        torch.set_num_threads(threads)
    # The "sequence" graph computes the same probabilities as the streaming
    # model without a Python loop over 32 ms frames; about 9x faster here.
    model = load_silero_vad(sequence=True)

    def detect(audio: np.ndarray) -> np.ndarray:
        found = get_speech_timestamps_sequence(audio, model, sampling_rate=SAMPLE_RATE,
                                               **SILERO_PARAMS)
        spans = np.array([(s["start"], s["end"]) for s in found], dtype=float).reshape(-1, 2)
        return spans / SAMPLE_RATE

    return detect


# --------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------


def mask_path(vad_dir: Path, session_id: str) -> Path:
    if not SAFE_FILENAME.fullmatch(session_id):
        raise ValueError(f"session_id {session_id!r} cannot be used as a file name")
    return Path(vad_dir) / f"{session_id}.npz"


def load_mask(vad_dir: Path, session_id: str) -> SpeechMask | None:
    """The cached mask, or None if absent, unreadable or from another VAD."""
    path = mask_path(vad_dir, session_id)
    if not path.exists():
        return None
    try:
        with path.open("rb") as f, np.load(f, allow_pickle=False) as z:
            if str(z["key"]) != MASK_KEY:
                log.info("session %s: VAD version or settings changed, running it again", session_id)
                return None
            return SpeechMask(session_id, z["spans"], int(z["n_samples"]), float(z["vad_s"]),
                              from_cache=True)
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
        log.warning("session %s: unreadable speech mask, running VAD again: %s", session_id, exc)
        return None


def save_mask(vad_dir: Path, mask: SpeechMask) -> None:
    """Write via a temporary file, so an interrupted run leaves no half file."""
    path = mask_path(vad_dir, mask.session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("wb") as f:
        np.savez(f, spans=mask.spans, n_samples=mask.n_samples, vad_s=mask.vad_s, key=MASK_KEY)
    tmp.replace(path)


def detect_speech(session_id: str, audio: np.ndarray, detect: SpeechDetector,
                  vad_dir: Path) -> SpeechMask:
    """Run the VAD on a session and cache the result."""
    t0 = time.perf_counter()
    spans = detect(audio)
    mask = SpeechMask(session_id, spans, audio.size, time.perf_counter() - t0, from_cache=False)
    save_mask(vad_dir, mask)
    return mask
