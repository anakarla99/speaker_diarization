"""Speech detection, windowing and cached embedding extraction.

Voice activity is detected first (vad.py) and windows that are mostly not
speech are dropped before the encoder sees them. The embedding of an empty
room describes the room, and empty rooms resemble each other across
sessions far more than two recordings of one person do: kept, they would
link into a false person who attends every module.

Embeddings are extracted ONCE per (encoder, window params) and cached as
<cache_dir>/<encoder>/<session_id>.npz. A valid cache entry is returned
without loading the encoder or even opening the audio.
"""

from __future__ import annotations

import json
import logging
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence

import numpy as np

from voicereg import vad
from voicereg.config import HOP_S, MIN_SPEECH_FRACTION, RESULTS_DIR, SAMPLE_RATE, WINDOW_S
from voicereg.encoders import SPECS, SpeakerEncoder
from voicereg.ingest import SessionMeta, load_audio
from voicereg.vad import MASK_KEY, SAFE_FILENAME, SpeechDetector, SpeechMask

log = logging.getLogger(__name__)

CACHE_DIR = RESULTS_DIR / "cache"
CHUNK_WINDOWS = 256  # windows copied into memory at a time


@dataclass(frozen=True)
class WindowParams:
    length_s: float = WINDOW_S
    hop_s: float = HOP_S
    # Share of a window that must be speech for it to be kept. 0 turns VAD off.
    min_speech: float = MIN_SPEECH_FRACTION

    def __post_init__(self) -> None:
        if not 0 <= self.min_speech <= 1:
            raise ValueError("the minimum speech fraction must be between 0 and 1")
        if self.length_s <= 0 or self.hop_s <= 0:
            raise ValueError("window length and hop must be positive")


@dataclass(frozen=True)
class SessionEmbeddings:
    session_id: str
    embeddings: np.ndarray  # (n_windows, dim) float32, unit L2 norm; kept windows only
    starts: np.ndarray      # (n_windows,) seconds from session start
    ends: np.ndarray        # (n_windows,) seconds
    extract_s: float        # decode + windowing + encoder time, when first extracted; no VAD
    device: str             # device it was extracted on
    from_cache: bool
    retained_fraction: float = 1.0  # windows kept / windows in the recording


@dataclass(frozen=True)
class ExtractionRun:
    sessions: list[SessionEmbeddings]
    wall_s: float           # whole run, encoder loading included
    encoder_load_s: float   # 0 when everything came from cache

    @property
    def n_cached(self) -> int:
        return sum(s.from_cache for s in self.sessions)


# --------------------------------------------------------------------------
# Windowing and normalisation
# --------------------------------------------------------------------------


def window_times(n_samples: int, params: WindowParams,
                 sr: int = SAMPLE_RATE) -> tuple[np.ndarray, np.ndarray]:
    """(starts_s, ends_s) of every full window in a recording."""
    length, hop = round(params.length_s * sr), round(params.hop_s * sr)
    n = 0 if n_samples < length else (n_samples - length) // hop + 1
    starts = np.arange(n) * hop / sr
    return starts, starts + length / sr


def split_windows(audio: np.ndarray, params: WindowParams = WindowParams(),
                  sr: int = SAMPLE_RATE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(windows, starts_s, ends_s). Only full windows are kept: a tail
    shorter than one window is dropped rather than zero-padded, since
    padding would change what the encoder hears. `windows` is a read-only
    view, so a long session is not duplicated in memory."""
    if audio.ndim != 1:
        raise ValueError(f"expected mono audio, got shape {audio.shape}")
    length, hop = round(params.length_s * sr), round(params.hop_s * sr)
    if audio.size < length:
        windows = np.empty((0, length), dtype=audio.dtype)
    else:
        windows = np.lib.stride_tricks.sliding_window_view(audio, length)[::hop]
    return windows, *window_times(audio.size, params, sr)


def kept_windows(speech: SpeechMask, params: WindowParams) -> np.ndarray:
    """For every full window of the session: is enough of it speech?"""
    fraction = speech.speech_fraction(*window_times(speech.n_samples, params))
    return fraction >= params.min_speech - 1e-9  # exactly the minimum counts


def retained_fraction(kept: np.ndarray) -> float:
    return float(kept.mean()) if kept.size else 0.0


def l2_normalise(x: np.ndarray) -> np.ndarray:
    """Scale every row to unit length.

    Done for the same reason kNN needs feature scaling: everything above the
    encoder compares embeddings by distance, and a distance is dominated by
    whatever has the largest magnitude. An embedding's length reflects
    nuisances such as loudness and recording quality rather than who is
    speaking, so without this, matching would partly compare magnitudes.
    (kNN scaling is per feature, this is per sample; the motive is the same.)
    On unit vectors, Euclidean and cosine distance rank pairs identically.
    """
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms == 0):
        raise ValueError("encoder produced a zero or non-finite embedding")
    return (x / norms).astype(np.float32)


def embed_audio(encoder: SpeakerEncoder, audio: np.ndarray,
                params: WindowParams = WindowParams(),
                kept: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(unit-norm embeddings, starts_s, ends_s) for every window of `audio`,
    or only those marked in `kept`. The others never reach the encoder."""
    windows, starts, ends = split_windows(audio, params)
    rows = np.arange(len(windows)) if kept is None else np.flatnonzero(kept)
    if len(rows) == 0:
        raise ValueError(f"no {params.length_s} s window to embed")
    chunks = [
        encoder.embed(windows[rows[i:i + CHUNK_WINDOWS]])  # fancy indexing copies
        for i in range(0, len(rows), CHUNK_WINDOWS)
    ]
    return l2_normalise(np.concatenate(chunks)), starts[rows], ends[rows]


# --------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------


def cache_key(encoder_name: str, params: WindowParams) -> str:
    """Everything that, if changed, makes a cached file stale. The pinned
    checkpoint revision counts as part of the encoder's identity."""
    spec = SPECS.get(encoder_name)
    return json.dumps({
        "encoder": encoder_name,
        "revision": spec.revision if spec else None,
        "window_s": float(params.length_s),
        "hop_s": float(params.hop_s),
        "min_speech": float(params.min_speech),
        "vad": MASK_KEY if params.min_speech > 0 else None,
    }, sort_keys=True)


def cache_path(cache_dir: Path, encoder_name: str, session_id: str) -> Path:
    if not SAFE_FILENAME.fullmatch(session_id):
        raise ValueError(f"session_id {session_id!r} cannot be used as a file name")
    return Path(cache_dir) / encoder_name / f"{session_id}.npz"


def load_cached(path: Path, key: str, session_id: str) -> SessionEmbeddings | None:
    """The cached embeddings, or None if absent, stale or unreadable."""
    if not path.exists():
        return None
    try:
        # Open the file ourselves: np.load leaks the handle on a truncated
        # file, and Windows cannot then replace it.
        with path.open("rb") as f, np.load(f, allow_pickle=False) as z:
            if str(z["key"]) != key:
                log.info("session %s: encoder, window or VAD settings changed, re-extracting", session_id)
                return None
            return SessionEmbeddings(session_id, z["embeddings"], z["starts"], z["ends"],
                                     float(z["extract_s"]), str(z["device"]), from_cache=True,
                                     retained_fraction=float(z["retained_fraction"]))
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
        log.warning("session %s: unreadable cache file, re-extracting: %s", session_id, exc)
        return None


def save_cache(path: Path, key: str, s: SessionEmbeddings) -> None:
    """Write via a temporary file, so an interrupted run leaves no half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("wb") as f:
        np.savez(f, embeddings=s.embeddings, starts=s.starts, ends=s.ends,
                 key=key, extract_s=s.extract_s, device=s.device,
                 retained_fraction=s.retained_fraction)
    tmp.replace(path)


# --------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------


def select_sessions(sessions: Sequence[SessionMeta], which: str) -> list[SessionMeta]:
    """`which` is "all" or a comma-separated list of session ids."""
    if which.strip().lower() == "all":
        return list(sessions)
    wanted = [w.strip() for w in which.split(",") if w.strip()]
    by_id = {s.session_id: s for s in sessions}
    unknown = [w for w in wanted if w not in by_id]
    if unknown or not wanted:
        raise ValueError(f"unknown session id(s) {unknown}; known: {sorted(by_id)}")
    return [by_id[w] for w in dict.fromkeys(wanted)]


def vad_folder(cache_dir: Path) -> Path:
    return Path(cache_dir) / "vad"


def retained_fractions(
    sessions: Iterable[SessionMeta],
    params: WindowParams,
    vad_dir: Path,
    load_vad: Callable[[], SpeechDetector] | None = None,
) -> Iterator[tuple[SessionMeta, float | Exception]]:
    """Share of each session's windows that extraction would keep, or the
    error that stops the recording from being read. No encoder is involved.
    Yields as it goes: the first time, each session takes a while."""
    detect: SpeechDetector | None = None
    for meta in sessions:
        speech = vad.load_mask(vad_dir, meta.session_id)
        if speech is None:
            detect = detect or (load_vad or vad.load_silero)()
            try:
                speech = vad.detect_speech(meta.session_id, load_audio(meta.audio_path), detect,
                                           vad_dir)
            except (OSError, ValueError, RuntimeError) as exc:  # a broken file, not a broken run
                yield meta, exc
                continue
        yield meta, retained_fraction(kept_windows(speech, params))


def extract_sessions(
    sessions: Iterable[SessionMeta],
    encoder_name: str,
    load_encoder: Callable[[], SpeakerEncoder],
    params: WindowParams = WindowParams(),
    cache_dir: Path = CACHE_DIR,
    device: str = "cpu",
    vad_dir: Path | None = None,
    load_vad: Callable[[], SpeechDetector] | None = None,
) -> ExtractionRun:
    """Embed the speech of each session, reading the cache where valid.

    `load_encoder` and `load_vad` (default: Silero) are each called at most
    once, and only when first needed. Each session is cached as soon as it
    is done, so a failed or interrupted run resumes where it stopped.

    `vad_dir` defaults to <cache_dir>/vad. Sessions with no window to keep
    are reported together at the end, so one bad recording does not cost
    the others.
    """
    t_run = time.perf_counter()
    key = cache_key(encoder_name, params)
    vad_dir = vad_folder(cache_dir) if vad_dir is None else Path(vad_dir)
    encoder: SpeakerEncoder | None = None
    encoder_load_s = 0.0
    detect: SpeechDetector | None = None
    empty: list[str] = []
    out: list[SessionEmbeddings] = []
    for meta in sessions:
        path = cache_path(cache_dir, encoder_name, meta.session_id)
        result = load_cached(path, key, meta.session_id)
        if result is None:
            if encoder is None:  # first, so an unavailable one fails at once
                t0 = time.perf_counter()
                encoder = load_encoder()
                encoder_load_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            audio = load_audio(meta.audio_path)
            decode_s = time.perf_counter() - t0
            if params.min_speech > 0:
                speech = vad.load_mask(vad_dir, meta.session_id)
                if speech is None:
                    detect = detect or (load_vad or vad.load_silero)()
                    speech = vad.detect_speech(meta.session_id, audio, detect, vad_dir)
                elif speech.n_samples != audio.size:
                    raise ValueError(f"session {meta.session_id}: the recording changed since its "
                                     f"speech mask was cached; delete {vad_dir.name}/"
                                     f"{meta.session_id}.npz and run again")
                kept = kept_windows(speech, params)
            else:
                kept = np.ones(len(window_times(audio.size, params)[0]), dtype=bool)
            if not kept.any():
                empty.append(meta.session_id)
                continue
            t0 = time.perf_counter()
            embeddings, starts, ends = embed_audio(encoder, audio, params, kept)
            result = SessionEmbeddings(meta.session_id, embeddings, starts, ends,
                                       decode_s + time.perf_counter() - t0, device,
                                       from_cache=False, retained_fraction=retained_fraction(kept))
            save_cache(path, key, result)
        out.append(result)
    if empty:
        raise ValueError(f"no speech to embed in {', '.join(empty)}: broken recording? Remove it "
                         "from sessions.yaml. The other sessions were extracted and cached")
    return ExtractionRun(out, time.perf_counter() - t_run, encoder_load_s)
