"""Looking up and listening: for a human, never for the pipeline.

Nothing here feeds clustering, the registry, linking, the threshold or the
scores, which use no voice-to-person label. What is written is for reading:

  auto   find the voices nearest to somebody's reference clip
  pairs  let a human listen to the links evaluate.py found ambiguous

References are optional, for everyone or for some people:
  references/<code>/<any name>.wav   cut from session audio, not enrolment
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import logging
import subprocess
import sys
from dataclasses import asdict, dataclass, fields, replace
from itertools import zip_longest
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import soundfile as sf

from voicereg.config import SAMPLE_RATE
from voicereg.encoders import SpeakerEncoder
from voicereg.extract import (
    SessionEmbeddings,
    WindowParams,
    cache_key,
    cache_path,
    embed_audio,
    l2_normalise,
    load_cached,
    save_cache,
)
from voicereg.ingest import PARTICIPANT_CODE, VIDEO_EXTS, WAV_EXTS, SessionMeta, load_audio
from voicereg.session import Centroid, cluster_session, uninterrupted_runs

log = logging.getLogger(__name__)

MIN_REFERENCE_S = 1.0
CLIP_S = 5.0


# --------------------------------------------------------------------------
# Voices of a session, from cache
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class SessionVoices:
    session: SessionEmbeddings
    labels: np.ndarray
    centroids: list[Centroid]


def load_voices(session_id: str, encoder: str, params: WindowParams,
                cache_dir: Path) -> SessionVoices | None:
    """Cluster a session's cached embeddings; None if it was not extracted.
    Clustering is deterministic, so voice numbers are stable across runs."""
    session = load_cached(cache_path(cache_dir, encoder, session_id),
                          cache_key(encoder, params), session_id)
    if session is None:
        return None
    return SessionVoices(session, *cluster_session(session))


# --------------------------------------------------------------------------
# Mode 1: automatic labels from references
# --------------------------------------------------------------------------


def find_references(folder: Path) -> dict[str, list[Path]]:
    """Clips per participant code. An absent or empty folder gives {}."""
    folder = Path(folder)
    if not folder.is_dir():
        return {}
    people = sorted(p for p in folder.iterdir() if p.is_dir())
    n_bad = sum(not PARTICIPANT_CODE.fullmatch(p.name) for p in people)
    if n_bad:  # the folder may be called after a person: do not echo it
        raise ValueError(f"{n_bad} folder(s) in {folder.name}/ are not named by code, e.g. S007")
    clips = {p.name: sorted(f for f in p.iterdir() if f.suffix.lower() in WAV_EXTS | VIDEO_EXTS)
             for p in people}
    return {code: files for code, files in clips.items() if files}


def reference_vectors(
    references: Mapping[str, Sequence[Path]],
    encoder_name: str,
    load_encoder: Callable[[], SpeakerEncoder],
    params: WindowParams,
    cache_dir: Path,
    device: str = "cpu",
) -> dict[str, np.ndarray]:
    """(n_clips, dim) unit vectors per person, one per clip, cached.

    Cache entries are named by the clip's content, so an edited clip is
    embedded again and its file name, which may be a person's, is not kept.
    Clips were cut by hand around one person's speech, so no VAD is applied.
    """
    params = replace(params, min_speech=0)
    key = cache_key(encoder_name, params)
    encoder: SpeakerEncoder | None = None
    out: dict[str, list[np.ndarray]] = {}
    for code, files in references.items():
        for n, file in enumerate(files, 1):
            clip_id = f"{code}.{hashlib.sha256(file.read_bytes()).hexdigest()[:16]}"
            path = cache_path(Path(cache_dir) / encoder_name, "references", clip_id)
            clip = load_cached(path, key, clip_id)
            if clip is None:
                audio = load_audio(file)
                if audio.size < MIN_REFERENCE_S * SAMPLE_RATE:
                    log.warning("%s: clip %d is shorter than %.0f s, ignored",
                                code, n, MIN_REFERENCE_S)
                    continue
                encoder = encoder or load_encoder()
                if audio.size < round(params.length_s * SAMPLE_RATE):
                    # Quiet people may have no 3 s segment: embed what there is.
                    vectors = l2_normalise(encoder.embed(audio[None]))
                    starts, ends = np.zeros(1), np.array([audio.size / SAMPLE_RATE])
                else:
                    vectors, starts, ends = embed_audio(encoder, audio, params)
                clip = SessionEmbeddings(clip_id, vectors, starts, ends, 0.0, device, False)
                save_cache(path, key, clip)
            out.setdefault(code, []).append(
                l2_normalise(clip.embeddings.mean(axis=0, keepdims=True))[0])
    return {code: np.stack(v) for code, v in out.items()}


@dataclass(frozen=True)
class AutoLabel:
    encoder: str
    session_id: str
    voice: int
    label: str  # participant code, or "" when not confident
    nearest: str
    similarity: float | None
    runner_up: str
    runner_up_similarity: float | None


def label_voice(vector: np.ndarray, references: Mapping[str, np.ndarray], min_similarity: float,
                margin: float) -> tuple[str, list[tuple[str, float]]]:
    """(label or "", people ranked by similarity).

    Two conditions, because references are partial. The margin over the
    runner-up separates two referenced people. The minimum similarity
    catches a voice whose owner has no reference: somebody is always
    nearest, and may well lead the runner-up by chance.
    """
    ranked = sorted(((code, float((refs @ vector).max())) for code, refs in references.items()),
                    key=lambda r: (-r[1], r[0]))
    if not ranked or ranked[0][1] < min_similarity:
        return "", ranked
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < margin:
        return "", ranked
    return ranked[0][0], ranked


def auto_label(encoder: str, centroids: Iterable[Centroid], references: Mapping[str, np.ndarray],
               min_similarity: float, margin: float) -> list[AutoLabel]:
    """Label the voices of ONE session; voice numbers follow `centroids`."""
    out = []
    for voice, c in enumerate(centroids):
        label, ranked = label_voice(c.vector, references, min_similarity, margin)
        (n1, s1), (n2, s2) = (ranked + [("", None), ("", None)])[:2]
        out.append(AutoLabel(encoder, c.session_id, voice, label, n1, s1, n2, s2))
    return out


def write_auto_labels(path: Path, encoder: str, labels: Sequence[AutoLabel]) -> None:
    """Replace this encoder's rows, keeping those of other encoders."""
    names = [f.name for f in fields(AutoLabel)]
    kept = [r for r in _read_csv(path, names) if r["encoder"] != encoder]
    _write_csv(path, names, [*kept, *map(asdict, labels)])


# --------------------------------------------------------------------------
# Mode 2: ambiguous pairs, written by evaluate.py, settled by a human
# --------------------------------------------------------------------------

# Why a link is ambiguous, most basic problem first.
REASONS = ("no_roster_match", "possible_collision", "near_threshold")


@dataclass(frozen=True)
class AmbiguousLink:
    """Two voices the system linked (or nearly did) and cannot settle."""

    encoder: str
    session_a: str
    voice_a: int
    session_b: str
    voice_b: int
    reason: str
    severity: float  # larger = ask sooner, compared within one reason only

    def __post_init__(self) -> None:
        if self.reason not in REASONS:
            raise ValueError(f"reason must be one of {REASONS}")
        if (self.session_a, self.voice_a) == (self.session_b, self.voice_b):
            raise ValueError("a link needs two different voices")

    @property
    def key(self) -> tuple:
        return pair_key(self.encoder, self.session_a, self.voice_a, self.session_b, self.voice_b)


def pair_key(encoder: str, session_a: str, voice_a: int | str, session_b: str,
             voice_b: int | str) -> tuple:
    """Identifies a pair whichever way round it is written."""
    return (encoder, *sorted([(session_a, int(voice_a)), (session_b, int(voice_b))]))


def write_queue(path: Path, links: Sequence[AmbiguousLink]) -> None:
    """For evaluate.py: replace the list of links that need a human."""
    _write_csv(path, [f.name for f in fields(AmbiguousLink)], map(asdict, links))


def read_queue(path: Path) -> list[AmbiguousLink]:
    return [
        AmbiguousLink(r["encoder"], r["session_a"], int(r["voice_a"]), r["session_b"],
                      int(r["voice_b"]), r["reason"], float(r["severity"]))
        for r in _read_csv(path, [f.name for f in fields(AmbiguousLink)])
    ]


def prioritise(links: Iterable[AmbiguousLink], done: set[tuple], n: int) -> list[AmbiguousLink]:
    """The next `n` unanswered pairs, each asked once.

    Takes turns between the reasons, most severe first within each, so that
    many cases of one kind cannot crowd out another in a short sitting.
    """
    links = list(links)
    by_reason = [sorted((k for k in links if k.reason == reason), key=lambda k: -k.severity)
                 for reason in REASONS]
    seen, out = set(done), []
    for link in (k for turn in zip_longest(*by_reason) for k in turn if k is not None):
        if link.key not in seen:
            seen.add(link.key)
            out.append(link)
    return out[:n]


def clip_span(voices: SessionVoices, voice: int, clip_s: float = CLIP_S) -> tuple[float, float]:
    """(start, duration) of a clip from the middle of the voice's longest
    uninterrupted run, the part least likely to contain anyone else."""
    s, idx = voices.session, np.flatnonzero(voices.labels == voice)
    if idx.size == 0:
        raise ValueError(f"session {s.session_id} has no voice {voice}; is the queue out of date?")
    runs = uninterrupted_runs(idx, s.starts)
    start, end = max(((s.starts[r[0]], s.ends[r[-1]]) for r in runs), key=lambda t: t[1] - t[0])
    duration = min(clip_s, end - start)
    return float((start + end - duration) / 2), float(duration)


VERIFIED_FIELDS = ["encoder", "session_a", "voice_a", "start_a", "session_b", "voice_b", "start_b",
                   "reason", "answer", "answered_at"]
ANSWERS = {"s": "same", "d": "different", "u": "unsure"}


def answered_pairs(path: Path) -> set[tuple]:
    return {pair_key(r["encoder"], r["session_a"], r["voice_a"], r["session_b"], r["voice_b"])
            for r in _read_csv(path, VERIFIED_FIELDS)}


def append_answer(path: Path, row: Mapping[str, object]) -> None:
    """Append one answer and close the file, so quitting never loses any."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, VERIFIED_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def verify_pairs(
    links: Sequence[AmbiguousLink],
    sessions: Mapping[str, SessionMeta],
    voices_of: Callable[[str, str], SessionVoices | None],
    out_csv: Path,
    play: Callable[[np.ndarray], None],
    ask: Callable[[str], str],
    say: Callable[[str], None],
) -> int:
    """Play and ask about each pair; returns how many were answered.

    The listener is told neither the similarity nor why the pair was
    chosen: knowing either would bias the answer.
    """
    answered = 0
    for i, link in enumerate(links, 1):
        clips, starts = [], []
        for session_id, voice in ((link.session_a, link.voice_a), (link.session_b, link.voice_b)):
            voices = voices_of(link.encoder, session_id)
            if voices is None or session_id not in sessions:
                raise ValueError(f"session {session_id}: not in sessions.yaml or not extracted "
                                 f"with {link.encoder}")
            start, duration = clip_span(voices, voice)
            clips.append(load_audio(sessions[session_id].audio_path, start_s=start,
                                    duration_s=duration))
            starts.append(round(start, 2))
        choice = "r"
        while choice not in (*ANSWERS, "q"):
            if choice == "r":
                for side, clip in zip("AB", clips):
                    say(f"Pair {i}/{len(links)}: playing {side}")
                    play(clip)
            choice = ask("Same person? [s]ame, [d]ifferent, [u]nsure, [r]eplay, [q]uit: ")
            choice = choice.strip().lower()[:1]
        if choice == "q":
            break
        append_answer(out_csv, {
            "encoder": link.encoder,
            "session_a": link.session_a, "voice_a": link.voice_a, "start_a": starts[0],
            "session_b": link.session_b, "voice_b": link.voice_b, "start_b": starts[1],
            "reason": link.reason, "answer": ANSWERS[choice],
            "answered_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        })
        answered += 1
    return answered


def wav_bytes(audio: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    """16-bit WAV in memory, scaled to a common peak so quiet voices are audible."""
    peak = float(np.abs(audio).max(initial=0.0))
    buf = io.BytesIO()
    sf.write(buf, audio * (0.9 / peak) if peak > 0 else audio, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def play_audio(audio: np.ndarray) -> None:
    """Play and wait. From memory: no audio is written to disk."""
    data = wav_bytes(audio)
    if sys.platform == "win32":
        import winsound

        winsound.PlaySound(data, winsound.SND_MEMORY)
    else:
        subprocess.run(["ffplay", "-nodisp", "-autoexit", "-loglevel", "error", "-"],
                       input=data, check=True)


# --------------------------------------------------------------------------
# CSV
# --------------------------------------------------------------------------


def _read_csv(path: Path, expected: Sequence[str]) -> list[dict[str, str]]:
    if not Path(path).exists():
        return []
    with Path(path).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if reader.fieldnames is not None and list(reader.fieldnames) != list(expected):
        raise ValueError(f"{Path(path).name}: expected columns {list(expected)}")
    return rows


def _write_csv(path: Path, names: Sequence[str], rows: Iterable[Mapping[str, object]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, names)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
