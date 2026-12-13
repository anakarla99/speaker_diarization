"""Load sessions, roster, enrolment clips, VoxCeleb subset; chronological splits.

All audio is returned as float32 mono at 16 kHz. Raw audio is only ever
read from local disk; nothing here writes audio anywhere.

Identities are codes (P001, S014). No participant name is read from any
file: sessions.yaml may hold only the four session fields, roster.yaml only
codes, and enrolment clips must be named by code. Error messages never echo
a value that failed the code check, since it could be a name.
"""

from __future__ import annotations

import datetime as dt
import math
import re
import shutil
import subprocess
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import soundfile as sf
import yaml
from scipy.signal import resample_poly

TARGET_SR = 16_000

WAV_EXTS = frozenset({".wav"})
VIDEO_EXTS = frozenset({".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"})

PARTICIPANT_CODE = re.compile(r"^[PS]\d{3}$")
ENROLMENT_MIN_S = 30.0
ENROLMENT_MAX_S = 60.0

SESSION_FIELDS = frozenset({"session_id", "module_id", "date", "audio_file"})


# --------------------------------------------------------------------------
# Data types
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SessionMeta:
    session_id: str
    module_id: str
    date: dt.date
    audio_path: Path


@dataclass(frozen=True)
class Session:
    meta: SessionMeta
    audio: np.ndarray  # float32, mono, TARGET_SR
    sample_rate: int = TARGET_SR


@dataclass(frozen=True)
class Splits:
    bootstrap: list[SessionMeta]
    validation: list[SessionMeta]
    final: list[SessionMeta]


# --------------------------------------------------------------------------
# Audio decoding
# --------------------------------------------------------------------------


def to_mono(audio: np.ndarray) -> np.ndarray:
    """Average channels. Accepts (n,) or (n, channels)."""
    if audio.ndim == 1:
        return audio
    if audio.ndim == 2:
        return audio.mean(axis=1)
    raise ValueError(f"expected 1-D or 2-D audio, got shape {audio.shape}")


def resample(audio: np.ndarray, sr_in: int, sr_out: int = TARGET_SR) -> np.ndarray:
    """Polyphase resampling by the exact rational ratio sr_out/sr_in."""
    if sr_in == sr_out:
        return audio
    g = math.gcd(sr_in, sr_out)
    return resample_poly(audio, sr_out // g, sr_in // g)


def read_wav(path: Path, sr: int = TARGET_SR, start_s: float = 0.0,
             duration_s: float | None = None) -> np.ndarray:
    sr_in = sf.info(path).samplerate
    frames = -1 if duration_s is None else round(duration_s * sr_in)
    audio, _ = sf.read(path, frames=frames, start=round(start_s * sr_in), dtype="float32")
    return resample(to_mono(audio), sr_in, sr).astype(np.float32)


def ffmpeg_command(path: Path, sr: int = TARGET_SR, start_s: float = 0.0,
                   duration_s: float | None = None) -> list[str]:
    """Decode the first audio stream to raw float32 mono PCM on stdout."""
    seek = ["-ss", f"{start_s:.3f}"] if start_s > 0 else []
    length = ["-t", f"{duration_s:.3f}"] if duration_s is not None else []
    return [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        *seek, *length, "-i", str(path),
        "-vn", "-ac", "1", "-ar", str(sr),
        "-f", "f32le", "-acodec", "pcm_f32le",
        "pipe:1",
    ]


def read_video(path: Path, sr: int = TARGET_SR, start_s: float = 0.0,
               duration_s: float | None = None) -> np.ndarray:
    """Extract audio from a video file via ffmpeg, piped (no temp files)."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH; needed to read video files")
    proc = subprocess.run(ffmpeg_command(path, sr, start_s, duration_s), capture_output=True,
                          check=False)
    if proc.returncode != 0:
        msg = proc.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed on {path.name}: {msg}")
    audio = np.frombuffer(proc.stdout, dtype="<f4").astype(np.float32)
    if audio.size == 0:
        raise ValueError(f"{path.name}: no audio stream decoded")
    return audio


def load_audio(path: Path, sr: int = TARGET_SR, start_s: float = 0.0,
               duration_s: float | None = None) -> np.ndarray:
    """Load .wav or a video file as float32 mono at `sr`, or just a part of it."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in WAV_EXTS:
        return read_wav(path, sr, start_s, duration_s)
    if ext in VIDEO_EXTS:
        return read_video(path, sr, start_s, duration_s)
    raise ValueError(f"unsupported file type {ext!r}: expected .wav or one of {sorted(VIDEO_EXTS)}")


# --------------------------------------------------------------------------
# Sessions
# --------------------------------------------------------------------------


def _parse_date(value: object, session_id: str) -> dt.date:
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    if isinstance(value, str):
        return dt.date.fromisoformat(value)
    raise ValueError(f"session {session_id}: date must be ISO 8601 (YYYY-MM-DD), got {value!r}")


def parse_session_entry(entry: dict, base_dir: Path) -> SessionMeta:
    """Validate one sessions.yaml entry. Unknown keys are rejected so no
    free-text field (e.g. a name) can ride along into the pipeline."""
    keys = set(entry)
    if keys != SESSION_FIELDS:
        missing, extra = SESSION_FIELDS - keys, keys - SESSION_FIELDS
        raise ValueError(
            f"sessions.yaml entry must have exactly {sorted(SESSION_FIELDS)}; "
            f"missing={sorted(missing)} unexpected={sorted(extra)}"
        )
    sid = str(entry["session_id"])
    return SessionMeta(
        session_id=sid,
        module_id=str(entry["module_id"]),
        date=_parse_date(entry["date"], sid),
        audio_path=base_dir / str(entry["audio_file"]),
    )


def load_sessions_index(yaml_path: Path) -> list[SessionMeta]:
    """Read sessions.yaml. Audio paths are resolved relative to its folder.

    Format:
        sessions:
          - session_id: M1-01
            module_id: M1
            date: 2026-09-01
            audio_file: m1_01.mp4
    """
    yaml_path = Path(yaml_path)
    doc = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    entries = doc.get("sessions")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{yaml_path.name}: expected a non-empty 'sessions' list")
    metas = [parse_session_entry(e, yaml_path.parent) for e in entries]
    ids = [m.session_id for m in metas]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"{yaml_path.name}: duplicate session_id(s) {dupes}")
    return metas


def load_session(path: Path, sessions_yaml: Path | None = None, sr: int = TARGET_SR) -> Session:
    """Load one session's audio plus its metadata from sessions.yaml.

    `sessions_yaml` defaults to sessions.yaml next to the audio file.
    """
    path = Path(path)
    sessions_yaml = Path(sessions_yaml) if sessions_yaml else path.parent / "sessions.yaml"
    matches = [
        m for m in load_sessions_index(sessions_yaml)
        if m.audio_path.resolve() == path.resolve()
    ]
    if not matches:
        raise KeyError(f"{path.name} is not listed in {sessions_yaml.name}")
    if len(matches) > 1:
        raise ValueError(f"{path.name} is listed more than once in {sessions_yaml.name}")
    return Session(meta=matches[0], audio=load_audio(path, sr), sample_rate=sr)


# --------------------------------------------------------------------------
# Roster
# --------------------------------------------------------------------------

PROFESSOR_CODE = re.compile(r"^P\d{3}$")
STUDENT_CODE = re.compile(r"^S\d{3}$")
ROSTER_FIELDS = frozenset({"professors", "students"})


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects repeated keys. Plain YAML loading keeps the
    last one, which would silently discard a whole module's roster."""


def _unique_mapping(loader: yaml.SafeLoader, node: yaml.MappingNode) -> dict:
    keys = [loader.construct_object(k, deep=True) for k, _ in node.value]
    if len(keys) != len(set(keys)):
        raise ValueError(f"duplicate key in mapping at line {node.start_mark.line + 1}")
    return loader.construct_mapping(node, deep=True)


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping
)


@dataclass(frozen=True)
class ModuleRoster:
    professors: tuple[str, ...]  # several may share the module's sessions
    students: frozenset[str]


@dataclass(frozen=True)
class Roster:
    """Who belongs to which module, and which module each session is.

    This is enrolment, not observed presence: someone on the roster may
    have missed a session or never spoken in it. Professors who share a
    module may each teach only some of its sessions; the roster does not
    say which.
    """

    modules: Mapping[str, ModuleRoster]
    session_modules: Mapping[str, str]  # session_id -> module_id

    def _module(self, module_id: str) -> ModuleRoster:
        if module_id not in self.modules:
            raise KeyError(f"module {module_id} has no roster entry")
        return self.modules[module_id]

    def _module_of_session(self, session_id: str) -> str:
        if session_id not in self.session_modules:
            raise KeyError(f"session {session_id} is not listed in sessions.yaml")
        return self.session_modules[session_id]

    def people_in(self, module_id: str) -> set[str]:
        """The module's cohort: its students and its professors."""
        m = self._module(module_id)
        return {*m.professors, *m.students}

    def professors_of(self, module_id: str) -> list[str]:
        return list(self._module(module_id).professors)

    def professor_counts(self) -> dict[str, int]:
        return {m: len(r.professors) for m, r in self.modules.items()}

    def module_of(self, professor_code: str) -> str:
        """The one module this professor teaches."""
        found = [m for m, r in self.modules.items() if professor_code in r.professors]
        if not found:
            raise KeyError("code is not a professor of any module")
        if len(found) > 1:
            raise AssertionError(f"{professor_code} is a professor of several modules: {sorted(found)}")
        return found[0]

    def modules_of(self, person_code: str) -> set[str]:
        found = {m for m in self.modules if person_code in self.people_in(m)}
        if not found:
            raise KeyError("person code is not in any module's roster")
        return found

    def attendance_vector(self, person_code: str, session_ids: Iterable[str]) -> set[str]:
        """Those of `session_ids` the person is expected at, from their modules."""
        modules = self.modules_of(person_code)
        return {s for s in session_ids if self._module_of_session(s) in modules}

    def expected_headcount(self, session_id: str) -> int:
        """Number of people expected in the session: every student and ONE
        professor, as those who share a module take turns."""
        return len(self._module(self._module_of_session(session_id)).students) + 1


def parse_module_roster(module_id: str, entry: object) -> ModuleRoster:
    """Validate one roster.yaml module entry."""
    if not isinstance(entry, dict) or set(entry) != ROSTER_FIELDS:
        raise ValueError(f"module {module_id}: entry must have exactly {sorted(ROSTER_FIELDS)}")
    for group, pattern, example in (("professors", PROFESSOR_CODE, "P002"),
                                    ("students", STUDENT_CODE, "S014")):
        codes = entry[group]
        if not isinstance(codes, list) or not codes:
            raise ValueError(f"module {module_id}: {group} must be a non-empty list")
        n_bad = sum(not (isinstance(c, str) and pattern.fullmatch(c)) for c in codes)
        if n_bad:
            raise ValueError(f"module {module_id}: {n_bad} of the {group} not a code like {example}")
        dupes = sorted({c for c in codes if codes.count(c) > 1})
        if dupes:
            raise ValueError(f"module {module_id}: duplicate code(s) {dupes} in {group}")
    return ModuleRoster(tuple(entry["professors"]), frozenset(entry["students"]))


def load_roster(path: Path, sessions_yaml: Path | None = None) -> Roster:
    """Read roster.yaml, plus the session -> module map from sessions.yaml.
    A professor may appear in one module only.

    `sessions_yaml` defaults to sessions.yaml next to the roster.

    Format:
        modules:
          MOD_B:
            professors: [P002, P003]   # always a list, also for one
            students: [S001, S004]
    """
    path = Path(path)
    sessions_yaml = Path(sessions_yaml) if sessions_yaml else path.parent / "sessions.yaml"
    doc = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    if not isinstance(doc, dict) or set(doc) != {"modules"}:
        raise ValueError(f"{path.name}: expected a single top-level 'modules' mapping")
    if not isinstance(doc["modules"], dict) or not doc["modules"]:
        raise ValueError(f"{path.name}: 'modules' must be a non-empty mapping")
    roster = Roster(
        modules={str(m): parse_module_roster(str(m), e) for m, e in doc["modules"].items()},
        session_modules={s.session_id: s.module_id for s in load_sessions_index(sessions_yaml)},
    )
    for professor in sorted({p for m in roster.modules.values() for p in m.professors}):
        try:
            roster.module_of(professor)
        except AssertionError as exc:
            raise ValueError(f"{path.name}: {exc}") from None
    return roster


# --------------------------------------------------------------------------
# Hand-tagged label tracks
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Segment:
    """A stretch of a session in which one person was tagged by ear."""

    start_s: float
    end_s: float
    person: str


def load_label_track(path: Path) -> list[Segment]:
    """Read an Audacity label track (File > Export > Export Labels).

    One "start<TAB>end<TAB>code" per line, in seconds from the session
    start. Tagging part of a session is fine; untagged time is unknown, not
    silence. A label that is not a code may be a name: it is never echoed.
    """
    path = Path(path)
    segments = []
    for n, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip() or line.startswith("\\"):  # "\\": spectral selection, ignored
            continue
        fields = line.split("\t")
        where = f"{path.name}, line {n}"
        if len(fields) != 3:
            raise ValueError(f"{where}: expected start, end and label separated by tabs")
        try:
            start, end = (float(x.replace(",", ".")) for x in fields[:2])
        except ValueError:
            raise ValueError(f"{where}: start and end must be numbers of seconds") from None
        if not 0 <= start < end:
            raise ValueError(f"{where}: the label must cover some time (a region, not a point)")
        person = fields[2].strip()
        if not PARTICIPANT_CODE.fullmatch(person):
            raise ValueError(f"{where}: the label must be a participant code like S014")
        segments.append(Segment(start, end, person))
    return segments


# --------------------------------------------------------------------------
# Enrolment clips
# --------------------------------------------------------------------------


def load_enrolment_clips(directory: Path, sr: int = TARGET_SR) -> dict[str, np.ndarray]:
    """Load reference clips named by participant code: P001.wav, S014.mp4, ...

    Any file whose stem is not a code is an error, not a skip: a file named
    after a person must never be silently tolerated in the data folder.
    """
    directory = Path(directory)
    files = sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in WAV_EXTS | VIDEO_EXTS
    )
    bad = [p.name for p in files if not PARTICIPANT_CODE.match(p.stem)]
    if bad:
        raise ValueError(
            f"{len(bad)} enrolment file(s) not named by participant code "
            f"(expected e.g. P001.wav / S014.wav); rename them before loading"
        )
    clips: dict[str, np.ndarray] = {}
    for p in files:
        if p.stem in clips:
            raise ValueError(f"more than one enrolment clip for {p.stem}")
        audio = load_audio(p, sr)
        dur = audio.size / sr
        if not ENROLMENT_MIN_S <= dur <= ENROLMENT_MAX_S:
            warnings.warn(
                f"enrolment clip {p.stem} is {dur:.1f}s, outside the expected "
                f"{ENROLMENT_MIN_S:.0f}-{ENROLMENT_MAX_S:.0f}s",
                stacklevel=2,
            )
        clips[p.stem] = audio
    return clips


# --------------------------------------------------------------------------
# VoxCeleb subset
# --------------------------------------------------------------------------


def load_voxceleb_subset(
    directory: Path,
    n_speakers: int,
    n_sessions_each: int,
    sr: int = TARGET_SR,
) -> list[tuple[str, str, np.ndarray]]:
    """Load (speaker_id, session_id, audio) from a VoxCeleb1-style tree:

        directory/<speaker_id>/<session_id>/<utterance>.wav

    A session is one source video; its utterances are concatenated in
    filename order. Selection is deterministic: speakers and sessions are
    taken in sorted order, skipping speakers with too few sessions.
    """
    if n_speakers < 1 or n_sessions_each < 1:
        raise ValueError("n_speakers and n_sessions_each must be >= 1")
    directory = Path(directory)
    out: list[tuple[str, str, np.ndarray]] = []
    n_taken = 0
    for spk_dir in sorted(p for p in directory.iterdir() if p.is_dir()):
        sess_dirs = sorted(
            d for d in spk_dir.iterdir()
            if d.is_dir() and any(f.suffix.lower() in WAV_EXTS for f in d.iterdir())
        )
        if len(sess_dirs) < n_sessions_each:
            continue
        for sess_dir in sess_dirs[:n_sessions_each]:
            utts = sorted(f for f in sess_dir.iterdir() if f.suffix.lower() in WAV_EXTS)
            audio = np.concatenate([read_wav(f, sr) for f in utts])
            out.append((spk_dir.name, sess_dir.name, audio))
        n_taken += 1
        if n_taken == n_speakers:
            return out
    raise ValueError(
        f"only {n_taken} speaker(s) in {directory} have >= {n_sessions_each} "
        f"sessions; asked for {n_speakers}"
    )


# --------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------

BOOTSTRAP_FRAC = 0.6
VALIDATION_FRAC = 0.2
# final gets the remainder (~0.2)


def split_sizes(n: int) -> tuple[int, int, int]:
    """(bootstrap, validation, final) counts for a module with n sessions.

    Validation and final each get round(0.2 n) but at least 1; bootstrap
    gets the rest. 3 -> 1/1/1, 5 -> 3/1/1, 10 -> 6/2/2.
    """
    if n < 3:
        raise ValueError(f"a module needs >= 3 sessions to appear in every split, got {n}")
    n_val = max(1, round(VALIDATION_FRAC * n))
    n_fin = max(1, round((1 - BOOTSTRAP_FRAC - VALIDATION_FRAC) * n))
    return n - n_val - n_fin, n_val, n_fin


def make_splits(sessions: Sequence[SessionMeta]) -> Splits:
    """Split sessions CHRONOLOGICALLY WITHIN EACH MODULE.

    For each module: sort by date, first ~60% -> bootstrap, next ~20% ->
    validation, last ~20% -> final.

    DO NOT replace this with a random or shuffled split. That would be a
    methodological error, not a simplification: in deployment the registry
    has seen past sessions and never future ones, and the same people
    recur across a module's sessions. A random split lets the registry be
    built from sessions that happen after the ones it is scored on, which
    leaks the future into the past and inflates every linking metric. The
    final split is the latest sessions, held back and scored ONCE.
    """
    by_module: dict[str, list[SessionMeta]] = defaultdict(list)
    for s in sessions:
        by_module[s.module_id].append(s)

    bootstrap: list[SessionMeta] = []
    validation: list[SessionMeta] = []
    final: list[SessionMeta] = []
    for module_id in sorted(by_module):
        # session_id breaks same-day ties so the split is deterministic.
        ordered = sorted(by_module[module_id], key=lambda s: (s.date, s.session_id))
        try:
            n_boot, n_val, _ = split_sizes(len(ordered))
        except ValueError as exc:
            raise ValueError(f"module {module_id}: {exc}") from None
        bootstrap += ordered[:n_boot]
        validation += ordered[n_boot:n_boot + n_val]
        final += ordered[n_boot + n_val:]

    splits = Splits(bootstrap, validation, final)
    check_splits(splits, sessions)
    return splits


def check_splits(splits: Splits, sessions: Sequence[SessionMeta]) -> None:
    """Raise AssertionError if any invariant is broken. Explicit raises,
    not `assert`, so the checks survive `python -O`."""
    parts = {"bootstrap": splits.bootstrap, "validation": splits.validation, "final": splits.final}
    modules = {s.module_id for s in sessions}

    for name, part in parts.items():
        absent = modules - {s.module_id for s in part}
        if absent:
            raise AssertionError(f"module(s) {sorted(absent)} absent from {name} split")

    seen: dict[str, str] = {}
    for name, part in parts.items():
        for s in part:
            if s.session_id in seen:
                raise AssertionError(
                    f"session {s.session_id} in both {seen[s.session_id]} and {name}"
                )
            seen[s.session_id] = name

    if set(seen) != {s.session_id for s in sessions}:
        raise AssertionError("splits do not cover exactly the input sessions")

    # Chronology: within a module, every bootstrap session precedes (or ties)
    # every validation session, which precedes every final session.
    for m in modules:
        b, v, f = ([s.date for s in p if s.module_id == m] for p in parts.values())
        if max(b) > min(v) or max(v) > min(f):
            raise AssertionError(f"module {m}: splits are not in chronological order")


# --------------------------------------------------------------------------
# Cross-file validation
# --------------------------------------------------------------------------


def validate_data(sessions_yaml: Path, roster_yaml: Path) -> None:
    """Check that sessions.yaml and roster.yaml agree; raise ValueError if not.

    Verifies that every module with sessions has a roster entry, that every
    split contains every module, and that no session is in two splits.
    Cross-file problems are reported together, not one per run.
    """
    sessions = load_sessions_index(sessions_yaml)
    roster = load_roster(roster_yaml, sessions_yaml)

    problems = [
        f"module {m} has sessions but no roster entry"
        for m in sorted({s.module_id for s in sessions} - set(roster.modules))
    ]
    try:
        make_splits(sessions)  # runs check_splits on the result
    except (ValueError, AssertionError) as exc:
        problems.append(f"splits: {exc}")

    if problems:
        raise ValueError("data validation failed:\n  - " + "\n  - ".join(problems))
