from __future__ import annotations

import datetime as dt
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from voicereg import ingest
from voicereg.ingest import (
    ModuleRoster,
    Roster,
    SessionMeta,
    Splits,
    check_splits,
    load_audio,
    load_enrolment_clips,
    load_roster,
    load_session,
    load_sessions_index,
    load_voxceleb_subset,
    make_splits,
    split_sizes,
    validate_data,
)

SR = 16_000
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def dominant_freq(audio: np.ndarray, sr: int = SR) -> float:
    spectrum = np.abs(np.fft.rfft(audio))
    return float(np.fft.rfftfreq(audio.size, 1 / sr)[spectrum.argmax()])


def write_yaml(path: Path, entries: list[dict]) -> Path:
    path.write_text(yaml.safe_dump({"sessions": entries}), encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# Audio
# --------------------------------------------------------------------------


def test_wav_is_downmixed_and_resampled(tmp_path, write_sine):
    p = write_sine(tmp_path / "a.wav", freq=440, seconds=2.0, sr=44_100, channels=2)
    audio = load_audio(p)
    assert audio.dtype == np.float32
    assert audio.ndim == 1
    assert audio.size == pytest.approx(2.0 * SR, abs=2)
    assert dominant_freq(audio) == pytest.approx(440, abs=1)


def test_unsupported_extension(tmp_path):
    p = tmp_path / "a.ogg"
    p.write_bytes(b"")
    with pytest.raises(ValueError, match="unsupported"):
        load_audio(p)


def test_ffmpeg_command_requests_16k_mono():
    cmd = ingest.ffmpeg_command(Path("x.mp4"))
    assert cmd[cmd.index("-ac") + 1] == "1"
    assert cmd[cmd.index("-ar") + 1] == "16000"
    assert "-vn" in cmd


@needs_ffmpeg
def test_video_audio_is_extracted(tmp_path, write_sine):
    wav = write_sine(tmp_path / "src.wav", freq=440, seconds=2.0, sr=48_000, channels=2)
    mp4 = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error",
         "-f", "lavfi", "-i", "color=c=black:s=64x64:d=2",
         "-i", str(wav), "-shortest", "-c:v", "mpeg4", "-c:a", "aac", str(mp4)],
        check=True,
    )
    audio = load_audio(mp4)
    assert audio.ndim == 1
    assert audio.size == pytest.approx(2.0 * SR, rel=0.05)
    assert dominant_freq(audio) == pytest.approx(440, abs=2)


# --------------------------------------------------------------------------
# Sessions
# --------------------------------------------------------------------------


def session_entry(sid: str, module: str, date: str, audio: str) -> dict:
    return {"session_id": sid, "module_id": module, "date": date, "audio_file": audio}


def test_load_session_returns_audio_and_metadata(tmp_path, write_sine):
    write_sine(tmp_path / "m1_01.wav", seconds=1.0)
    write_yaml(tmp_path / "sessions.yaml", [session_entry("M1-01", "M1", "2026-09-01", "m1_01.wav")])
    s = load_session(tmp_path / "m1_01.wav")
    assert s.meta.session_id == "M1-01"
    assert s.meta.module_id == "M1"
    assert s.meta.date == dt.date(2026, 9, 1)
    assert s.sample_rate == SR
    assert s.audio.size == SR


def test_load_session_not_listed(tmp_path, write_sine):
    write_sine(tmp_path / "other.wav")
    write_yaml(tmp_path / "sessions.yaml", [session_entry("M1-01", "M1", "2026-09-01", "m1_01.wav")])
    with pytest.raises(KeyError):
        load_session(tmp_path / "other.wav")


def test_sessions_yaml_rejects_extra_fields(tmp_path):
    entry = session_entry("M1-01", "M1", "2026-09-01", "a.wav") | {"lecturer": "someone"}
    write_yaml(tmp_path / "sessions.yaml", [entry])
    with pytest.raises(ValueError, match="unexpected"):
        load_sessions_index(tmp_path / "sessions.yaml")


def test_sessions_yaml_rejects_duplicate_ids(tmp_path):
    e = session_entry("M1-01", "M1", "2026-09-01", "a.wav")
    write_yaml(tmp_path / "sessions.yaml", [e, e])
    with pytest.raises(ValueError, match="duplicate"):
        load_sessions_index(tmp_path / "sessions.yaml")


# --------------------------------------------------------------------------
# Enrolment
# --------------------------------------------------------------------------


def test_enrolment_clips_keyed_by_code(tmp_path, write_sine):
    write_sine(tmp_path / "P001.wav", freq=200, seconds=30.0)
    write_sine(tmp_path / "S014.wav", freq=300, seconds=45.0, sr=22_050)
    clips = load_enrolment_clips(tmp_path)
    assert set(clips) == {"P001", "S014"}
    assert clips["S014"].size == pytest.approx(45.0 * SR, abs=2)
    assert dominant_freq(clips["P001"]) == pytest.approx(200, abs=1)


def test_enrolment_rejects_non_code_filenames(tmp_path, write_sine):
    write_sine(tmp_path / "P001.wav", seconds=30.0)
    write_sine(tmp_path / "jane_doe.wav", seconds=30.0)
    with pytest.raises(ValueError) as exc:
        load_enrolment_clips(tmp_path)
    assert "jane_doe" not in str(exc.value)  # never echo a possible name


def test_enrolment_warns_on_odd_duration(tmp_path, write_sine):
    write_sine(tmp_path / "S002.wav", seconds=5.0)
    with pytest.warns(UserWarning, match="S002"):
        load_enrolment_clips(tmp_path)


# --------------------------------------------------------------------------
# VoxCeleb
# --------------------------------------------------------------------------


@pytest.fixture
def voxceleb_tree(tmp_path, write_sine):
    # id00001: 3 sessions, id00002: 1 session, id00003: 2 sessions
    layout = {"id00001": ["vA", "vB", "vC"], "id00002": ["vD"], "id00003": ["vE", "vF"]}
    for spk, sessions in layout.items():
        for sess in sessions:
            for utt in ("00001", "00002"):
                write_sine(tmp_path / spk / sess / f"{utt}.wav", seconds=0.5)
    return tmp_path


def test_voxceleb_subset_skips_speakers_with_too_few_sessions(voxceleb_tree):
    out = load_voxceleb_subset(voxceleb_tree, n_speakers=2, n_sessions_each=2)
    assert [(s, v) for s, v, _ in out] == [
        ("id00001", "vA"), ("id00001", "vB"), ("id00003", "vE"), ("id00003", "vF"),
    ]
    assert all(a.size == SR for _, _, a in out)  # two 0.5s utterances concatenated


def test_voxceleb_subset_not_enough_speakers(voxceleb_tree):
    with pytest.raises(ValueError, match="only 1 speaker"):
        load_voxceleb_subset(voxceleb_tree, n_speakers=2, n_sessions_each=3)


# --------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------


def meta(sid: str, module: str, day: int) -> SessionMeta:
    return SessionMeta(sid, module, dt.date(2026, 9, 1) + dt.timedelta(days=day), Path(f"{sid}.wav"))


@pytest.mark.parametrize("n, expected", [(3, (1, 1, 1)), (4, (2, 1, 1)), (5, (3, 1, 1)), (10, (6, 2, 2))])
def test_split_sizes(n, expected):
    assert split_sizes(n) == expected


def test_split_sizes_too_few():
    with pytest.raises(ValueError):
        split_sizes(2)


def test_make_splits_is_chronological_within_each_module():
    # Input deliberately shuffled; M1 has 10 sessions, M2 has 5.
    m1 = [meta(f"M1-{d:02d}", "M1", d) for d in (7, 2, 9, 0, 5, 1, 8, 3, 6, 4)]
    m2 = [meta(f"M2-{d:02d}", "M2", d * 2) for d in (4, 0, 3, 1, 2)]
    splits = make_splits(m1 + m2)

    def ids(part, module):
        return [s.session_id for s in part if s.module_id == module]

    assert ids(splits.bootstrap, "M1") == [f"M1-{d:02d}" for d in range(6)]
    assert ids(splits.validation, "M1") == ["M1-06", "M1-07"]
    assert ids(splits.final, "M1") == ["M1-08", "M1-09"]
    assert ids(splits.bootstrap, "M2") == ["M2-00", "M2-01", "M2-02"]
    assert ids(splits.validation, "M2") == ["M2-03"]
    assert ids(splits.final, "M2") == ["M2-04"]


def test_make_splits_ignores_input_order():
    sessions = [meta(f"M1-{d}", "M1", d) for d in range(5)]
    assert make_splits(sessions) == make_splits(list(reversed(sessions)))


def test_make_splits_rejects_module_too_small():
    sessions = [meta(f"M1-{d}", "M1", d) for d in range(5)] + [meta("M2-0", "M2", 0), meta("M2-1", "M2", 1)]
    with pytest.raises(ValueError, match=">= 3 sessions"):
        make_splits(sessions)


def test_check_splits_catches_absent_module():
    a, b, c = meta("M1-0", "M1", 0), meta("M1-1", "M1", 1), meta("M2-0", "M2", 0)
    with pytest.raises(AssertionError, match="absent"):
        check_splits(Splits([a, c], [b], [c]), [a, b, c])


def test_check_splits_catches_session_in_two_splits():
    a, b, c = meta("M1-0", "M1", 0), meta("M1-1", "M1", 1), meta("M1-2", "M1", 2)
    with pytest.raises(AssertionError, match="both"):
        check_splits(Splits([a, b], [b], [c]), [a, b, c])


def test_check_splits_catches_future_in_bootstrap():
    a, b, c = meta("M1-0", "M1", 0), meta("M1-1", "M1", 1), meta("M1-2", "M1", 2)
    with pytest.raises(AssertionError, match="chronological"):
        check_splits(Splits([c], [b], [a]), [a, b, c])


def test_make_splits_names_the_module_that_is_too_small():
    with pytest.raises(ValueError, match="module M2"):
        make_splits([meta(f"M1-{d}", "M1", d) for d in range(3)] + [meta("M2-0", "M2", 0)])


# --------------------------------------------------------------------------
# Roster
# --------------------------------------------------------------------------

ROSTER = {
    "MOD_B": {"professors": ["P002"], "students": ["S001", "S004", "S007", "S011"]},
    "MOD_D": {"professors": ["P005"], "students": ["S004", "S007", "S019"]},
}


def write_data(folder: Path, modules: dict = ROSTER, sessions: dict | None = None) -> Path:
    """Write sessions.yaml + roster.yaml; `sessions` maps module -> count."""
    sessions = sessions or {"MOD_B": 5, "MOD_D": 3}
    write_yaml(folder / "sessions.yaml", [
        session_entry(f"{m}-{i}", m, f"2026-09-{i + 1:02d}", f"{m}_{i}.wav")
        for m, n in sessions.items() for i in range(n)
    ])
    path = folder / "roster.yaml"
    path.write_text(yaml.safe_dump({"modules": modules}), encoding="utf-8")
    return path


def test_roster_module_queries(tmp_path):
    r = load_roster(write_data(tmp_path))
    assert r.people_in("MOD_D") == {"P005", "S004", "S007", "S019"}
    assert r.professors_of("MOD_B") == ["P002"]
    assert r.modules_of("S004") == {"MOD_B", "MOD_D"}
    assert r.modules_of("S001") == {"MOD_B"}
    assert r.modules_of("P005") == {"MOD_D"}


def test_a_module_may_have_several_professors(tmp_path):
    shared = {**ROSTER, "MOD_B": {"professors": ["P003", "P002"], "students": ["S001", "S004"]}}
    r = load_roster(write_data(tmp_path, shared))
    assert r.professors_of("MOD_B") == ["P003", "P002"]
    assert r.people_in("MOD_B") == {"P002", "P003", "S001", "S004"}
    assert r.module_of("P002") == r.module_of("P003") == "MOD_B"
    assert r.professor_counts() == {"MOD_B": 2, "MOD_D": 1}
    assert r.expected_headcount("MOD_B-0") == 3  # they take turns: one per session
    with pytest.raises(KeyError):
        r.module_of("S001")


def test_a_professor_may_teach_several_modules(tmp_path):
    twice = {**ROSTER, "MOD_D": {"professors": ["P005", "P002"], "students": ["S004"]}}
    r = load_roster(write_data(tmp_path, twice))
    assert r.modules_of("P002") == {"MOD_B", "MOD_D"}
    with pytest.raises(AssertionError, match="P002 is a professor of several modules"):
        r.module_of("P002")
    r = Roster({m: ModuleRoster(("P002",), frozenset({"S001"})) for m in "AB"}, {})
    with pytest.raises(AssertionError, match="P002"):
        r.module_of("P002")


def test_roster_session_queries(tmp_path):
    r = load_roster(write_data(tmp_path))
    ids = ["MOD_B-0", "MOD_B-1", "MOD_D-0"]
    assert r.attendance_vector("S004", ids) == set(ids)
    assert r.attendance_vector("S019", ids) == {"MOD_D-0"}
    assert r.attendance_vector("P002", ids) == {"MOD_B-0", "MOD_B-1"}
    assert r.expected_headcount("MOD_B-0") == 5  # 4 students + professor
    assert r.expected_headcount("MOD_D-0") == 4


def test_roster_unknown_lookups_raise(tmp_path):
    r = load_roster(write_data(tmp_path))
    for call in (
        lambda: r.people_in("MOD_X"),
        lambda: r.professors_of("MOD_X"),
        lambda: r.modules_of("S999"),
        lambda: r.attendance_vector("S001", ["nope"]),
        lambda: r.expected_headcount("nope"),
    ):
        with pytest.raises(KeyError):
            call()


@pytest.mark.parametrize("entry", [
    {"professors": ["Jane Doe"], "students": ["S001"]},
    {"professors": ["P002"], "students": ["S001", "Jane Doe"]},
    {"professors": ["P002"], "students": ["S001"], "Jane Doe": "S001"},
    {"professors": ["S001"], "students": ["S002"]},
    {"professors": ["P002"], "students": ["S001", "S001"]},
    {"professors": ["P002"], "students": []},
    {"professors": ["P002"]},
    {"professors": [], "students": ["S001"]},
    {"professors": ["P002", "P002"], "students": ["S001"]},
    {"professors": "P002", "students": ["S001"]},
    {"professor": "P002", "students": ["S001"]},  # the old schema
])
def test_roster_rejects_bad_entries_without_echoing_names(tmp_path, entry):
    with pytest.raises(ValueError, match="MOD_B") as exc:
        load_roster(write_data(tmp_path, {"MOD_B": entry}))
    assert "Jane" not in str(exc.value)


def test_cover_test_exclude_is_explicit_and_validated(tmp_path):
    path = write_data(tmp_path)
    assert load_roster(path).cover_test_exclude == frozenset()
    plain = path.read_text(encoding="utf-8")
    path.write_text(plain + "\ncover_test_exclude: [S001]\n", encoding="utf-8")
    r = load_roster(path)
    assert r.cover_test_exclude == {"S001"}
    assert r.modules_of("S001")  # still a member everywhere else
    for bad, message in (("[Jane Doe]", "list of codes"), ("S001", "list of codes"),
                         ("", "list of codes"), ("[S999]", "not in any module")):
        path.write_text(plain + f"\ncover_test_exclude: {bad}\n", encoding="utf-8")
        with pytest.raises(ValueError, match=message) as exc:
            load_roster(path)
        assert "Jane" not in str(exc.value)


def test_roster_rejects_module_listed_twice(tmp_path):
    path = write_data(tmp_path)
    block = "  MOD_B:\n    professors: [P002]\n    students: [S001]\n"
    path.write_text("modules:\n" + block + block, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate key"):
        load_roster(path)


# --------------------------------------------------------------------------
# validate_data
# --------------------------------------------------------------------------


def test_validate_data_accepts_consistent_files(tmp_path):
    roster = write_data(tmp_path)
    validate_data(tmp_path / "sessions.yaml", roster)


def test_validate_data_reports_all_problems_together(tmp_path):
    # MOD_X has no roster entry; MOD_D has too few sessions to reach every split.
    roster = write_data(tmp_path, sessions={"MOD_B": 5, "MOD_D": 2, "MOD_X": 3})
    with pytest.raises(ValueError) as exc:
        validate_data(tmp_path / "sessions.yaml", roster)
    assert "MOD_X has sessions but no roster entry" in str(exc.value)
    assert "module MOD_D" in str(exc.value)


def test_validate_data_surfaces_split_violations(tmp_path, monkeypatch):
    roster = write_data(tmp_path)

    def broken(sessions):
        s = list(sessions)
        splits = Splits(s, s, s)
        check_splits(splits, s)
        return splits

    monkeypatch.setattr(ingest, "make_splits", broken)
    with pytest.raises(ValueError, match="in both bootstrap and validation"):
        validate_data(tmp_path / "sessions.yaml", roster)
