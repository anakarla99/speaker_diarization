"""Verification tests: synthetic audio, a fake encoder, nothing played aloud."""

from __future__ import annotations

import csv
import datetime as dt
import io
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml
from typer.testing import CliRunner

from voicereg import encoders, verify
from voicereg.cli import app
from voicereg.extract import SessionEmbeddings, WindowParams, extract_sessions
from voicereg.ingest import SessionMeta, load_audio
from voicereg.session import Centroid
from voicereg.verify import (
    AmbiguousLink,
    SessionVoices,
    answered_pairs,
    auto_label,
    clip_span,
    find_references,
    label_voice,
    prioritise,
    read_queue,
    reference_vectors,
    verify_pairs,
    wav_bytes,
    write_auto_labels,
    write_queue,
)

SR = 16_000


class PitchEncoder:
    """Embeds a window as its energy near 200, 400, 800 Hz: a stand-in for a voice."""

    name, embedding_dim = "fake", 3

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, windows: np.ndarray) -> np.ndarray:
        self.calls += 1
        power = np.abs(np.fft.rfft(windows, axis=1))
        hz = np.fft.rfftfreq(windows.shape[1], 1 / SR)
        bands = [power[:, np.abs(hz - f) < 20].sum(axis=1) for f in (200, 400, 800)]
        return np.stack(bands, axis=1) + 1e-3


# --------------------------------------------------------------------------
# References
# --------------------------------------------------------------------------


def test_find_references_partial_or_absent(tmp_path, write_sine):
    root = tmp_path / "references"
    assert find_references(root) == {}
    root.mkdir()
    assert find_references(root) == {}
    write_sine(root / "S007" / "clip1.wav")
    write_sine(root / "S007" / "clip2.wav")
    (root / "S001").mkdir()  # folder made, nothing tagged yet
    found = find_references(root)
    assert list(found) == ["S007"] and len(found["S007"]) == 2


def test_folder_named_after_a_person_is_rejected_without_echo(tmp_path, write_sine):
    write_sine(tmp_path / "jane_doe" / "clip1.wav")
    with pytest.raises(ValueError) as exc:
        find_references(tmp_path)
    assert "jane" not in str(exc.value)


def test_reference_vectors_short_clips_and_cache(tmp_path, write_sine, caplog):
    root, cache, enc = tmp_path / "refs", tmp_path / "cache", PitchEncoder()
    write_sine(root / "S001/jane.wav", freq=400, seconds=7)
    write_sine(root / "S001/b.wav", freq=400, seconds=1.5)  # under one window: still used
    write_sine(root / "S007/c.wav", freq=800, seconds=0.4)  # too short to use

    vectors = reference_vectors(find_references(root), "fake", lambda: enc, WindowParams(), cache)
    assert list(vectors) == ["S001"] and vectors["S001"].shape == (2, 3)
    np.testing.assert_allclose(np.linalg.norm(vectors["S001"], axis=1), 1, rtol=1e-5)
    assert "S007" in caplog.text
    cached = [p.name for p in cache.rglob("*.npz")]
    assert len(cached) == 2 and not any("jane" in name for name in cached)

    def must_not_load():
        raise AssertionError("encoder loaded despite a full cache")

    (root / "S007/c.wav").unlink()
    again = reference_vectors(find_references(root), "fake", must_not_load, WindowParams(), cache)
    np.testing.assert_array_equal(again["S001"], vectors["S001"])

    write_sine(root / "S001/jane.wav", freq=800, seconds=7)  # edited clip is not stale
    calls = enc.calls
    reference_vectors(find_references(root), "fake", lambda: enc, WindowParams(), cache)
    assert enc.calls == calls + 1


REFS = {"S001": np.array([[1.0, 0, 0]]), "S007": np.array([[0, 1.0, 0], [0, 0.6, 0.8]])}


@pytest.mark.parametrize("vector, expected", [
    ([0.9, 0.1, 0.1], "S001"),
    ([0, 0.6, 0.8], "S007"),     # the nearest of several clips counts
    ([0.70, 0.71, 0.0], ""),     # S001 and S007 too close to call
    ([0.45, -0.89, 0.0], ""),    # clear leader, but too dissimilar: no reference for them
])
def test_label_voice(vector, expected):
    assert label_voice(np.array(vector), REFS, min_similarity=0.5, margin=0.1)[0] == expected


def test_label_voice_with_one_or_no_referenced_person():
    only = {"S001": REFS["S001"]}
    assert label_voice(np.array([0.9, 0, 0.43]), only, 0.5, 0.1)[0] == "S001"
    assert label_voice(np.array([0.3, 0, 0.95]), only, 0.5, 0.1)[0] == ""
    assert label_voice(np.array([1.0, 0, 0]), {}, 0.5, 0.1) == ("", [])


def test_write_auto_labels_replaces_only_its_own_encoder(tmp_path):
    centroid = Centroid(np.array([1.0, 0, 0]), 1, 1.0, "B1")
    path = tmp_path / "auto_labels.csv"
    for name in ("x", "y", "x"):
        write_auto_labels(path, name, auto_label(name, [centroid], REFS, 0.5, 0.1))
    rows = read_rows(path)
    assert sorted(r["encoder"] for r in rows) == ["x", "y"]
    assert {r["label"] for r in rows} == {"S001"}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------------------------
# Choosing pairs
# --------------------------------------------------------------------------


def link(i: int, reason: str, severity: float = 1.0) -> AmbiguousLink:
    return AmbiguousLink("fake", "B1", 0, "B2", i, reason, severity)


def test_prioritise_takes_turns_and_sorts_by_severity():
    links = [link(i, "no_roster_match", i) for i in range(5)]
    links += [link(10, "possible_collision"), link(11, "near_threshold")]
    assert [k.voice_b for k in prioritise(links, set(), 5)] == [4, 10, 11, 3, 2]


def test_prioritise_skips_answered_and_duplicates():
    a = link(1, "no_roster_match")
    flipped = AmbiguousLink("fake", "B2", 1, "B1", 0, "near_threshold", 9)
    assert prioritise([a, flipped], set(), 10) == [a]
    assert prioritise([a], {flipped.key}, 10) == []


def test_queue_round_trip_and_validation(tmp_path):
    links = [link(1, "near_threshold", 0.25)]
    write_queue(tmp_path / "q.csv", links)
    assert read_queue(tmp_path / "q.csv") == links
    with pytest.raises(ValueError):
        link(1, "bored")
    with pytest.raises(ValueError):
        AmbiguousLink("fake", "B1", 0, "B1", 0, "near_threshold", 1)


def session_voices(labels: list[int], session_id: str = "B1") -> SessionVoices:
    starts = np.arange(len(labels)) * 1.5
    session = SessionEmbeddings(session_id, np.ones((len(labels), 2)), starts, starts + 3,
                                0.0, "cpu", True)
    return SessionVoices(session, np.array(labels), [])


def test_clip_comes_from_the_middle_of_the_longest_run():
    v = session_voices([1, 0, 1, 1, 1, 1, 1, 0])  # voice 1's longest run: 3 s to 12 s
    assert clip_span(v, 1) == (5.0, 5.0)
    assert clip_span(v, 0) == (1.5, 3.0)          # a single window gives a shorter clip
    with pytest.raises(ValueError, match="out of date"):
        clip_span(v, 7)


# --------------------------------------------------------------------------
# Listening
# --------------------------------------------------------------------------


@pytest.fixture
def listen(tmp_path, write_sine):
    """Run verify_pairs over two synthetic sessions with scripted key presses."""
    metas = {s: SessionMeta(s, "B", dt.date(2026, 9, 1), write_sine(tmp_path / f"{s}.wav", f, 12))
             for s, f in (("B1", 200), ("B2", 400))}

    def run(links, keys):
        played, said, presses = [], [], iter(keys)
        n = verify_pairs(links, metas, lambda e, s: session_voices([0, 0, 0, 1, 1, 2, 3], s),
                         run.out, played.append, lambda question: next(presses), said.append)
        return n, played, said

    run.out = tmp_path / "verified_pairs.csv"
    return run


def test_answers_are_saved_and_resumable(listen):
    links = [link(i, "near_threshold", -i) for i in (1, 2, 3)]
    n, played, _ = listen(links, ["s", "q"])
    assert n == 1 and len(played) == 4  # the second pair was heard, then the listener quit

    todo = prioritise(links, answered_pairs(listen.out), 10)
    assert [k.voice_b for k in todo] == [2, 3]
    assert listen(todo, ["D", "unsure"])[0] == 2
    assert prioritise(links, answered_pairs(listen.out), 10) == []
    assert [r["answer"] for r in read_rows(listen.out)] == ["same", "different", "unsure"]


def test_replay_and_invalid_keys(listen):
    n, played, _ = listen([link(1, "near_threshold")], ["", "x", "r", "s"])
    assert n == 1 and len(played) == 4  # played once, replayed once


def test_listener_is_blind_to_similarity_and_reason(listen):
    _, played, said = listen([link(1, "possible_collision", 0.4321)], ["d"])
    assert "collision" not in " ".join(said) and "0.43" not in " ".join(said)
    assert played[0].size == 5 * SR


# --------------------------------------------------------------------------
# Parts of audio files
# --------------------------------------------------------------------------


def test_load_part_of_wav(tmp_path):
    ramp = np.linspace(-0.9, 0.9, 10 * SR, dtype=np.float32)
    sf.write(tmp_path / "r.wav", ramp, SR, subtype="FLOAT")
    part = load_audio(tmp_path / "r.wav", start_s=2.0, duration_s=5.0)
    np.testing.assert_allclose(part, ramp[2 * SR:7 * SR], atol=1e-6)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_load_part_of_video(tmp_path):
    t = np.arange(4 * SR) / SR
    wave = np.concatenate([np.sin(2 * np.pi * 300 * t), np.sin(2 * np.pi * 900 * t)]) * 0.5
    sf.write(tmp_path / "s.wav", wave, SR)
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=s=64x64:d=8", "-i", str(tmp_path / "s.wav"),
                    "-c:v", "mpeg4", "-c:a", "aac", str(tmp_path / "v.mp4")], check=True)
    part = load_audio(tmp_path / "v.mp4", start_s=5.0, duration_s=2.0)
    assert abs(part.size - 2 * SR) < 0.1 * SR
    peak = np.fft.rfftfreq(part.size, 1 / SR)[np.abs(np.fft.rfft(part)).argmax()]
    assert peak == pytest.approx(900, abs=3)


def test_wav_bytes_levels_volume():
    audio, sr = sf.read(io.BytesIO(wav_bytes(np.array([0.01, -0.02] * 100))))
    assert sr == SR and np.abs(audio).max() == pytest.approx(0.9, abs=1e-3)
    wav_bytes(np.zeros(100))  # silence does not divide by zero


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


@pytest.fixture
def project(tmp_path, monkeypatch):
    """One session: one voice at 200 Hz for 15 s, then another at 400 Hz."""
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    t = np.arange(15 * SR) / SR
    wave = np.concatenate([0.5 * np.sin(2 * np.pi * f * t) for f in (200, 400)])
    sf.write(audio_dir / "a.wav", wave, SR)
    (audio_dir / "sessions.yaml").write_text(yaml.safe_dump({"sessions": [{
        "session_id": "B1", "module_id": "B", "date": "2026-09-01", "audio_file": "a.wav"}]}))
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "audio": {"sessions_dir": str(audio_dir)},
        "window": {"length_s": 3.0, "hop_s": 1.5},
        "models_dir": str(tmp_path / "models"),
        "cache_dir": str(tmp_path / "cache"),
        "results_dir": str(tmp_path / "results"),
        "references_dir": str(tmp_path / "references"),
    }))
    encoder = PitchEncoder()
    monkeypatch.setattr(encoders, "load_encoder", lambda *a, **k: encoder)

    def cli(*args, **kwargs):
        return CliRunner().invoke(app, ["verify", *args, "--config", str(config)], **kwargs)

    cli.root = tmp_path
    cli.extract = lambda: extract_sessions(
        [SessionMeta("B1", "B", dt.date(2026, 9, 1), audio_dir / "a.wav")],
        "campplus", lambda: encoder, cache_dir=tmp_path / "cache")
    return cli


def test_cli_auto(project, write_sine):
    out = project("auto", "--device", "cpu")
    assert out.exit_code == 1 and "voicereg extract" in out.output
    project.extract()
    csv_path = project.root / "results" / "auto_labels.csv"

    out = project("auto", "--device", "cpu")  # no references folder at all
    assert out.exit_code == 0 and "No usable references" in out.output
    assert {r["label"] for r in read_rows(csv_path)} == {""}

    write_sine(project.root / "references/S001/c.wav", freq=400, seconds=4)  # nobody else
    out = project("auto", "--device", "cpu")
    assert out.exit_code == 0, out.output
    labels = [r["label"] for r in read_rows(csv_path)]
    assert labels[0] == "" and "S001" in labels


def test_cli_pairs(project, monkeypatch):
    out = project("pairs")
    assert out.exit_code == 1 and "evaluate" in out.output
    project.extract()
    write_queue(project.root / "results" / "ambiguous_links.csv",
                [AmbiguousLink("campplus", "B1", 0, "B1", 1, "near_threshold", 1)])
    played = []
    monkeypatch.setattr(verify, "play_audio", played.append)
    out = project("pairs", "--n", "5", input="d\n")
    assert out.exit_code == 0 and "1 answered, 0 left" in out.output, out.output
    assert len(played) == 2
    assert "Nothing left" in project("pairs").output
