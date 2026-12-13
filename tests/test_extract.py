"""Extraction tests: synthetic audio and a fake encoder, no downloads."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from voicereg import encoders
from voicereg.cli import app
from voicereg.encoders import resolve_name
from voicereg.extract import (
    WindowParams,
    cache_path,
    extract_sessions,
    l2_normalise,
    select_sessions,
    split_windows,
)
from voicereg.ingest import SessionMeta

SR = 16_000


class FakeEncoder:
    name = "fake"
    embedding_dim = 4

    def __init__(self) -> None:
        self.n_windows = 0

    def embed(self, windows: np.ndarray) -> np.ndarray:
        self.n_windows += len(windows)
        return np.stack([windows.mean(1) + 3, windows.std(1), windows.max(1), windows.min(1)], 1)


class Loader:
    """Counts how often the encoder is loaded."""

    def __init__(self) -> None:
        self.calls = 0
        self.encoder = FakeEncoder()

    def __call__(self, *_, **__) -> FakeEncoder:
        self.calls += 1
        return self.encoder


@pytest.fixture
def session(tmp_path, write_sine) -> SessionMeta:
    path = write_sine(tmp_path / "audio" / "a.wav", seconds=9.0)
    return SessionMeta("M1-01", "M1", dt.date(2026, 9, 1), path)


def test_windows_are_3s_with_hop_and_drop_the_tail():
    audio = np.arange(int(7.0 * SR), dtype=np.float32)
    w, starts, ends = split_windows(audio)
    assert w.shape == (3, 3 * SR)
    np.testing.assert_allclose(starts, [0, 1.5, 3.0])
    np.testing.assert_allclose(ends, [3.0, 4.5, 6.0])
    assert w[1, 0] == 1.5 * SR


@pytest.mark.parametrize("seconds, n", [(2.9, 0), (3.0, 1), (4.4, 1), (4.5, 2)])
def test_window_count_at_boundaries(seconds, n):
    w, starts, ends = split_windows(np.zeros(round(seconds * SR), np.float32))
    assert len(w) == len(starts) == len(ends) == n


def test_l2_normalise():
    x = np.array([[3.0, 4.0], [0.3, 0.4]])
    np.testing.assert_allclose(l2_normalise(x), [[0.6, 0.8], [0.6, 0.8]], rtol=1e-6)
    for bad in (0.0, np.nan):
        with pytest.raises(ValueError):
            l2_normalise(np.full((1, 2), bad))


def test_extract_writes_unit_norm_embeddings_and_times(tmp_path, session):
    run = extract_sessions([session], "fake", Loader(), cache_dir=tmp_path / "c")
    s = run.sessions[0]
    assert s.embeddings.shape == (5, 4) and s.embeddings.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(s.embeddings, axis=1), 1, rtol=1e-6)
    with np.load(tmp_path / "c" / "fake" / "M1-01.npz") as z:
        np.testing.assert_array_equal(z["embeddings"], s.embeddings)
        np.testing.assert_allclose(z["ends"] - z["starts"], 3.0)
    assert not list(tmp_path.rglob("*.partial"))


def test_cache_hit_skips_encoder_and_audio(tmp_path, session):
    first = extract_sessions([session], "fake", Loader(), cache_dir=tmp_path / "c")
    session.audio_path.unlink()
    loader = Loader()
    again = extract_sessions([session], "fake", loader, cache_dir=tmp_path / "c")
    assert loader.calls == 0 and again.n_cached == 1 and again.encoder_load_s == 0
    np.testing.assert_array_equal(again.sessions[0].embeddings, first.sessions[0].embeddings)
    assert again.sessions[0].extract_s == first.sessions[0].extract_s  # original timing kept


@pytest.mark.parametrize("name, params", [
    ("fake", WindowParams(2.0, 1.5)),
    ("fake", WindowParams(3.0, 1.0)),
    ("other", WindowParams()),
])
def test_changed_encoder_or_window_invalidates(tmp_path, session, name, params):
    extract_sessions([session], "fake", Loader(), cache_dir=tmp_path / "c")
    loader = Loader()
    run = extract_sessions([session], name, loader, params, tmp_path / "c")
    assert loader.calls == 1 and run.n_cached == 0


def test_renamed_cache_file_from_another_encoder_is_rejected(tmp_path, session):
    extract_sessions([session], "fake", Loader(), cache_dir=tmp_path / "c")
    (tmp_path / "c" / "fake").rename(tmp_path / "c" / "other")
    assert extract_sessions([session], "other", Loader(), cache_dir=tmp_path / "c").n_cached == 0


@pytest.mark.parametrize("junk", [b"", b"not a zip", b"PK\x03\x04truncated"])
def test_corrupt_cache_is_re_extracted(tmp_path, session, junk):
    path = cache_path(tmp_path / "c", "fake", "M1-01")
    path.parent.mkdir(parents=True)
    path.write_bytes(junk)
    assert extract_sessions([session], "fake", Loader(), cache_dir=tmp_path / "c").n_cached == 0


def test_encoder_loaded_once_for_many_sessions(tmp_path, session):
    other = SessionMeta("M1-02", "M1", session.date, session.audio_path)
    loader = Loader()
    extract_sessions([session, other], "fake", loader, cache_dir=tmp_path / "c")
    assert loader.calls == 1 and loader.encoder.n_windows == 10


def test_unsafe_session_id_rejected(tmp_path):
    with pytest.raises(ValueError):
        cache_path(tmp_path, "fake", "../escape")


def test_select_sessions(session):
    assert select_sessions([session], "all") == [session]
    assert select_sessions([session], "M1-01, M1-01") == [session]
    with pytest.raises(ValueError, match="nope"):
        select_sessions([session], "nope")


def test_resolve_name():
    assert resolve_name("CAM++") == resolve_name("campplus") == "campplus"
    assert resolve_name("resnet34") == "resnet34"
    with pytest.raises(ValueError, match="known"):
        resolve_name("gpt")


def test_cli_extract_then_cached(tmp_path, session, monkeypatch):
    (session.audio_path.parent / "sessions.yaml").write_text(yaml.safe_dump({"sessions": [{
        "session_id": "M1-01", "module_id": "M1", "date": "2026-09-01", "audio_file": "a.wav"}]}))
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "audio": {"sessions_dir": str(session.audio_path.parent)},
        "window": {"length_s": 3.0, "hop_s": 1.5},
        "models_dir": str(tmp_path / "models"),
        "cache_dir": str(tmp_path / "cache"),
    }))
    loader = Loader()
    monkeypatch.setattr(encoders, "load_encoder", loader)
    args = ["extract", "--encoder", "cam++", "--sessions", "all", "--device", "cpu",
            "--config", str(config)]
    first = CliRunner().invoke(app, args)
    assert first.exit_code == 0, first.output
    assert "Total wall-clock extraction time" in first.output and "1 extracted" in first.output
    assert (tmp_path / "cache" / "campplus" / "M1-01.npz").exists()
    second = CliRunner().invoke(app, args)
    assert "1 from cache" in second.output and "as first measured" in second.output
    assert loader.calls == 1
    assert CliRunner().invoke(app, [*args[:2], "nope"]).exit_code == 1
