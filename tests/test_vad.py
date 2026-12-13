"""Speech detection: silence never reaches the encoder. Synthetic audio."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest
import soundfile as sf
import yaml
from scipy.signal import lfilter
from typer.testing import CliRunner

from voicereg import vad
from voicereg.cli import app
from voicereg.experiment import encode_sessions
from voicereg.extract import (
    WindowParams,
    cache_key,
    cache_path,
    extract_sessions,
    kept_windows,
    load_cached,
    retained_fractions,
)
from voicereg.ingest import SessionMeta, load_sessions_index
from voicereg.session import uninterrupted_runs
from voicereg.vad import SpeechMask, load_mask

SR = 16_000
FORMANTS = ((700, 1220, 2600), (300, 2300, 3000), (500, 1000, 2400), (400, 2000, 2550))


def speech_like_noise(seconds: float, seed: int = 0) -> np.ndarray:
    """A buzz mixed with noise, filtered through vowel formants that change
    with every 0.2 s "syllable". No words, and nobody's voice."""
    rng = np.random.default_rng(seed)
    n, syllable = int(seconds * SR), int(0.2 * SR)
    t = np.arange(n) / SR
    pitch = 120 * (1 + 0.15 * np.sin(2 * np.pi * 0.4 * t))
    pulses = np.diff(np.floor(np.cumsum(pitch) / SR), prepend=0)
    source = 5.6 * pulses + 0.35 * rng.standard_normal(n)
    out = np.zeros(n)
    for i in range(0, n, syllable):
        x = source[i:i + syllable]
        for f, bandwidth in zip(FORMANTS[rng.integers(len(FORMANTS))], (80, 100, 140)):
            r = np.exp(-np.pi * bandwidth / SR)
            x = lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * f / SR), r * r], x)
        out[i:i + syllable] = x / x.std() * np.hanning(len(x))
    return (0.1 * out).astype(np.float32)


class SpyEncoder:
    """Remembers every window it is asked to embed."""

    def __init__(self) -> None:
        self.seen: list[np.ndarray] = []

    def embed(self, windows: np.ndarray) -> np.ndarray:
        self.seen.extend(windows)
        return np.stack([np.ones(len(windows)), windows.std(1)], axis=1)


def write_session(folder, name: str, audio: np.ndarray) -> SessionMeta:
    path = folder / f"{name}.wav"
    sf.write(path, audio, SR, subtype="FLOAT")
    return SessionMeta(name, "M1", dt.date(2026, 9, 1), path)


def no_call():
    raise AssertionError("must not be loaded")


@pytest.fixture
def bracketed() -> np.ndarray:
    silence = np.zeros(6 * SR, np.float32)
    return np.concatenate([silence, speech_like_noise(6), silence])


# --------------------------------------------------------------------------
# With the real Silero VAD
# --------------------------------------------------------------------------


@pytest.mark.real_vad
def test_silent_windows_are_dropped(tmp_path, bracketed):
    session, encoder = write_session(tmp_path, "M1-01", bracketed), SpyEncoder()
    s = extract_sessions([session], "fake", lambda: encoder, cache_dir=tmp_path / "c").sessions[0]
    # Speech is 6-12 s. Windows start every 1.5 s; those at 4.5 and 10.5 s
    # are exactly half speech, so they depend on the detector's last 10 ms.
    assert {6.0, 7.5, 9.0} <= set(s.starts) <= {4.5, 6.0, 7.5, 9.0, 10.5}
    assert s.retained_fraction == len(s.starts) / 11
    # What matters: no silent window got as far as the encoder.
    assert len(encoder.seen) == len(s.embeddings) == len(s.starts)
    assert all(np.mean(w != 0) >= 0.45 for w in encoder.seen)


@pytest.mark.real_vad
def test_room_noise_alone_is_not_speech(tmp_path):
    room = 0.01 * np.random.default_rng(0).standard_normal(12 * SR).astype(np.float32)
    session = write_session(tmp_path, "M1-01", room)
    encoder = SpyEncoder()
    with pytest.raises(ValueError, match="no speech to embed in M1-01"):
        extract_sessions([session], "fake", lambda: encoder, cache_dir=tmp_path / "c")
    assert not encoder.seen


@pytest.mark.real_vad
def test_loading_silero_leaves_torch_threads_alone():
    import sys

    import torch

    before = torch.get_num_threads()
    for module in [m for m in sys.modules if m.startswith("silero_vad")]:
        del sys.modules[module]  # the thread limit is set on import
    try:
        torch.set_num_threads(3)
        vad.load_silero()
        assert torch.get_num_threads() == 3
    finally:
        torch.set_num_threads(before)


# --------------------------------------------------------------------------
# Choosing windows from a mask
# --------------------------------------------------------------------------


def mask(*spans, seconds: float) -> SpeechMask:
    return SpeechMask("M1-01", np.array(spans, dtype=float).reshape(-1, 2), round(seconds * SR),
                      0.0, True)


def test_speech_fraction():
    m = mask((1, 2), (4, 6), seconds=10)
    np.testing.assert_allclose(
        m.speech_fraction([0, 1, 1.5, 4.5, 6, 0], [3, 2, 4.5, 5.5, 9, 10]),
        [1 / 3, 1, 1 / 3, 1, 0, 0.3], atol=1e-12)
    assert not mask(seconds=10).speech_fraction([0.0], [3.0]).any()


@pytest.mark.parametrize("speech_s, min_speech, keeps", [
    (1.5, 0.5, True), (1.49, 0.5, False), (1.49, 0.4, True), (2.9, 1.0, False), (3.0, 1.0, True),
])
def test_minimum_speech_fraction(speech_s, min_speech, keeps):
    params = WindowParams(min_speech=min_speech)
    assert kept_windows(mask((0, speech_s), seconds=3), params).tolist() == [keeps]


@pytest.mark.parametrize("bad", [-0.1, 1.1])
def test_impossible_fraction_rejected(bad):
    with pytest.raises(ValueError, match="between 0 and 1"):
        WindowParams(min_speech=bad)


def test_a_dropped_window_interrupts_a_turn():
    starts = np.array([0, 1.5, 3, 7.5, 9])  # 4.5 and 6 were not speech
    runs = uninterrupted_runs(np.array([0, 1, 2, 3, 4]), starts)
    assert [r.tolist() for r in runs] == [[0, 1, 2], [3, 4]]
    assert [r.tolist() for r in uninterrupted_runs(np.array([0, 2, 3, 4]), starts)] == [[0], [2], [3, 4]]


# --------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------


class CountingVad:
    """Calls everything in 6-12 s speech, and counts its uses."""

    def __init__(self) -> None:
        self.loads = self.runs = 0

    def __call__(self):
        self.loads += 1

        def detect(audio):
            self.runs += 1
            return np.array([[6.0, 12.0]])
        return detect


def test_vad_runs_once_for_all_encoders_and_window_settings(tmp_path, bracketed, monkeypatch):
    sessions = [write_session(tmp_path, f"M1-0{i}", bracketed) for i in (1, 2)]
    counting = CountingVad()
    monkeypatch.setattr(vad, "load_silero", counting)
    for name, params in (("a", WindowParams()), ("b", WindowParams()),
                         ("a", WindowParams(min_speech=0.9))):
        run = extract_sessions(sessions, name, SpyEncoder, params, tmp_path / "c")
        assert run.n_cached == 0
    # The experiment grid also embeds 1 s windows, cached in another folder.
    encode_sessions(sessions, "a", SpyEncoder, WindowParams(), tmp_path / "c", "cpu", caps=(1.0,))
    assert (counting.loads, counting.runs) == (1, 2)
    assert sorted(p.name for p in (tmp_path / "c" / "vad").iterdir()) == ["M1-01.npz", "M1-02.npz"]


def test_retained_fraction_is_in_the_embedding_cache(tmp_path, bracketed, monkeypatch):
    monkeypatch.setattr(vad, "load_silero", CountingVad())
    extract_sessions([write_session(tmp_path, "M1-01", bracketed)], "fake", SpyEncoder,
                     cache_dir=tmp_path / "c")
    path = cache_path(tmp_path / "c", "fake", "M1-01")
    assert load_cached(path, cache_key("fake", WindowParams()), "M1-01").retained_fraction == 5 / 11
    # A different minimum makes the embeddings stale, so old ones are never mixed in.
    assert load_cached(path, cache_key("fake", WindowParams(min_speech=0.6)), "M1-01") is None


def test_zero_minimum_turns_vad_off(tmp_path, bracketed, monkeypatch):
    monkeypatch.setattr(vad, "load_silero", no_call)
    run = extract_sessions([write_session(tmp_path, "M1-01", bracketed)], "fake", SpyEncoder,
                           WindowParams(min_speech=0), tmp_path / "c")
    assert len(run.sessions[0].embeddings) == 11 and run.sessions[0].retained_fraction == 1


@pytest.mark.parametrize("spoil", [
    lambda path, monkeypatch: path.write_bytes(b"PK\x03\x04truncated"),
    lambda path, monkeypatch: monkeypatch.setattr(vad, "MASK_KEY", "another version"),
])
def test_unusable_mask_is_computed_again(tmp_path, spoil, monkeypatch):
    vad.detect_speech("M1-01", np.zeros(SR), CountingVad()(), tmp_path)
    assert load_mask(tmp_path, "M1-01").n_samples == SR
    spoil(tmp_path / "M1-01.npz", monkeypatch)
    assert load_mask(tmp_path, "M1-01") is None


def test_replaced_recording_is_not_cut_with_the_old_mask(tmp_path, bracketed):
    session = write_session(tmp_path, "M1-01", bracketed)
    extract_sessions([session], "a", SpyEncoder, cache_dir=tmp_path / "c")
    write_session(tmp_path, "M1-01", bracketed[: 10 * SR])
    with pytest.raises(ValueError, match="recording changed"):
        extract_sessions([session], "b", SpyEncoder, cache_dir=tmp_path / "c")


def test_session_without_speech_does_not_cost_the_others(tmp_path, bracketed, monkeypatch):
    silent = write_session(tmp_path, "M1-01", np.zeros(6 * SR, np.float32))
    good = write_session(tmp_path, "M1-02", bracketed)
    monkeypatch.setattr(vad, "load_silero", lambda: lambda audio: (
        np.array([[6.0, 12.0]]) if audio.any() else np.empty((0, 2))))
    with pytest.raises(ValueError, match="M1-01"):
        extract_sessions([silent, good], "fake", SpyEncoder, cache_dir=tmp_path / "c")
    assert cache_path(tmp_path / "c", "fake", "M1-02").exists()


# --------------------------------------------------------------------------
# voicereg validate-data
# --------------------------------------------------------------------------


@pytest.fixture
def project(tmp_path, bracketed):
    """Three sessions: fine, nearly silent, fine."""
    audio = tmp_path / "audio"
    audio.mkdir()
    quiet = np.zeros_like(bracketed)
    for i, x in enumerate((bracketed, quiet, bracketed), 1):
        write_session(audio, f"M1-0{i}", x)
    (audio / "sessions.yaml").write_text(yaml.safe_dump({"sessions": [
        {"session_id": f"M1-0{i}", "module_id": "M1", "date": f"2026-09-0{i}",
         "audio_file": f"M1-0{i}.wav"} for i in (1, 2, 3)]}))
    (audio / "roster.yaml").write_text("modules:\n  M1:\n    professors: [P001]\n    students: [S001]\n")
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "audio": {"sessions_dir": str(audio)}, "window": {"length_s": 3.0, "hop_s": 1.5},
        "models_dir": str(tmp_path / "models"), "cache_dir": str(tmp_path / "cache")}))
    return tmp_path


def validate(project, *args):
    return CliRunner().invoke(app, ["validate-data", "--config", str(project / "config.yaml"), *args])


@pytest.mark.real_vad
def test_cli_validate_data_flags_the_broken_recording(project, monkeypatch):
    out = validate(project)
    assert out.exit_code == 0, out.output
    lines = {line.split(":")[0]: line for line in out.output.splitlines()}
    assert "retained_fraction 0.000" in lines["M1-02"] and "LOW" in lines["M1-02"]
    assert "LOW" not in lines["M1-01"] + lines["M1-03"]
    assert "1 of 3 sessions" in out.output

    monkeypatch.setattr(vad, "load_silero", no_call)
    assert validate(project).output == out.output  # from cache
    # Extraction reuses the masks that validation made.
    metas = load_sessions_index(project / "audio" / "sessions.yaml")[:1]
    extract_sessions(metas, "fake", SpyEncoder, cache_dir=project / "cache")


def test_cli_validate_data_reports_missing_and_unreadable_audio(project):
    (project / "audio" / "M1-01.wav").unlink()
    (project / "audio" / "M1-03.wav").write_bytes(b"not audio")
    out = validate(project)
    assert out.exit_code == 1
    assert "M1-01: AUDIO FILE MISSING" in out.output and "M1-03: UNREADABLE" in out.output
    assert "M1-02: retained_fraction" in out.output  # the rest is still checked


def test_cli_validate_data_without_vad(project, monkeypatch):
    monkeypatch.setattr(vad, "load_silero", no_call)
    out = validate(project, "--no-vad")
    assert out.exit_code == 0 and "retained_fraction" not in out.output


def test_retained_fractions_need_no_encoder(tmp_path, bracketed):
    session = write_session(tmp_path, "M1-01", bracketed)
    [(meta, kept)] = retained_fractions([session], WindowParams(), tmp_path / "vad", CountingVad())
    assert meta is session and kept == 5 / 11
