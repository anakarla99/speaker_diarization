"""Synthetic fixtures: sine-wave audio only, never real recordings."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pytest
import soundfile as sf

from voicereg import vad


def sine(freq: float, seconds: float, sr: int, channels: int = 1) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    wave = (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    return wave if channels == 1 else np.stack([wave] * channels, axis=1)


@pytest.fixture
def write_sine() -> Callable[..., Path]:
    def _write(path: Path, freq: float = 440.0, seconds: float = 1.0,
               sr: int = 16_000, channels: int = 1) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, sine(freq, seconds, sr, channels), sr)
        return path
    return _write


@pytest.fixture(autouse=True)
def everything_is_speech(request, monkeypatch):
    """Most tests use sine waves, which the real VAD rightly calls not
    speech. Mark a test `real_vad` to run Silero itself (it is installed
    with its weights, so nothing is downloaded)."""
    if "real_vad" not in request.keywords:
        monkeypatch.setattr(vad, "load_silero",
                            lambda: lambda audio: np.array([[0.0, audio.size / 16_000]]))
