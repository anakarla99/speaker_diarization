"""Settings, paths, window params, encoder list."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Downloaded pretrained weights (gitignored; never trained, never modified).
MODELS_DIR = PROJECT_ROOT / "data" / "models"
# Third-party source checkouts that are not pip-installable (gitignored).
THIRD_PARTY_DIR = PROJECT_ROOT / "third_party"
# Derived, shareable outputs.
RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"

SAMPLE_RATE = 16_000
WINDOW_S = 3.0
HOP_S = 1.5
MIN_SPEECH_FRACTION = 0.5  # of a window, for it to be kept


@dataclass(frozen=True)
class Settings:
    """The parts of the YAML config used so far."""

    sessions_dir: Path
    models_dir: Path
    cache_dir: Path
    results_dir: Path
    references_dir: Path
    labels_dir: Path
    window_s: float
    hop_s: float
    min_speech: float


def load_settings(path: Path = DEFAULT_CONFIG) -> Settings:
    """Read the YAML config. Relative paths are resolved from the repo root."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return Settings(
        sessions_dir=PROJECT_ROOT / cfg["audio"]["sessions_dir"],
        models_dir=PROJECT_ROOT / cfg["models_dir"],
        cache_dir=PROJECT_ROOT / cfg["cache_dir"],
        results_dir=PROJECT_ROOT / cfg.get("results_dir", "results"),
        references_dir=PROJECT_ROOT / cfg.get("references_dir", "references"),
        labels_dir=PROJECT_ROOT / cfg.get("labels_dir", "labels"),
        window_s=float(cfg["window"]["length_s"]),
        hop_s=float(cfg["window"]["hop_s"]),
        min_speech=float(cfg["window"].get("min_speech_fraction", MIN_SPEECH_FRACTION)),
    )
