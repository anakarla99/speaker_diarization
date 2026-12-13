from pathlib import Path

import yaml

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def test_default_config_parses() -> None:
    cfg = yaml.safe_load(CONFIG.read_text())
    assert cfg["window"] == {"length_s": 3.0, "hop_s": 1.5, "min_speech_fraction": 0.5}
    assert cfg["matching"]["threshold"] is None
    assert cfg["encoders"]
    assert cfg["registry"]["path"]
