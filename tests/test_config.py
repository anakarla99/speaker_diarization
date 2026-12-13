import importlib


def test_config_imports() -> None:
    assert importlib.import_module("voicereg.config") is not None
