from __future__ import annotations

import json

import numpy as np
import pytest

from voicereg.registry import Identity, Registry


def unit(*xs: float) -> np.ndarray:
    v = np.zeros(4)
    v[:len(xs)] = xs
    return (v / np.linalg.norm(v)).astype(np.float32)


@pytest.fixture
def registry() -> Registry:
    r = Registry()
    r.add(unit(1), "B-1", "MOD_B", "professor")      # P001
    r.add(unit(0, 1), "B-1", "MOD_B", "student")     # S001
    r.add(unit(0, 0, 1), "D-1", "MOD_D", "student")  # S002
    return r


def test_codes_are_issued_per_role(registry):
    assert [i.code for i in registry] == ["P001", "S001", "S002"]
    assert registry.add(unit(0, 0, 0, 1), "B-1", None, "unknown").code == "U001"


def test_query(registry):
    best, score = registry.query(5 * unit(0.1, 1))  # input need not be normalised
    assert best.code == "S001" and score == pytest.approx(1 / np.sqrt(1.01))
    best, _ = registry.query(unit(0.1, 1), candidates=registry.cohort_for("MOD_D"))
    assert best.code == "S002"
    assert registry.query(unit(1), candidates=[]) == (None, float("-inf"))
    assert Registry().query(unit(1)) == (None, float("-inf"))


def test_similarity_is_max_over_centroids_not_distance_to_mean():
    r = Registry()
    r.add(unit(1), "s1", "M", "student")       # heard on two very different days
    r.update("S001", unit(0, 1), "s2", "M")
    r.add(unit(0.75, 0.2, 0.63), "s1", "M", "student")
    best, score = r.query(unit(1))
    assert best.code == "S001" and score == pytest.approx(1)
    # Averaging the two days would have scored 0.71 and lost to S002 (0.75).
    mean = np.mean(r.get("S001").centroids, axis=0)
    assert unit(1) @ (mean / np.linalg.norm(mean)) < r.get("S002").similarity(unit(1))


def test_update_tracks_sessions_and_modules(registry):
    registry.update("S001", unit(0, 1, 0.1), "D-1", "MOD_D")
    registry.update("S001", unit(0, 1, 0.2), "D-1", "MOD_D")
    s = registry.get("S001")
    assert len(s.centroids) == 3
    assert s.sessions_seen == ["B-1", "D-1"] and s.modules == {"MOD_B", "MOD_D"}
    assert [i.code for i in registry.cohort_for("MOD_D")] == ["S001", "S002"]


def test_merge(registry):
    registry.merge("S001", "S002")
    s = registry.get("S001")
    assert len(s.centroids) == 2 and s.modules == {"MOD_B", "MOD_D"}
    assert "S002" not in registry
    with pytest.raises(KeyError, match="merged into S001"):
        registry.get("S002")
    assert registry.add(unit(1, 1), "B-2", "MOD_B", "student").code == "S003"  # S002 not reused


def test_merge_chain_and_role(registry):
    registry.add(unit(0, 0, 0, 1), "B-2", "MOD_B", "unknown")
    registry.merge("U001", "S002")
    assert registry.get("U001").role == "student"
    registry.merge("S001", "U001")
    assert registry.merged_into == {"S002": "S001", "U001": "S001"}


def test_merge_rejects_nonsense(registry):
    with pytest.raises(ValueError, match="itself"):
        registry.merge("S001", "S001")
    with pytest.raises(ValueError, match="professor"):
        registry.merge("P001", "S001")
    with pytest.raises(KeyError):
        registry.merge("S001", "S999")


def test_save_load_round_trip(registry, tmp_path):
    registry.update("S001", unit(0, 1, 0.3), "B-2", "MOD_B")
    registry.merge("S001", "S002")
    path = tmp_path / "reg" / "registry.json"
    registry.save(path)
    assert {p.name for p in path.parent.iterdir()} == {"registry.json", "registry.npz"}
    back = Registry.load(path)
    assert back.merged_into == registry.merged_into
    for a, b in zip(registry, back, strict=True):
        assert (a.code, a.role, a.sessions_seen, a.modules) == (b.code, b.role, b.sessions_seen, b.modules)
        np.testing.assert_array_equal(a.centroids, b.centroids)
    assert back.add(unit(1, 1), "x", None, "student").code == "S003"


def test_save_load_empty(tmp_path):
    Registry().save(tmp_path / "r.json")
    assert len(Registry.load(tmp_path / "r.json")) == 0


def test_load_rejects_mismatched_files(registry, tmp_path):
    registry.save(tmp_path / "a.json")
    registry.update("S001", unit(1, 1))
    registry.save(tmp_path / "b.json")
    (tmp_path / "b.npz").replace(tmp_path / "a.npz")
    with pytest.raises(ValueError, match="do not belong together"):
        Registry.load(tmp_path / "a.json")


def test_names_are_rejected_and_not_echoed(registry, tmp_path):
    with pytest.raises(ValueError) as exc:
        Identity("Jane", "student", [unit(1)], [], set())
    assert "Jane" not in str(exc.value)
    path = tmp_path / "r.json"
    registry.save(path)
    doc = json.loads(path.read_text())
    doc["identities"][0]["code"] = "Jane"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        Registry.load(path)


def test_bad_vectors_rejected(registry):
    for bad in (np.zeros(4), np.full(4, np.nan), np.ones(5), np.ones((1, 4))):
        with pytest.raises(ValueError):
            registry.update("S001", bad)
    assert len(registry.get("S001").centroids) == 1
