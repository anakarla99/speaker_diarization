from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from voicereg.matching import apply_match, assign, match_session
from voicereg.registry import Registry
from voicereg.session import Centroid

DIM = 64


def noisy(v: np.ndarray, noise: float, rng: np.random.Generator) -> np.ndarray:
    x = v + noise * rng.standard_normal(v.size) / np.sqrt(v.size)
    return (x / np.linalg.norm(x)).astype(np.float32)


def voices(vectors, session_id: str = "new") -> list[Centroid]:
    return [Centroid(np.asarray(v, dtype=np.float32), 10, 15.0, session_id) for v in vectors]


def people(n: int, seed: int = 0) -> np.ndarray:
    """n nearly orthogonal 'true' voices."""
    x = np.random.default_rng(seed).standard_normal((n, DIM))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def vec(*xs: float) -> np.ndarray:
    """Unit vector with these exact leading coordinates; the rest of its
    length goes into a last coordinate that no registered person uses."""
    v = np.zeros(4)
    v[:len(xs)] = xs
    v[3] = np.sqrt(1 - np.sum(np.square(xs)))
    return v


def two_people() -> Registry:
    """S001 = first axis, S002 = second axis."""
    r = Registry()
    r.add(np.eye(4)[0], "old", "M", "student")
    r.add(np.eye(4)[1], "old", "M", "student")
    return r


def test_known_people_are_recognised_and_strangers_are_new():
    rng = np.random.default_rng(1)
    truth = people(6)
    r = Registry()
    for v in truth[:5]:
        r.add(noisy(v, 0.4, rng), "old", "M", "student")
    heard = [3, 0, 5, 4]  # person 5 was never registered
    result = match_session(voices([noisy(truth[i], 0.4, rng) for i in heard]), r, "M", threshold=0.5)
    assert result.codes == ("S004", "S001", None, "S005")
    assert result.scores.shape == (4, 5)
    assert result.candidate_codes == ("S001", "S002", "S003", "S004", "S005")


def test_assignment_solver_beats_greedy():
    # Voice 0 is really S002 and voice 1 is really S001, but voice 0 sounds
    # marginally more like S001.
    r = two_people()
    v = voices([vec(0.71, 0.69), vec(0.70, 0.10)])
    result = match_session(v, r, threshold=0.5)

    # Per-voice argmax puts two voices of one session on the same person.
    assert result.scores.argmax(axis=1).tolist() == [0, 0]
    # Best-pair-first greedy gives S001 to voice 0, leaving voice 1 "new".
    assert np.unravel_index(result.scores.argmax(), result.scores.shape) == (0, 0)
    assert result.scores[1, 1] < 0.5

    assert result.codes == ("S002", "S001")


def test_rejected_pairs_do_not_influence_the_assignment():
    # Voice 0 is S001; voice 1 is a stranger who resembles S001.
    r = two_people()
    result = match_session(voices([vec(0.90, 0.30), vec(0.75, -0.10)]), r, threshold=0.5)
    # Maximising raw similarity would swap them and lose the 0.90 match.
    assert linear_sum_assignment(result.scores, maximize=True)[1].tolist() == [1, 0]
    assert result.codes == ("S001", None)


def test_no_two_voices_share_a_person():
    rng = np.random.default_rng(2)
    r = two_people()
    v = voices([noisy(np.eye(4)[0], 0.3, rng) for _ in range(4)])
    matched = [c for c in match_session(v, r, threshold=-1.0).codes if c]
    assert len(matched) == len(set(matched)) == 2


def test_threshold_boundary_and_validation():
    assert assign(np.array([[0.5]]), 0.5) == [0]
    assert assign(np.array([[0.4999]]), 0.5) == [None]
    for bad in (None, float("nan")):
        with pytest.raises(ValueError, match="tuned"):
            assign(np.array([[0.5]]), bad)


def test_threshold_sweep_equals_rerunning():
    rng = np.random.default_rng(3)
    truth = people(8)
    r = Registry()
    for v in truth[:6]:
        r.add(noisy(v, 1.5, rng), "old", "M", "student")
    v = voices([noisy(t, 1.5, rng) for t in truth[2:]])
    base = match_session(v, r, threshold=0.5)
    seen = set()
    for t in np.linspace(-0.2, 1.0, 13):
        swept = base.at_threshold(t)
        assert swept.codes == match_session(v, r, threshold=t).codes
        seen.add(swept.codes)
    assert len(seen) > 2  # the sweep actually changes decisions


def test_cohort_restricts_candidates():
    r = two_people()
    r.add(vec(0.9, 0.1), "other", "N", "student")  # S003, only in module N
    v = voices([np.eye(4)[0]])
    assert match_session(v, r, "N", threshold=0.5).codes == ("S003",)
    assert match_session(v, r, "M", threshold=0.5).candidate_codes == ("S001", "S002")
    assert match_session(v, r, threshold=0.5).candidate_codes == ("S001", "S002", "S003")


def test_unseen_module_falls_back_to_whole_registry():
    assert match_session(voices([np.eye(4)[0]]), two_people(), "NEW", threshold=0.5).codes == ("S001",)


def test_empty_registry_makes_everyone_new():
    result = match_session(voices(people(3)), Registry(), "M", threshold=0.5)
    assert result.codes == (None, None, None) and result.scores.shape == (3, 0)


def test_matching_does_not_change_the_registry_until_applied():
    r = two_people()
    v = voices([np.eye(4)[0], np.eye(4)[2]])
    result = match_session(v, r, "M", threshold=0.5)
    assert len(r) == 2
    assert apply_match(result, v, r, "M") == ["S001", "U001"]
    assert len(r.get("S001").centroids) == 2 and r.get("S001").sessions_seen == ["old", "new"]
    assert r.get("U001").role == "unknown" and r.get("U001").modules == {"M"}
    with pytest.raises(ValueError, match="already in the registry"):
        apply_match(result, v, r, "M")


def test_mixed_sessions_rejected():
    with pytest.raises(ValueError, match="same session"):
        match_session(voices(people(1), "a") + voices(people(1), "b"), Registry(), threshold=0.5)


def test_several_sessions_end_to_end():
    """Same five people over four sessions, different subsets each time."""
    rng = np.random.default_rng(4)
    truth, r = people(5), Registry()
    codes_of: dict[int, set[str]] = {}
    for s, present in enumerate([[0, 1, 2], [2, 0, 3], [4, 1, 3, 0], [0, 1, 2, 3, 4]]):
        v = voices([noisy(truth[p], 0.5, rng) for p in present], f"s{s}")
        result = match_session(v, r, "M", threshold=0.5)
        for p, code in zip(present, apply_match(result, v, r, "M")):
            codes_of.setdefault(p, set()).add(code)
    assert len(r) == 5
    assert all(len(c) == 1 for c in codes_of.values())         # no fragmentation
    assert len(set.union(*codes_of.values())) == len(codes_of)  # no collision
