from __future__ import annotations

import logging
import math

import numpy as np
import pytest

from voicereg.ingest import ModuleRoster, Roster
from voicereg.matching import match_session
from voicereg.registry import Registry
from voicereg.roles import infer_roles, lead_is_professor, record_session, relink_history
from voicereg.session import Centroid

T = 0.5


def axis(i: int, lean: int | None = None, amount: float = 0.0) -> np.ndarray:
    """Unit vector along axis i, leaning towards another axis by `amount`."""
    v = np.zeros(12)
    v[i] = 1.0
    if lean is not None:
        v[i], v[lean] = math.sqrt(1 - amount**2), amount
    return v.astype(np.float32)


def voices(session: str, *vecs_and_seconds) -> list[Centroid]:
    return [Centroid(v, int(s), float(s), session) for v, s in vecs_and_seconds]


def process(registry: Registry, module: str, centroids, threshold: float = T, n_professors: int = 1):
    result = match_session(centroids, registry, module, threshold=threshold)
    return record_session(result, centroids, registry, module, n_professors)


# --------------------------------------------------------------------------
# Role inference
# --------------------------------------------------------------------------


def test_infer_roles():
    g = infer_roles(voices("s", (axis(0), 20), (axis(1), 100), (axis(2), 50)))
    assert g.roles == ("student", "professor", "student")
    assert g.confidence == 2.0


def test_infer_roles_edge_cases():
    assert infer_roles(voices("s", (axis(0), 20))).confidence == math.inf
    assert infer_roles(voices("s", (axis(0), 20), (axis(1), 20))).confidence == 1.0
    with pytest.raises(ValueError):
        infer_roles([])


# --------------------------------------------------------------------------
# Writing with the professor rule
# --------------------------------------------------------------------------


def test_roles_are_written_and_stay_put():
    r = Registry()
    process(r, "B", voices("B1", (axis(0), 100), (axis(1), 10)))
    assert [(p.code, p.role) for p in r] == [("U001", "professor"), ("U002", "student")]
    # A student dominates one day: nobody changes role.
    rec = process(r, "B", voices("B2", (axis(0), 10), (axis(1), 100)))
    assert rec.codes == ("U001", "U002") and not rec.violations
    assert [p.role for p in r] == ["professor", "student"]


def test_student_may_belong_to_several_modules(caplog):
    r = Registry()
    process(r, "B", voices("B1", (axis(0), 100), (axis(1), 10)))
    rec = process(r, "D", voices("D1", (axis(2), 100), (axis(1), 10)))
    assert rec.codes[1] == "U002" and r.get("U002").modules == {"B", "D"}
    assert not rec.violations and "COLLISION" not in caplog.text


@pytest.mark.parametrize("seconds", [100, 10])
def test_professor_in_second_module_is_refused_and_logged(caplog, seconds):
    r = Registry()
    process(r, "B", voices("B1", (axis(0), 100), (axis(1), 10)))
    rec = process(r, "D", voices("D1", (axis(0), seconds), (axis(5), 50)))
    assert rec.codes[0] == "U003" and r.get("U001").modules == {"B"}
    assert len(r.get("U001").centroids) == 1
    assert [v.code for v in rec.violations] == ["U001"]
    assert "PROBABLE COLLISION" in caplog.text and "U001" in caplog.text


def test_student_elsewhere_matching_a_new_professor_is_refused():
    r = Registry()
    process(r, "B", voices("B1", (axis(0), 100), (axis(1), 10)))
    rec = process(r, "D", voices("D1", (axis(1), 100), (axis(5), 10)))
    assert [v.code for v in rec.violations] == ["U002"]
    assert r.get("U002").role == "student" and r.get("U002").modules == {"B"}
    assert r.get(rec.codes[0]).role == "professor"


def test_new_lead_voice_in_module_with_professor_stays_unknown():
    r = Registry()
    process(r, "B", voices("B1", (axis(0), 100), (axis(1), 10)))
    rec = process(r, "B", voices("B2", (axis(7), 100), (axis(1), 10)))
    assert r.get(rec.codes[0]).role == "unknown"


def test_two_professors_may_alternate(caplog):
    caplog.set_level(logging.INFO, logger="voicereg.roles")
    r = Registry()
    for day, teacher in enumerate((0, 7, 0, 7)):
        process(r, "B", voices(f"B{day}", (axis(teacher), 100), (axis(1), 10)), n_professors=2)
    assert [(p.code, p.role) for p in r] == [
        ("U001", "professor"), ("U002", "student"), ("U003", "professor")]
    assert "lead voice" not in caplog.text
    # Both places are taken: the next unknown lead voice gets no role.
    rec = process(r, "B", voices("B9", (axis(9), 100), (axis(1), 10)), n_professors=2)
    assert r.get(rec.codes[0]).role == "unknown" and "U001, U003" in caplog.text


def test_known_student_never_fills_the_second_professors_place():
    r = Registry()
    process(r, "B", voices("B1", (axis(0), 100), (axis(1), 10)), n_professors=2)
    process(r, "B", voices("B2", (axis(0), 10), (axis(1), 100)), n_professors=2)
    assert [p.role for p in r] == ["professor", "student"]


def test_lead_is_correct_if_it_is_any_professor_of_the_module():
    roster = Roster({"B": ModuleRoster(("P001", "P002"), frozenset({"S001"})),
                     "D": ModuleRoster(("P003",), frozenset({"S001"}))}, {})
    c = voices("B1", (axis(1), 10), (axis(0), 100))
    for lead, right in (("P001", True), ("P002", True), ("P003", False), ("S001", False), (None, None)):
        assert lead_is_professor(c, ("S001", lead), roster, "B") is right


def test_talk_time_is_never_logged_or_shown(caplog):
    caplog.set_level(logging.DEBUG)
    r = Registry()
    rec = process(r, "B", voices("B1", (axis(0), 7919), (axis(1), 101)))
    process(r, "B", voices("B2", (axis(3), 7919), (axis(1), 101)))
    relink_history(r, [rec], threshold=T)
    shown = caplog.text + repr(rec) + repr(infer_roles(rec.centroids))
    assert "7919" not in shown and "78." not in shown


# --------------------------------------------------------------------------
# Re-linking
# --------------------------------------------------------------------------


def seed(registry: Registry, vec, session: str, module: str, role="student") -> str:
    return registry.add(vec, session, module, role).code


def test_bridging_session_lets_history_be_repaired(caplog):
    """One person sounds different on days 1 and 2, so is split. Day 3 lies
    in between and joins the later identity; only now can day 1 be linked."""
    caplog.set_level(logging.INFO, logger="voicereg.roles")
    r = Registry()
    day1, day2, day3 = axis(1), axis(1, 2, 0.9), axis(1, 2, 0.6)  # day1.day2 = 0.44
    records = [
        process(r, "B", voices("B1", (axis(0), 100), (day1, 10))),
        process(r, "B", voices("B2", (axis(0), 100), (day2, 10))),
        process(r, "B", voices("B3", (axis(0), 100), (day3, 10))),
    ]
    assert [x.codes[1] for x in records] == ["U002", "U003", "U003"]
    report = relink_history(r, records, threshold=T)
    (m,) = report.merges
    assert (m.kept, m.retired) == ("U002", "U003") and m.similarity == pytest.approx(0.8)
    assert (report.n_before, report.n_after) == (3, 2) and not report.disagreements
    assert "merged U003 into U002 (similarity 0.8000)" in caplog.text


def test_student_split_across_modules_is_merged():
    r = Registry()
    seed(r, axis(1), "B1", "B")
    seed(r, axis(1, 2, 0.3), "D1", "D")
    relink_history(r, [], threshold=T)
    assert len(r) == 1 and r.get("S001").modules == {"B", "D"}


def test_below_threshold_is_not_merged():
    r = Registry()
    seed(r, axis(1), "B1", "B")
    seed(r, axis(1, 2, 0.9), "B2", "B")
    assert not relink_history(r, [], threshold=T).merges and len(r) == 2


def test_one_round_does_not_chain():
    """a-b and b-c are similar, a-c are not: merging all three would be a collision."""
    r = Registry()
    for k, deg in enumerate((0, 50, 101)):
        v = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))], dtype=np.float32)
        seed(r, v, f"B{k}", "B")
    report = relink_history(r, [], threshold=T)
    assert [(m.kept, m.retired) for m in report.merges] == [("S001", "S002")] and len(r) == 2


@pytest.mark.parametrize("a, b, reason", [
    (("B1", "B", "student"), ("B1", "B", "student"), "both heard in B1"),
    (("B1", "B", "professor"), ("D1", "D", "professor"), "belong to B, D"),
    (("B1", "B", "professor"), ("D1", "D", "unknown"), "belong to B, D"),
    (("B1", "B", "professor"), ("B2", "B", "student"), "other a student"),
])
def test_impossible_merges_are_blocked_and_logged(caplog, a, b, reason):
    r = Registry()
    codes = {seed(r, axis(1), *a), seed(r, axis(1, 2, 0.1), *b)}
    report = relink_history(r, [], threshold=T)
    (blocked,) = report.blocked
    assert {blocked.code_a, blocked.code_b} == codes and reason in blocked.reason
    assert len(r) == 2 and "BLOCKED" in caplog.text


def test_blocked_neighbour_does_not_hide_the_true_match():
    r = Registry()
    seed(r, axis(1), "B1", "B")               # S001
    seed(r, axis(1, 2, 0.2), "B1", "B")       # S002: nearest to S001, but same session
    seed(r, axis(1, 3, 0.5), "B2", "B")       # S003: S001 on another day
    report = relink_history(r, [], threshold=T)
    assert [(m.kept, m.retired) for m in report.merges] == [("S001", "S003")]
    assert len(report.blocked) == 1


def test_rematching_ignores_the_sessions_own_centroids():
    """A voice filed under the wrong person is reported, although it matches
    its own stored centroid perfectly."""
    r = Registry()
    seed(r, axis(1), "B1", "B")
    seed(r, axis(2), "B1", "B")
    c = voices("B2", (axis(2, 3, 0.1), 10))
    r.update("S001", c[0].vector, "B2", "B")  # wrong: should be S002
    from voicereg.roles import SessionRecord
    report = relink_history(r, [SessionRecord("B2", "B", tuple(c), ("S001",))], threshold=T)
    (d,) = report.disagreements
    assert (d.current, d.proposed) == ("S001", "S002")
    assert len(r.get("S001").centroids) == 2  # reported, not moved


def test_relink_needs_a_threshold_and_handles_empty_registry():
    assert relink_history(Registry(), [], threshold=T).n_after == 0
    with pytest.raises(ValueError, match="tuned"):
        relink_history(Registry(), [], threshold=None)
