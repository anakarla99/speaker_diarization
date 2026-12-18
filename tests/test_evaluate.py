"""Evaluation tests: synthetic rosters, and registries with planted errors."""

from __future__ import annotations

import csv
import logging
from dataclasses import replace

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from voicereg.cli import app
from voicereg.evaluate import (
    Arm,
    SweepPoint,
    ambiguous_links,
    baseline_run,
    choose_most_merging,
    choose_threshold,
    cohort_ablation,
    detect_collisions,
    detect_fragmentation,
    evaluate_by_attendance,
    evaluate_by_role,
    evaluate_headcount,
    evaluate_professor,
    evaluate_run,
    plot_sweep,
    roster_discriminability,
    roster_roles,
    run_violations,
    summary_rows,
    suspect_collisions,
    threshold_sweep,
    write_summary,
    write_sweep,
)
from voicereg.extract import SessionEmbeddings, WindowParams, cache_key, cache_path, save_cache
from voicereg.ingest import ModuleRoster, Roster
from voicereg.registry import Registry
from voicereg.roles import SessionInput, link_sessions
from voicereg.session import Centroid
from voicereg.verify import read_queue

# Everybody has a different combination of modules, professors included, and
# nobody takes all three: such a person would hide every collision.
MODULES = {
    "A": ("P001", ["S001", "S002"]),
    "B": ("P002", ["S001", "S003"]),
    "C": ("P003", ["S002", "S003"]),
}
PEOPLE = ["P001", "P002", "P003", "S001", "S002", "S003"]


def make_roster(modules=MODULES, n_sessions: int = 3) -> Roster:
    return Roster(
        modules={m: ModuleRoster((p,), frozenset(s)) for m, (p, s) in modules.items()},
        session_modules={f"{m}{i}": m for i in range(1, n_sessions + 1) for m in modules},
    )


ROSTER = make_roster()
ALL = list(ROSTER.session_modules)  # A1 B1 C1 A2 ...: already in date order


def make_registry(*identities: tuple[str, str]) -> Registry:
    """Each identity as (role, "A1 A2 B1"), with meaningless vectors."""
    r = Registry()
    rng = np.random.default_rng(0)
    for role, sessions in identities:
        first, *rest = sessions.split()
        code = r.add(rng.standard_normal(8), first, first[0], role).code
        for s in rest:
            r.update(code, rng.standard_normal(8), s, s[0])
    return r


def perfect() -> list[tuple[str, str]]:
    return [("professor" if p[0] == "P" else "student",
             " ".join(s for s in ALL if s in ROSTER.attendance_vector(p, ALL))) for p in PEOPLE]


def history(roster: Roster = ROSTER, noise: float = 0.4, seed: int = 0,
            dim: int = 64) -> list[SessionInput]:
    """Everyone speaks in every session of theirs; professors talk most."""
    rng = np.random.default_rng(seed)
    people = sorted({p for m in roster.modules for p in roster.people_in(m)})
    voice = {p: rng.standard_normal(dim) / np.sqrt(dim) for p in people}
    out = []
    for sid, m in roster.session_modules.items():
        centroids = []
        for p in sorted(roster.people_in(m)):
            v = voice[p] + noise * rng.standard_normal(dim) / np.sqrt(dim)
            centroids.append(Centroid((v / np.linalg.norm(v)).astype(np.float32), 10,
                                      900.0 if p[0] == "P" else 60.0, sid))
        out.append(SessionInput(sid, m, tuple(centroids)))
    return out


# --------------------------------------------------------------------------
# Perfect linking
# --------------------------------------------------------------------------


def test_perfect_registry_scores_perfectly():
    r = make_registry(*perfect())
    a = evaluate_by_attendance(r, ROSTER, ALL)
    assert a.mean_jaccard == a.mean_jaccard_all_people == 1
    assert len(a.pairs) == 6 and not a.unmatched_identities and not a.unmatched_people
    assert detect_collisions(r, ROSTER) == []
    f = detect_fragmentation(r, ROSTER)
    assert (f.n_fragmented, f.factor) == (0, 1.0)
    p = evaluate_professor(r, ROSTER)
    assert p.accuracy == p.consistency == 1.0


# --------------------------------------------------------------------------
# Planted errors
# --------------------------------------------------------------------------


def test_planted_collision_is_found():
    # S001 (A, B) is fine; S002 (A, C) merged with P002 (B) is impossible.
    r = make_registry(("student", "A1 A2 B1"), ("student", "A1 B1 C1"))
    (c,) = detect_collisions(r, ROSTER)
    assert c.code == "S002" and c.modules == ("A", "B", "C")


def test_collision_within_shared_modules_is_invisible():
    """The documented blind spot: A1 may be P001 and A2 S002."""
    assert detect_collisions(make_registry(("student", "A1 A2")), ROSTER) == []


def test_someone_taking_every_module_hides_all_collisions(caplog):
    roster = make_roster({m: (p, [*ss, "S009"]) for m, (p, ss) in MODULES.items()})
    assert detect_collisions(make_registry(("student", "A1 B1 C1")), roster) == []
    d = roster_discriminability(roster)
    assert d.fraction == 1 and d.detectable_merges == 0  # unique signatures are not enough
    assert "COLLISIONS MOSTLY INVISIBLE" in caplog.text


def test_excluding_that_person_brings_suspicions_but_no_proof():
    modules = {m: (p, [*ss, "S009"]) for m, (p, ss) in MODULES.items()}
    everywhere = make_roster(modules)
    roster = replace(everywhere, cover_test_exclude=frozenset({"S009"}))
    r = make_registry(("student", "A1 B1 C1"), ("student", "A1 A2 B1"))
    assert detect_collisions(r, roster) == []  # S009 could have been in all three
    assert [c.code for c in suspect_collisions(r, roster)] == ["S001"]
    assert suspect_collisions(r, everywhere) == []  # never inferred: only listed codes count

    d = roster_discriminability(roster)
    assert d.detectable_merges == 0
    assert d.suspectable_merges == roster_discriminability(ROSTER).detectable_merges > 0


def test_the_budget_follows_the_suspected_count():
    modules = {m: (p, [*ss, "S009"]) for m, (p, ss) in MODULES.items()}
    roster = replace(make_roster(modules), cover_test_exclude=frozenset({"S009"}))
    low, high = threshold_sweep(history(roster), roster, [0.0, 0.99])
    assert low.n_collisions == high.n_collisions == 0
    assert low.n_collisions_suspected == 1 and high.n_collisions_suspected == 0
    # Linking is perfect at `low`: the one suspect is S009 itself. A budget of 1
    # would take it; the default of 0 does not. That is the accepted cost of 0.
    assert low.mean_jaccard_all_people == 1
    assert choose_threshold([low, high], max_collisions=1) == 0.0
    assert choose_threshold([low, high]) == 0.99


def test_planted_fragmentation_is_found():
    people = perfect()
    whole = people[PEOPLE.index("S001")][1].split()  # six sessions
    people[PEOPLE.index("S001")] = ("student", " ".join(whole[:4]))
    people.append(("student", " ".join(whole[4:])))
    r = make_registry(*people)
    f = detect_fragmentation(r, ROSTER)
    assert f.n_fragmented == 1 and f.factor == pytest.approx(7 / 6)
    a = evaluate_by_attendance(r, ROSTER, ALL)
    assert len(a.unmatched_identities) == 1 and a.mean_jaccard == pytest.approx((5 + 4 / 6) / 6)


def test_missed_person_lowers_only_the_all_people_mean():
    r = make_registry(*perfect()[:-1])
    a = evaluate_by_attendance(r, ROSTER, ALL)
    assert a.unmatched_people == ("S003",)
    assert a.mean_jaccard == 1 and a.mean_jaccard_all_people == pytest.approx(5 / 6)


def test_assignment_is_optimal_not_greedy():
    roster = make_roster({"A": ("P001", ["S001"]), "B": ("P002", ["S001"])}, n_sessions=2)
    # First identity fits S001 (all) at 3/4 and P001 (A) at 2/3; second fits only S001.
    r = make_registry(("student", "A1 A2 B1"), ("student", "A1 A2 B1 B2"))
    a = evaluate_by_attendance(r, roster, list(roster.session_modules))
    assert dict((c, p) for c, p, _ in a.pairs) == {"S001": "P001", "S002": "S001"}


def test_people_sharing_a_signature_are_not_called_fragmented():
    roster = make_roster({"A": ("P001", ["S001", "S002"])}, n_sessions=2)
    r = make_registry(*[("student", "A1 A2")] * 3)
    assert detect_fragmentation(r, roster).n_fragmented == 0
    r = make_registry(*[("student", "A1 A2")] * 4)
    assert detect_fragmentation(r, roster).n_fragmented == 1


def test_session_filter():
    r = make_registry(*perfect())
    a = evaluate_by_attendance(r, ROSTER, ["A1", "A2"])
    assert {p for _, p, _ in a.pairs} == {"P001", "S001", "S002"}


# --------------------------------------------------------------------------
# Headcount and professor
# --------------------------------------------------------------------------


def test_headcount():
    h = history()
    full, short = h[0], SessionInput(h[1].session_id, h[1].module_id, h[1].centroids[:2])
    report = evaluate_headcount([full, short], ROSTER)
    assert (report.mae, report.exact_rate, report.bias) == (0.5, 0.5, -0.5)
    assert report.per_session == (("A1", 3, 3), ("B1", 2, 3))


def test_wrong_professor_is_caught():
    people = perfect()
    people[0] = ("student", people[0][1])                          # P001 not recognised ...
    people[PEOPLE.index("S002")] = ("professor", "A1 C1 A2 C2 A3 C3")  # ... S002 took the role
    p = evaluate_professor(make_registry(*people), ROSTER)
    by_module = {m.module_id: m for m in p.modules}
    # Heard in C as well, the impostor is a wrong professor there too.
    assert not by_module["A"].consistent and not by_module["C"].consistent
    assert by_module["B"].consistent
    assert p.accuracy < 1


def test_module_without_professor_counts_as_wrong():
    people = perfect()
    people[0] = ("student", people[0][1])
    p = evaluate_professor(make_registry(*people), ROSTER)
    assert p.modules[0].inferred == () and p.accuracy == pytest.approx(2 / 3)


def test_any_professor_of_a_shared_module_is_correct():
    roster = make_roster(MODULES, n_sessions=4)
    shared = Roster({**roster.modules, "A": ModuleRoster(("P001", "P009"), roster.modules["A"].students)},
                    roster.session_modules)
    taught = [("professor", "A1 A3"), ("professor", "A2 A4"), ("student", "A1 A2 A3 A4 B1 B2 B3 B4"),
              ("student", "A1 A2 A3 A4 C1 C2 C3 C4")]
    a = evaluate_professor(make_registry(*taught), shared).modules[0]
    assert a.known == ("P001", "P009") and len(a.inferred) == 2
    assert a.consistent and a.verifiable  # their sharing a signature with each other does not matter
    # One of them not heard yet is fine; S001 (A and B) in the role is not.
    assert evaluate_professor(make_registry(taught[0]), shared).modules[0].consistent
    wrong = make_registry(taught[0], taught[3], ("professor", "A2 A4 B1 B2"))
    assert not evaluate_professor(wrong, shared).modules[0].consistent


def test_linking_in_evaluation_knows_how_many_professors_there_are():
    two = Roster({"A": ModuleRoster(("P001", "P002"), frozenset({"S001"}))},
                 {f"A{i}": "A" for i in range(1, 5)})
    voice = np.eye(8, dtype=np.float32)
    turns = [SessionInput(f"A{i}", "A", (Centroid(voice[i % 2], 10, 900.0, f"A{i}"),
                                        Centroid(voice[2], 10, 60.0, f"A{i}"))) for i in range(1, 5)]
    arm = cohort_ablation(turns, two, threshold=0.5)["with cohort"]
    assert len(arm.evaluation.professor.modules[0].inferred) == 2


def test_professor_is_unverifiable_next_to_a_single_module_student():
    roster = make_roster({"A": ("P001", ["S001"])})
    p = evaluate_professor(make_registry(("professor", "A1 A2 A3"), ("student", "A1 A2")), roster)
    assert p.accuracy is None and p.consistency == 1


# --------------------------------------------------------------------------
# Discriminability
# --------------------------------------------------------------------------


def test_discriminability_high():
    d = roster_discriminability(ROSTER)
    assert (d.n_unique, d.n_people, d.groups) == (6, 6, ())
    assert d.detectable_merges == pytest.approx(6 / 15)


def test_discriminability_low_warns(caplog):
    roster = make_roster({"MOD_B": ("P002", ["S001", "S004", "S007", "S011"]),
                          "MOD_D": ("P005", ["S004", "S007", "S019"])})
    d = roster_discriminability(roster)
    assert (d.n_unique, d.n_people) == (0, 7)
    assert ("S004", "S007") in d.groups
    assert "LOW DISCRIMINABILITY" in caplog.text


# --------------------------------------------------------------------------
# Baseline, sweep, ablation
# --------------------------------------------------------------------------


def test_baseline_shows_what_linking_buys():
    h = history()
    e = evaluate_run(baseline_run(h), ROSTER)
    assert e.n_identities == sum(len(s.centroids) for s in h)
    assert not e.collisions and e.attendance.mean_jaccard < 0.4
    linked = evaluate_run(link_sessions(h, threshold=0.5, use_cohort=False), ROSTER)
    assert linked.n_identities == 6 and linked.attendance.mean_jaccard == 1
    assert e.fragmentation.factor > linked.fragmentation.factor


def test_sweep_endpoints_and_operating_point():
    # No shared students: matching everyone to someone must merge across modules.
    roster = make_roster({"A": ("P001", ["S001", "S002", "S003", "S004"]),
                          "B": ("P002", ["S005", "S006", "S007", "S008"])})
    points = threshold_sweep(history(roster), roster, [-1.0, 0.5, 1.5], use_cohort=False)
    low, mid, high = points
    assert low.n_collisions > 0 and mid.n_collisions == high.n_collisions == 0
    assert mid.mean_jaccard == 1 and high.n_identities == 30
    assert high.fragmentation_factor > mid.fragmentation_factor == 1
    assert choose_threshold(points) == 0.5


def test_most_merging_takes_the_fewest_identities_within_the_budget():
    def p(t, n_identities, suspected):
        return SweepPoint(t, 0.5, 0.5, 0, suspected, 0, 1.0, n_identities)
    points = [p(0.5, 4, 3), p(0.6, 6, 1), p(0.7, 6, 1), p(0.8, 9, 0)]
    assert choose_most_merging(points, 1) == 0.7  # 0.5 is over budget; the tie goes up
    assert choose_most_merging(points, 0) == 0.8 and choose_most_merging(points, 3) == 0.5


def point(t: float, jaccard: float, collisions: int) -> SweepPoint:
    return SweepPoint(t, jaccard, jaccard, 0, collisions, 0, 1.0, 5)


def test_operating_point_ignores_a_lucky_zero():
    points = [point(0.2, 0.9, 0), point(0.3, 0.9, 2), point(0.4, 0.7, 0), point(0.5, 0.7, 0),
              point(0.6, 0.3, 0)]
    assert choose_threshold(points) == 0.5  # not 0.2; tie at 0.7 goes to the higher one
    assert choose_threshold(points, max_collisions=2) == 0.3
    with pytest.raises(ValueError):
        choose_threshold([point(0.9, 1, 3)])


def test_sweep_does_not_flood_the_log_but_restores_it(caplog):
    caplog.set_level(logging.INFO)
    threshold_sweep(history(), ROSTER, [-1.0, 0.5])
    assert not caplog.records and not logging.getLogger("voicereg.roles").disabled


def test_ablation_outputs(tmp_path):
    arms = cohort_ablation(history(), ROSTER, np.arange(0.2, 1.0, 0.1))
    assert list(arms) == ["with cohort", "without cohort", "baseline"]
    assert arms["without cohort"].evaluation.attendance.mean_jaccard == 1
    write_sweep(tmp_path / "x" / "sweep.csv", arms)
    write_summary(tmp_path / "x" / "summary.csv", arms)
    plot_sweep(tmp_path / "x" / "sweep.png", arms)
    with (tmp_path / "x" / "sweep.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 16
    assert (tmp_path / "x" / "sweep.png").stat().st_size > 10_000


# --------------------------------------------------------------------------
# By role, and the one-module rule for professors
# --------------------------------------------------------------------------


def test_roles_come_from_the_roster():
    assert roster_roles(ROSTER) == {p: "professor" if p[0] == "P" else "student" for p in PEOPLE}


def test_role_split_of_a_perfect_registry():
    r = make_registry(*perfect())
    by = evaluate_by_role(evaluate_by_attendance(r, ROSTER, ALL), detect_fragmentation(r, ROSTER), ROSTER)
    assert (by.mean_jaccard_professors, by.n_professors_scored) == (1.0, 3)
    assert (by.mean_jaccard_students, by.n_students_scored) == (1.0, 3)
    assert by.identities_per_professor == by.identities_per_student == 1.0


def test_a_split_professor_shows_only_on_the_professor_side():
    people = perfect()
    people[0] = ("professor", "A1 A2")
    r = make_registry(*people, ("professor", "A3"))  # P001 in two pieces
    a, f = evaluate_by_attendance(r, ROSTER, ALL), detect_fragmentation(r, ROSTER)
    by = evaluate_by_role(a, f, ROSTER)
    assert by.identities_per_professor == pytest.approx(4 / 3) and by.identities_per_student == 1.0
    assert by.mean_jaccard_professors == pytest.approx((2 / 3 + 1 + 1) / 3)
    assert by.mean_jaccard_students == 1.0
    # Nothing new: the overall means are the role means, weighted by size.
    assert a.mean_jaccard_all_people == pytest.approx(
        (by.mean_jaccard_professors * 3 + by.mean_jaccard_students * 3) / 6)
    assert f.factor == pytest.approx(
        (by.identities_per_professor * by.n_professors_found
         + by.identities_per_student * by.n_students_found) / (by.n_professors_found + by.n_students_found))


def test_an_empty_role_is_an_empty_cell_not_zero(tmp_path):
    alone = Roster({"A": ModuleRoster(("P001",), frozenset())}, {f"A{i}": "A" for i in range(1, 4)})
    arms = cohort_ablation(history(alone), alone, threshold=0.5)
    row = summary_rows(arms)[0]
    assert row["mean_jaccard_students"] is None and row["identities_per_student"] is None
    assert row["n_students_scored"] == 0 and row["n_professors_scored"] == 1
    write_summary(tmp_path / "summary.csv", arms)
    with (tmp_path / "summary.csv").open() as f:
        written = next(csv.DictReader(f))
    assert written["mean_jaccard_students"] == "" and written["n_students_scored"] == "0"


def test_refused_professor_matches_are_counted_not_prevented():
    two = Roster({"A": ModuleRoster(("P001",), frozenset({"S001"})),
                  "B": ModuleRoster(("P002",), frozenset({"S002"}))},
                 {"A1": "A", "A2": "A", "B1": "B"})
    voice = np.eye(8, dtype=np.float32)
    def session(sid: str, lead: int, other: int) -> SessionInput:
        return SessionInput(sid, sid[0], (Centroid(voice[lead], 10, 900.0, sid),
                                          Centroid(voice[other], 10, 60.0, sid)))
    # B1 is led by A's professor's voice: B has no cohort yet, so it is searched for.
    run = link_sessions([session("A1", 0, 1), session("A2", 0, 1), session("B1", 0, 2)],
                        threshold=0.5, relink=False)
    found = run_violations(run)
    assert len(found) == 1 and found[0].session_id == "B1"
    professor = next(i.code for i in run.registry if i.role == "professor" and "A" in i.modules)
    assert found[0].code == professor               # a registry code, not a roster one
    assert sum(i.role == "professor" for i in run.registry) == 2  # still refused: a new identity
    row = summary_rows({"x": Arm(0.5, run, evaluate_run(run, two))})[0]
    assert row["n_professor_rule_violations"] == 1 and row["professor_rule_codes"] == professor
    assert row["professor_modules_total"] == 2


# --------------------------------------------------------------------------
# Queue for verify pairs
# --------------------------------------------------------------------------


def test_ambiguous_links_cover_all_reasons():
    roster = make_roster({"A": ("P001", ["S001"]), "B": ("P002", ["S002"])})
    h = history(roster)
    merged = link_sessions(h, threshold=-1.0, use_cohort=False)  # A and B people collide
    links = ambiguous_links(merged, roster, "fake", -1.0)
    collision = next(k for k in links if k.reason == "possible_collision")
    assert collision.session_a[0] != collision.session_b[0]

    split = baseline_run(h)  # one session out of three: Jaccard 1/3
    links = ambiguous_links(split, roster, "fake", 0.85, band=0.1)
    assert {k.reason for k in links} == {"no_roster_match", "near_threshold"}
    assert all(k.session_a != k.session_b for k in links)


def test_clean_run_gives_no_ambiguous_links():
    run = link_sessions(history(), threshold=0.5, use_cohort=False)
    assert ambiguous_links(run, ROSTER, "fake", 0.5) == []


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def test_cli_evaluate_holds_back_the_final_split(tmp_path):
    roster = make_roster(n_sessions=5)
    audio = tmp_path / "audio"
    audio.mkdir()
    (audio / "sessions.yaml").write_text(yaml.safe_dump({"sessions": [
        {"session_id": s, "module_id": m, "date": f"2026-09-{int(s[1:]):02d}",
         "audio_file": f"{s}.wav"} for s, m in roster.session_modules.items()]}))
    (audio / "roster.yaml").write_text(yaml.safe_dump({"modules": {
        m: {"professors": [p], "students": ss} for m, (p, ss) in MODULES.items()}}))
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump({
        "audio": {"sessions_dir": str(audio)}, "window": {"length_s": 3.0, "hop_s": 1.5},
        "models_dir": str(tmp_path), "cache_dir": str(tmp_path / "cache"),
        "results_dir": str(tmp_path / "results"),
    }))
    args = ["evaluate", "--encoder", "cam++", "--config", str(config)]
    out = CliRunner().invoke(app, args)
    assert out.exit_code == 1 and "voicereg extract" in out.output

    rng = np.random.default_rng(1)
    key = cache_key("campplus", WindowParams())
    for s in history(roster):
        if s.session_id.endswith("5"):
            continue  # the final split is not even extracted: it must not be needed
        x = np.concatenate([c.vector + 0.2 * rng.standard_normal((20, 64)) / 8 for c in s.centroids])
        starts = np.arange(len(x)) * 1.5
        save_cache(cache_path(tmp_path / "cache", "campplus", s.session_id), key,
                   SessionEmbeddings(s.session_id, x.astype(np.float32), starts, starts + 3,
                                     0.0, "cpu", False))
    out = CliRunner().invoke(app, args)
    assert out.exit_code == 0, out.output
    assert "12 sessions (bootstrap + validation); 3 held back" in out.output
    folder = tmp_path / "results" / "evaluation" / "campplus"
    assert {p.name for p in folder.iterdir()} == {"sweep.csv", "sweep.png", "summary.csv"}
    read_queue(tmp_path / "results" / "ambiguous_links.csv")
