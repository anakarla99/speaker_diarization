"""Experiment tests: synthetic voices, no audio and no encoder."""

from __future__ import annotations

import csv
import datetime as dt
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

import voicereg.experiment as ex
from voicereg.cli import app
from voicereg.encoders import SPECS
from voicereg.extract import SessionEmbeddings, WindowParams, cache_key, cache_path, save_cache
from voicereg.ingest import (
    ModuleRoster,
    Roster,
    SessionMeta,
    make_splits,
)
from voicereg.roles import SessionInput, link_sessions
from voicereg.session import Centroid

MODULES = {
    "A": ("P001", ["S001", "S002"]),
    "B": ("P002", ["S001", "S003"]),
    "C": ("P003", ["S002", "S003"]),
}
N_SESSIONS = 5  # per module: 3 bootstrap, 1 validation, 1 final
DIM = 64
TURN = 12  # windows per turn

ROSTER = Roster(
    modules={m: ModuleRoster((p,), frozenset(s)) for m, (p, s) in MODULES.items()},
    session_modules={f"{m}{i}": m for i in range(1, N_SESSIONS + 1) for m in MODULES},
)
METAS = [SessionMeta(s, m, dt.date(2026, 9, int(s[1:])), Path(f"{s}.wav"))
         for s, m in ROSTER.session_modules.items()]
SPLITS = make_splits(METAS)
TUNE = {m.session_id for m in SPLITS.bootstrap}
SCORED = {m.session_id for m in SPLITS.validation}
DEV = [*SPLITS.bootstrap, *SPLITS.validation]


def voices(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    people = sorted({p for m in MODULES for p in ROSTER.people_in(m)})
    return {p: rng.standard_normal(DIM) / np.sqrt(DIM) for p in people}


def speak(meta: SessionMeta, noise: float = 0.5) -> tuple[SessionEmbeddings, SessionEmbeddings]:
    """(3 s windows, 1 s windows). The professor has two turns, each
    student one; nobody overlaps."""
    rng = np.random.default_rng(int(meta.session_id[1:]) * 10 + ord(meta.module_id))
    (professor,) = ROSTER.professors_of(meta.module_id)
    turns = [professor, *sorted(ROSTER.people_in(meta.module_id) - {professor}), professor]
    of_window = [p for p in turns for _ in range(TURN)]
    voice = voices()

    def embed(people, scale):
        x = np.stack([voice[p] + scale * rng.standard_normal(DIM) / np.sqrt(DIM) for p in people])
        return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)

    starts = np.arange(len(of_window)) * 1.5
    long = SessionEmbeddings(meta.session_id, embed(of_window, noise), starts, starts + 3, 0.0, "cpu", True)
    short_starts = np.arange(len(of_window) * 3) * 0.5
    short = SessionEmbeddings(meta.session_id, embed([of_window[i // 3] for i in range(len(short_starts))],
                                                     2 * noise),
                              short_starts, short_starts + 1, 0.0, "cpu", True)
    return long, short


def make_sessions(metas=DEV, noise: float = 0.5):
    sessions = []
    for m in metas:
        long, short = speak(m, noise)
        sessions.append(ex.encode(m, long, {1.0: short}))
    return sessions


def run(sessions, **kwargs):
    kwargs = {"tune_ids": TUNE, "scored_ids": SCORED, "thresholds": np.arange(0.2, 1.0, 0.1), **kwargs}
    return ex.run_cells("enc", sessions, ROSTER, **kwargs)


# --------------------------------------------------------------------------
# No leak from the future
# --------------------------------------------------------------------------


def test_walk_is_chronological_whatever_order_sessions_arrive_in():
    sessions = make_sessions()
    assert run(sessions[::-1], caps=[3.0]) == run(sessions, caps=[3.0])


def test_later_sessions_change_nothing_about_earlier_ones():
    sessions = make_sessions()
    walk = ex.in_date_order(sessions)
    history = [SessionInput(s.meta.session_id, s.meta.module_id, s.centroids) for s in walk]
    cut = 7
    # Replace the future with everybody else's voices.
    rng = np.random.default_rng(9)
    future = [replace(h, centroids=tuple(
        replace(c, vector=(v := rng.standard_normal(DIM)) / np.linalg.norm(v)) for c in h.centroids))
        for h in history[cut:]]
    for use_cohort in (False, True):
        a = link_sessions(history, threshold=0.6, use_cohort=use_cohort, relink=False)
        b = link_sessions(history[:cut] + future, threshold=0.6, use_cohort=use_cohort, relink=False)
        assert [r.codes for r in a.records[:cut]] == [r.codes for r in b.records[:cut]]


def test_experiments_never_relink(monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError("re-linking rewrites the past")
    monkeypatch.setattr("voicereg.roles.relink_history", forbidden)
    run(make_sessions(), caps=[None])


def test_a_session_cannot_tune_and_be_scored():
    sessions = make_sessions()
    with pytest.raises(ValueError, match="cannot both"):
        run(sessions, tune_ids=TUNE | SCORED)


def test_unplanned_sessions_are_refused():
    sessions = make_sessions(METAS)  # the final split slipped in
    with pytest.raises(ValueError, match="exactly"):
        run(sessions)


# --------------------------------------------------------------------------
# Cells
# --------------------------------------------------------------------------


def test_grid_has_one_row_per_cell_and_clean_voices_score_perfectly():
    rows = run(make_sessions(noise=0.1))
    assert [(r["length_cap_s"], r["cohort_prior"]) for r in rows] == [
        (c, p) for c in ("1", "3", "10", "30", "full") for p in ("off", "on")]
    for r in rows:
        assert r["max_collisions"] == 0 and r["n_sessions_scored"] == 3
    assert rows[-2]["mean_jaccard_all_people"] == 1 and rows[-2]["n_identities"] == 6


def test_rows_hold_nothing_that_would_need_a_voice_label():
    (row, _) = run(make_sessions(), caps=[None])
    assert not {"eer", "accuracy", "precision", "recall", "role_accuracy"} & set(row)
    assert all(v is not None for v in row.values())


# --------------------------------------------------------------------------
# Length cap
# --------------------------------------------------------------------------


def test_select_windows_respects_the_budget_and_takes_the_middle_of_the_longest_turn():
    starts = np.arange(40) * 1.5
    mine = np.zeros(40, dtype=bool)
    mine[0:4] = mine[10:21] = True
    def pick(cap):
        return ex.select_windows(mine, starts, starts + 3, cap).tolist()
    assert pick(3) == [15]
    assert pick(10) == [13, 14, 15, 16, 17]  # 9 s; one more window would make 10.5
    # The whole long turn covers 18 s; the remaining 12 s take all of the short one.
    assert pick(30) == [0, 1, 2, 3, *range(10, 21)]
    assert len(pick(0.5)) == 1


def test_caps_change_vectors_but_not_talk_time_and_full_is_untouched():
    session, *_ = make_sessions()
    assert ex.capped_centroids(session, None) is session.centroids
    for cap, n in ((1.0, 1), (3.0, 1), (10.0, 5)):
        capped = ex.capped_centroids(session, cap)
        assert [c.n_windows for c in capped] == [n] * 3
        assert [c.total_seconds for c in capped] == [c.total_seconds for c in session.centroids]
        assert all(abs(np.linalg.norm(c.vector) - 1) < 1e-6 for c in capped)


def test_one_second_cap_uses_a_short_window_inside_the_long_one():
    session, *_ = make_sessions()
    c = ex.capped_centroids(session, 1.0)[0]
    s, w = session.short[1.0], session.windows
    i = int(np.argmax(s.embeddings @ c.vector))
    (row,) = ex.select_windows(session.labels == 0, w.starts, w.ends, 3.0)
    assert w.starts[row] + 1 == s.starts[i] and s.ends[i] == w.ends[row] - 1


# --------------------------------------------------------------------------
# Roles and headcount
# --------------------------------------------------------------------------


def test_role_and_headcount_columns():
    rows = run(make_sessions(), caps=[3.0, None])
    assert len(rows) == 4
    for r in rows:
        assert r["professor_accuracy_roster"] == 1 and r["professor_modules_verifiable"] == 3
        assert r["headcount_within_bound"] == 1


def test_headcount_bound_is_a_ceiling_in_scored_sessions_only():
    from voicereg.registry import Registry
    from voicereg.roles import LinkRun, SessionRecord

    def record(sid, n_voices):  # three people are enrolled in every module
        return SessionRecord(sid, sid[0], tuple(Centroid(np.eye(8)[i], 1, 3.0, sid)
                                                for i in range(n_voices)), ())
    walk = LinkRun(Registry(), (record("A1", 8), record("A4", 4), record("B4", 3), record("C4", 2)))
    m = ex.label_free_metrics(walk, ROSTER, {"A4", "B4", "C4"})
    assert m["headcount_within_bound"] == pytest.approx(2 / 3)  # A4 has one too many; A1 is ignored


def test_professor_accuracy_is_empty_when_nothing_is_verifiable():
    # S009 takes only module A, so attendance cannot tell them from P001.
    alone = Roster({**ROSTER.modules, "A": ModuleRoster(("P001",), frozenset({"S001", "S009"}))},
                   ROSTER.session_modules)
    sessions = make_sessions([m for m in DEV if m.module_id == "A"])
    history = [SessionInput(s.meta.session_id, "A", s.centroids) for s in ex.in_date_order(sessions)]
    m = ex.label_free_metrics(link_sessions(history, threshold=0.6, relink=False), alone, {"A4"})
    assert m["professor_accuracy_roster"] is None and m["professor_modules_verifiable"] == 0


# --------------------------------------------------------------------------
# Collision budget
# --------------------------------------------------------------------------


def test_each_cap_and_cohort_is_swept_once_whatever_the_budgets(monkeypatch):
    sessions = make_sessions()
    swept, linked = [], []
    sweep, link = ex.threshold_sweep, ex.link_sessions
    monkeypatch.setattr(ex, "threshold_sweep", lambda *a, **k: swept.append(k) or sweep(*a, **k))
    monkeypatch.setattr(ex, "link_sessions", lambda *a, **k: linked.append(k) or link(*a, **k))
    for budgets in ((0,), (0, 1, 2, 3)):
        swept.clear(), linked.clear()
        rows = run(sessions, caps=[3.0, None], max_collisions=budgets)
        assert len(swept) == 4  # 2 caps x 2 cohort settings
        assert len(rows) == len(linked) == 4 * len(budgets)
        assert [r["max_collisions"] for r in rows] == [*budgets] * 4


def test_budget_zero_is_the_default_and_matches_a_separate_computation():
    sessions = make_sessions(noise=2.5)  # noisy enough for budgets to matter
    thresholds = np.arange(0, 1, 0.05)
    rows = run(sessions, caps=[3.0], thresholds=thresholds, max_collisions=(0, 1, 2, 3))
    default = run(sessions, caps=[3.0], thresholds=thresholds)
    assert [r for r in rows if r["max_collisions"] == 0] == default
    assert len({r["threshold"] for r in rows if r["cohort_prior"] == "off"}) == 4

    history = [SessionInput(s.meta.session_id, s.meta.module_id, ex.capped_centroids(s, 3.0))
               for s in ex.in_date_order(sessions)]
    tuning = [h for h in history if h.session_id in TUNE]
    for r, use_cohort in zip(default, (False, True), strict=True):
        points = ex.threshold_sweep(tuning, ROSTER, thresholds, use_cohort=use_cohort)
        assert r["threshold"] == ex.choose_threshold(points, max_collisions=0)
        alone = link_sessions(history, threshold=r["threshold"], use_cohort=use_cohort, relink=False,
                              professor_counts=ROSTER.professor_counts())
        expected = ex.roster_metrics(alone, ROSTER)
        assert {k: r[k] for k in expected} == expected


def test_rows_keep_tuning_and_scored_collisions_apart():
    rows = run(make_sessions(noise=2.5), caps=[3.0], thresholds=np.arange(0, 1, 0.05),
               max_collisions=(0, 2))
    assert [(r["n_collisions_suspected_tuning"], r["n_collisions_suspected_scored"],
             r["n_collisions_suspected"], r["n_collisions_detected"])
            for r in rows if r["cohort_prior"] == "off"] == [(0, 0, 0, 0), (2, 1, 3, 3)]


def test_scored_collisions_are_those_a_scored_session_proves():
    from voicereg.registry import Registry
    from voicereg.roles import LinkRun, SessionRecord

    registry, voice = Registry(), np.eye(4)[0]
    for later in (("B1", "C1"),  # nobody takes all three modules: proven while tuning
                  ("B1", "C4"),  # proven by C4 only
                  ("B4",)):      # S001 takes A and B: no collision
        code = registry.add(voice, "A1", "A").code
        for sid in later:
            registry.update(code, voice, sid, sid[0])
    walk = LinkRun(registry, tuple(SessionRecord(s, s[0], (), ())
                                   for s in ("A1", "B1", "C1", "B4", "C4")))
    assert ex.roster_metrics(walk, ROSTER)["n_collisions_detected"] == 2
    assert ex.suspected_from_scoring(walk, ROSTER, {"A4", "B4", "C4"}) == 1

    # With somebody in every module nothing is proven, whether excluded or not.
    everywhere = Roster({m: ModuleRoster(r.professors, r.students | {"S009"})
                         for m, r in ROSTER.modules.items()}, ROSTER.session_modules)
    excluded = replace(everywhere, cover_test_exclude=frozenset({"S009"}))
    for roster, suspected in ((everywhere, 0), (excluded, 2)):
        m = ex.roster_metrics(walk, roster)
        assert (m["n_collisions_detected"], m["n_collisions_suspected"]) == (0, suspected)
    assert ex.suspected_from_scoring(walk, excluded, {"A4", "B4", "C4"}) == 1


def test_a_budget_no_threshold_meets_is_logged_and_skipped(monkeypatch, caplog):
    sweep = ex.threshold_sweep
    monkeypatch.setattr(ex, "threshold_sweep", lambda *a, **k: [
        replace(p, n_collisions_suspected=2) for p in sweep(*a, **k)])
    with caplog.at_level(logging.WARNING):
        rows = run(make_sessions(), caps=[3.0], max_collisions=(0, 1, 2))
    assert [r["max_collisions"] for r in rows] == [2, 2]
    assert caplog.text.count("SKIPPED cell") == 4
    assert "length_cap_s=3, max_collisions=1" in caplog.text


# --------------------------------------------------------------------------
# Grid and CLI
# --------------------------------------------------------------------------


@pytest.fixture
def project(tmp_path):
    """A complete project whose final split is NOT extracted."""
    audio, results = tmp_path / "audio", tmp_path / "results"
    for d in (audio, results):
        d.mkdir()
    (audio / "sessions.yaml").write_text(yaml.safe_dump({"sessions": [
        {"session_id": m.session_id, "module_id": m.module_id, "date": m.date.isoformat(),
         "audio_file": m.audio_path.name} for m in METAS]}))
    (audio / "roster.yaml").write_text(yaml.safe_dump({"modules": {
        m: {"professors": [p], "students": s} for m, (p, s) in MODULES.items()}}))
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump({
        "audio": {"sessions_dir": str(audio)}, "window": {"length_s": 3.0, "hop_s": 1.5},
        "models_dir": str(tmp_path), "cache_dir": str(tmp_path / "cache"),
        "results_dir": str(results),
    }))
    with (results / "encoder_sizes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, ["name", *ex.SIZE_COLUMNS])
        w.writeheader()
        w.writerows({"name": n, **dict.fromkeys(ex.SIZE_COLUMNS, 1)} for n in SPECS)
    fill_cache(tmp_path, DEV)
    return tmp_path


def fill_cache(project: Path, metas) -> None:
    for m in metas:
        long, short = speak(m)
        for folder, params, s in (("", WindowParams(), long), ("windows_1s", WindowParams(1.0, 0.5), short)):
            save_cache(cache_path(project / "cache" / folder, "campplus", m.session_id),
                       cache_key("campplus", params), s)


def invoke(project: Path, *args: str):
    return CliRunner().invoke(app, ["experiment", "--encoders", "cam++", "--device", "cpu",
                                    "--config", str(project / "c.yaml"), *args])


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def test_dev_run_never_needs_the_final_split(project):
    out = invoke(project)
    assert out.exit_code == 0, out.output
    assert "3 most recent sessions held back" in out.output and "FINAL RUN" not in out.output
    rows = read(project / "results" / "experiments.csv")
    assert len(rows) == 10 and {r["scored_split"] for r in rows} == {"validation"}
    assert {r["max_collisions"] for r in rows} == {"0"}
    assert all(r["params"] == "1" and r["mean_jaccard_matched"] for r in rows)
    assert all(r["professor_accuracy_roster"] and r["headcount_within_bound"] for r in rows)
    assert {p.name for p in (project / "results").iterdir()} == {
        "encoder_sizes.csv", "experiments.csv", "experiments_folds.csv", "experiments_relinked.csv"}


def test_cli_passes_the_budgets_through(project):
    out = invoke(project, "--max-collisions", "0, 2,2")
    assert out.exit_code == 0, out.output
    rows = read(project / "results" / "experiments.csv")
    assert len(rows) == 20 and {r["max_collisions"] for r in rows} == {"0", "2"}
    for bad in ("", "-1", "1.5", "x"):
        out = invoke(project, "--max-collisions", bad)
        assert out.exit_code == 1 and "--max-collisions must be" in out.output


def test_final_run_is_loud_and_happens_once(project):
    out = invoke(project, "--final")  # not extracted, no checkpoint: refuses without spending the run
    assert out.exit_code == 1 and "FINAL RUN" in out.output
    final_csv = project / "results" / "experiments_final.csv"
    assert not final_csv.exists()

    fill_cache(project, SPLITS.final)
    out = invoke(project, "--final")
    assert out.exit_code == 0, out.output
    rows = read(final_csv)
    assert {(r["scored_split"], r["n_sessions_tuned"], r["n_sessions_scored"]) for r in rows} == {
        ("final", "12", "3")}
    assert not list((project / "results").glob("*_folds.csv"))  # folds belong to dev runs
    before = final_csv.read_bytes()
    out = invoke(project, "--final")
    assert out.exit_code == 1 and "already been scored" in out.output
    assert final_csv.read_bytes() == before


def grid_args(project: Path) -> dict:
    return {"sizes_csv": project / "results" / "encoder_sizes.csv",
            "out_csv": project / "results" / "out.csv", "params": WindowParams(),
            "cache_dir": project / "cache", "device": "cpu"}


def test_unavailable_encoder_is_skipped_in_dev_but_stops_the_final_run(project, caplog):
    def broken(name):
        raise RuntimeError("no checkpoint")
    args = grid_args(project)
    with caplog.at_level(logging.ERROR):
        rows = ex.run_grid(["res2net", "campplus"], SPLITS, ROSTER, load_encoder=broken, **args)
    assert {r["encoder"] for r in rows} == {"campplus"} and "SKIPPED res2net" in caplog.text
    with pytest.raises(RuntimeError, match="no encoder"):
        ex.run_grid(["res2net"], SPLITS, ROSTER, load_encoder=broken, **args)

    fill_cache(project, SPLITS.final)
    args["out_csv"] = project / "results" / "final.csv"
    with pytest.raises(RuntimeError, match="no checkpoint"):
        ex.run_grid(["campplus", "res2net"], SPLITS, ROSTER, load_encoder=broken, final=True, **args)
    assert not list((project / "results").glob("final.csv*"))


def test_missing_sizes_are_reported(project):
    (project / "results" / "encoder_sizes.csv").unlink()
    with pytest.raises(ValueError, match="measure_all"):
        ex.run_grid(["campplus"], SPLITS, ROSTER, load_encoder=None, **grid_args(project))


# --------------------------------------------------------------------------
# Re-linking arm
# --------------------------------------------------------------------------


def test_relinking_arm_changes_nothing_in_the_walk_and_reports_both():
    sessions, arms = make_sessions(noise=2.5), []
    thresholds = np.arange(0, 1.01, 0.05)
    plain = run(sessions, caps=[3.0, None], thresholds=thresholds)
    assert run(sessions, caps=[3.0, None], thresholds=thresholds, relink_rows=arms) == plain
    assert [a["relink_rule"] for a in arms] == ["best_quality", "most_merging"] * len(plain)
    assert all(b["n_merges"] >= a["n_merges"] for a, b in zip(arms[::2], arms[1::2]))
    for a, row in zip(arms, [r for r in plain for _ in range(2)], strict=True):
        for m in ex.RELINK_METRICS:
            assert a[f"{m}_linked"] == row[m]
        assert a["n_identities_relinked"] == a["n_identities_linked"] - a["n_merges"]
    assert any(a["n_merges"] for a in arms)  # or the test shows nothing


def test_relinking_runs_once_per_rule_after_the_walk_with_a_threshold_from_tuning(monkeypatch):
    sessions = make_sessions(noise=2.5)
    seen = []
    relinked = ex.relinked
    monkeypatch.setattr(ex, "relinked", lambda r, **k: seen.append(
        ({x.session_id for x in r.records}, k["threshold"])) or relinked(r, **k))
    arms = []
    run(sessions, caps=[3.0], relink_rows=arms)
    assert [s for s, _ in seen] == [TUNE | SCORED] * 4  # 2 cells x 2 rules, never mid-walk

    # Other voices in the scored sessions: both thresholds must stay the same.
    rng = np.random.default_rng(11)

    def scramble(s):
        if s.meta.session_id not in SCORED:
            return s
        x = rng.standard_normal(s.windows.embeddings.shape)
        x = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
        return replace(s, windows=replace(s.windows, embeddings=x))
    other = []
    run([scramble(s) for s in sessions], caps=[3.0], relink_rows=other)
    assert [(a["threshold"], a["relink_threshold"]) for a in arms] == [
        (a["threshold"], a["relink_threshold"]) for a in other]
    assert arms != other


def test_relinking_leaves_the_original_registry_alone():
    from voicereg.registry import Registry
    from voicereg.roles import LinkRun, SessionRecord, relinked

    registry, v = Registry(), np.eye(4)[0]
    registry.add(v, "A1", "A", "student"), registry.add(v, "B1", "B", "student")
    before = LinkRun(registry, tuple(SessionRecord(s, s[0], (), ()) for s in ("A1", "B1")))
    after = relinked(before, threshold=0.5)
    assert (len(before.registry), len(after.registry)) == (2, 1)
    assert [len(i.centroids) for i in before.registry] == [1, 1]


# --------------------------------------------------------------------------
# Intervals
# --------------------------------------------------------------------------


def test_every_cell_has_an_interval_around_its_mean_over_people():
    cells = {}
    rows = run(make_sessions(noise=2.5), caps=[3.0, None], scores=cells)
    assert len(cells) == len(rows) == 4
    for r in rows:
        people = cells[r["cohort_prior"], r["length_cap_s"], r["max_collisions"]]
        assert len(people) == 6
        assert np.mean(list(people.values())) == pytest.approx(r["mean_jaccard_all_people"])
        for suffix in ("", "_modules"):
            assert r[f"jaccard_lo{suffix}"] <= r["mean_jaccard_all_people"] <= r[f"jaccard_hi{suffix}"]


def test_grid_writes_paired_differences_but_no_single_person(project):
    for m in DEV:  # two more encoders with the same voices: their difference is exactly 0
        long, short = speak(m)
        for name in ("ecapa512", "ecapa1024"):
            for folder, params, s in (("", WindowParams(), long), ("windows_1s", WindowParams(1.0, 0.5), short)):
                save_cache(cache_path(project / "cache" / folder, name, m.session_id),
                           cache_key(name, params), s)
    args = grid_args(project)
    ex.run_grid(["ecapa512", "ecapa1024"], SPLITS, ROSTER, load_encoder=None, **args)
    paired = project / "results" / "out_paired.csv"
    rows = read(paired)
    assert len(rows) == 2 * (1 + 10) and {float(r["diff"]) for r in rows} == {0.0}
    assert {(r["n_folds"], float(r["diff_folds_min"]), float(r["diff_folds_max"])) for r in rows} == {("2", 0, 0)}
    assert all(r["verdict"].endswith("not established") for r in rows)
    for path in (paired, args["out_csv"]):
        assert not any(code in path.read_text() for code in ("P001", "S001"))

    # A later grid without a pair must not leave the old differences behind.
    ex.run_grid(["campplus"], SPLITS, ROSTER, load_encoder=None, **args)
    assert not paired.exists()


def test_cli_budget_defaults_follow_the_constant():
    import inspect

    from voicereg import cli
    from voicereg.evaluate import DEFAULT_MAX_COLLISIONS

    for command, as_text in ((cli.experiment, True), (cli.growth, False)):
        default = inspect.signature(command).parameters["max_collisions"].default.default
        assert default == (str(DEFAULT_MAX_COLLISIONS) if as_text else DEFAULT_MAX_COLLISIONS)
