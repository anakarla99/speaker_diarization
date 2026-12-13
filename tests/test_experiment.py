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
    Segment,
    SessionMeta,
    load_label_track,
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


def speak(meta: SessionMeta, noise: float = 0.5) -> tuple[SessionEmbeddings, SessionEmbeddings, list[Segment]]:
    """(3 s windows, 1 s windows, tags). The professor has two turns, each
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
    tags = [Segment(i * TURN * 1.5 + 1, (i + 1) * TURN * 1.5, p) for i, p in enumerate(turns)]
    return long, short, tags


def make_sessions(metas=DEV, noise: float = 0.5):
    sessions, truth = [], {}
    for m in metas:
        long, short, truth[m.session_id] = speak(m, noise)
        sessions.append(ex.encode(m, long, {1.0: short}))
    return sessions, truth


def run(sessions, truth, **kwargs):
    kwargs = {"tune_ids": TUNE, "scored_ids": SCORED, "thresholds": np.arange(0.2, 1.0, 0.1), **kwargs}
    return ex.run_cells("enc", sessions, ROSTER, truth, **kwargs)


# --------------------------------------------------------------------------
# No leak from the future
# --------------------------------------------------------------------------


def test_walk_is_chronological_whatever_order_sessions_arrive_in():
    sessions, truth = make_sessions()
    assert run(sessions[::-1], truth, caps=[3.0]) == run(sessions, truth, caps=[3.0])


def test_later_sessions_change_nothing_about_earlier_ones():
    sessions, truth = make_sessions()
    walk = ex.in_date_order(sessions)
    history = [SessionInput(s.meta.session_id, s.meta.module_id, s.centroids) for s in walk]
    names = [ex.name_voices(s, truth[s.meta.session_id]) for s in walk]
    ids = [h.session_id for h in history]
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
        x = ex.verification_trials(history, names, ids[:cut], use_cohort)
        y = ex.verification_trials(history[:cut] + future, names, ids[:cut], use_cohort)
        z = ex.verification_trials(history[:cut], names[:cut], ids[:cut], use_cohort)
        np.testing.assert_array_equal(x.scores, y.scores)
        np.testing.assert_array_equal(x.scores, z.scores)


def test_experiments_never_relink(monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError("re-linking rewrites the past")
    monkeypatch.setattr("voicereg.roles.relink_history", forbidden)
    run(*make_sessions(), caps=[None])


def test_first_session_has_nobody_to_be_compared_with():
    c = Centroid(np.eye(4)[0], 1, 1.0, "A1")
    trials = ex.verification_trials([SessionInput("A1", "A", (c, c))], [("P001", "S001")], {"A1"}, False)
    assert trials.scores.size == 0


def test_a_session_cannot_tune_and_be_scored():
    sessions, truth = make_sessions()
    with pytest.raises(ValueError, match="cannot both"):
        run(sessions, truth, tune_ids=TUNE | SCORED)


def test_unplanned_sessions_are_refused():
    sessions, truth = make_sessions(METAS)  # the final split slipped in
    with pytest.raises(ValueError, match="exactly"):
        run(sessions, truth)


# --------------------------------------------------------------------------
# Cells
# --------------------------------------------------------------------------


def test_grid_has_one_row_per_cell_and_clean_voices_score_perfectly():
    rows = run(*make_sessions(noise=0.1))
    assert [(r["length_cap_s"], r["cohort_prior"]) for r in rows] == [
        (c, p) for c in ("1", "3", "10", "30", "full") for p in ("off", "on")]
    for r in rows:
        assert r["eer"] == 0 and r["people_found_rate"] == 1
        assert r["collision_rate_tagged"] == 0
        assert r["role_accuracy"] == 1 and r["n_roles_judged"] == 3
        assert r["n_sessions_scored"] == 3 and r["n_voices_judged"] == 9
    full = rows[-2]
    assert full["accuracy"] == full["precision"] == full["recall"] == 1.0


def test_without_tags_only_the_roster_metrics_are_filled():
    sessions, _ = make_sessions()
    for r in run(sessions, {}, caps=[None]):
        assert np.isnan(r["eer"]) and np.isnan(r["eer_low"])
        assert r["accuracy"] is r["precision"] is r["recall"] is r["people_found_rate"] is None
        assert r["mean_jaccard_all_people"] > 0.5


def test_cohort_prior_restricts_the_people_compared():
    def voice(i, sid):
        return Centroid(np.eye(4)[i], 1, 1.0, sid)
    history = [SessionInput("A1", "A", (voice(0, "A1"), voice(1, "A1"))),
               SessionInput("B1", "B", (voice(2, "B1"),)),
               SessionInput("A2", "A", (voice(0, "A2"),))]
    names = [("S001", "S002"), ("S003",), ("S001",)]
    def compared(use_cohort, sid):
        return ex.verification_trials(history, names, {sid}, use_cohort).claimed.tolist()
    assert compared(False, "A2") == ["S001", "S002", "S003"]
    assert compared(True, "A2") == ["S001", "S002"]
    assert compared(True, "B1") == ["S001", "S002"]  # a new module has no cohort yet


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
    (session, *_), _ = make_sessions()
    assert ex.capped_centroids(session, None) is session.centroids
    for cap, n in ((1.0, 1), (3.0, 1), (10.0, 5)):
        capped = ex.capped_centroids(session, cap)
        assert [c.n_windows for c in capped] == [n] * 3
        assert [c.total_seconds for c in capped] == [c.total_seconds for c in session.centroids]
        assert all(abs(np.linalg.norm(c.vector) - 1) < 1e-6 for c in capped)


def test_one_second_cap_uses_a_short_window_inside_the_long_one():
    (session, *_), _ = make_sessions()
    c = ex.capped_centroids(session, 1.0)[0]
    s, w = session.short[1.0], session.windows
    i = int(np.argmax(s.embeddings @ c.vector))
    (row,) = ex.select_windows(session.labels == 0, w.starts, w.ends, 3.0)
    assert w.starts[row] + 1 == s.starts[i] and s.ends[i] == w.ends[row] - 1


# --------------------------------------------------------------------------
# Truth
# --------------------------------------------------------------------------


def test_voices_are_named_by_time():
    (session, *_), truth = make_sessions()
    assert ex.name_voices(session, truth["A1"]) == ("P001", "S001", "S002")
    assert ex.name_voices(session, []) == (None, None, None)
    assert ex.name_voices(session, [Segment(0, 2.9, "P001")])[0] is None  # too little tagged
    torn = [Segment(2, 7, "P001"), Segment(7, 12, "S001")]
    assert ex.name_voices(session, torn)[0] is None  # nobody has more than half


def test_label_track(tmp_path):
    p = tmp_path / "A1.txt"
    p.write_text("0.0\t4.5\tP001\n\\\t100\t200\n5,25\t9,5\t S001 \n\n", encoding="utf-8")
    assert load_label_track(p) == [Segment(0, 4.5, "P001"), Segment(5.25, 9.5, "S001")]
    for bad in ("1.0\t1.0\tS001", "0\t1", "x\t1\tS001"):
        p.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError, match="line 1"):
            load_label_track(p)
    p.write_text("0\t1\tJane Doe", encoding="utf-8")
    with pytest.raises(ValueError) as err:
        load_label_track(p)
    assert "Jane" not in str(err.value)


def test_tagging_somebody_outside_the_roster_is_an_error(tmp_path):
    (tmp_path / "A1.txt").write_text("0\t9\tS003", encoding="utf-8")
    with pytest.raises(ValueError, match="not on the roster"):
        ex.load_truth(tmp_path, METAS, ROSTER)


# --------------------------------------------------------------------------
# EER and decisions
# --------------------------------------------------------------------------


def test_equal_error_rate():
    def eer(genuine, impostor):
        scores = np.array([*genuine, *impostor], dtype=float)
        return ex.equal_error_rate(scores, np.arange(len(scores)) < len(genuine))
    assert eer([0.8, 0.9], [0.1, 0.2]) == 0
    assert eer([0.1, 0.2], [0.8, 0.9]) == 1
    assert eer([0.3, 0.6, 0.8, 0.9], [0.1, 0.2, 0.4, 0.7]) == pytest.approx(0.25)
    assert eer([0.5] * 5, [0.5] * 3) == pytest.approx(0.5)
    assert np.isnan(eer([0.5], []))


def test_eer_matches_the_theory_for_two_normals():
    from scipy.stats import norm
    rng = np.random.default_rng(0)
    scores = np.concatenate([rng.normal(2, 1, 40_000), rng.normal(0, 1, 40_000)])
    assert ex.equal_error_rate(scores, np.arange(80_000) < 40_000) == pytest.approx(norm.cdf(-1), abs=0.004)


def test_eer_interval_contains_the_estimate():
    sessions, truth = make_sessions(noise=1.6)
    (r, _) = run(sessions, truth, caps=[1.0])
    assert 0 < r["eer"] < 1 and r["eer_low"] <= r["eer"] <= r["eer_high"]


def test_decisions_are_judged_by_what_was_known_then():
    from voicereg.registry import Registry
    from voicereg.roles import LinkRun, SessionRecord

    def record(sid, *codes):
        return SessionRecord(sid, "A", (), codes)
    records = (record("A1", "U001", "U002"), record("A2", "U001", "U002", "U003", "U004"),
               record("A3", "U003", "U005"))
    names = [("P001", "S001"), ("P001", "P001", "S001", "S002"), ("S001", None)]
    m = ex.decision_metrics(LinkRun(Registry(), records), names, {"A2"})
    # right link, wrong link, missed S001, S002 rightly new
    assert m["n_voices_judged"] == 4 and m["accuracy"] == 0.5
    assert m["precision"] == 0.5 and m["recall"] == pytest.approx(1 / 3)
    assert m["collision_rate_tagged"] == 0.25  # U002
    assert m["fragmentation_rate_tagged"] == pytest.approx(2 / 3)  # P001, S001


# --------------------------------------------------------------------------
# Without any tags
# --------------------------------------------------------------------------


def test_role_and_headcount_columns_need_no_tags():
    sessions, _ = make_sessions()
    rows = run(sessions, {}, caps=[3.0, None])
    assert len(rows) == 4
    for r in rows:
        assert r["role_accuracy"] is None and r["people_found_rate"] is None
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
    sessions, _ = make_sessions([m for m in DEV if m.module_id == "A"])
    history = [SessionInput(s.meta.session_id, "A", s.centroids) for s in ex.in_date_order(sessions)]
    m = ex.label_free_metrics(link_sessions(history, threshold=0.6, relink=False), alone, {"A4"})
    assert m["professor_accuracy_roster"] is None and m["professor_modules_verifiable"] == 0


# --------------------------------------------------------------------------
# Grid and CLI
# --------------------------------------------------------------------------


@pytest.fixture
def project(tmp_path):
    """A complete project whose final split is NOT extracted."""
    audio, labels, results = (tmp_path / d for d in ("audio", "labels", "results"))
    for d in (audio, labels, results):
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
        "results_dir": str(results), "labels_dir": str(labels),
    }))
    with (results / "encoder_sizes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, ["name", *ex.SIZE_COLUMNS])
        w.writeheader()
        w.writerows({"name": n, **dict.fromkeys(ex.SIZE_COLUMNS, 1)} for n in SPECS)
    fill_cache(tmp_path, DEV)
    return tmp_path


def fill_cache(project: Path, metas) -> None:
    for m in metas:
        long, short, tags = speak(m)
        for folder, params, s in (("", WindowParams(), long), ("windows_1s", WindowParams(1.0, 0.5), short)):
            save_cache(cache_path(project / "cache" / folder, "campplus", m.session_id),
                       cache_key("campplus", params), s)
        (project / "labels" / f"{m.session_id}.txt").write_text(
            "".join(f"{t.start_s}\t{t.end_s}\t{t.person}\n" for t in tags))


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
    assert all(r["params"] == "1" and r["eer"] for r in rows)
    assert all(r["professor_accuracy_roster"] and r["headcount_within_bound"] for r in rows)
    assert {p.name for p in (project / "results").iterdir()} == {"encoder_sizes.csv", "experiments.csv"}


def test_final_run_is_loud_and_happens_once(project):
    out = invoke(project, "--final")  # nothing tagged yet: refuses without spending the run
    assert out.exit_code == 1 and "FINAL RUN" in out.output and "label track" in out.output
    final_csv = project / "results" / "experiments_final.csv"
    assert not final_csv.exists()

    fill_cache(project, SPLITS.final)
    out = invoke(project, "--final")
    assert out.exit_code == 0, out.output
    rows = read(final_csv)
    assert {(r["scored_split"], r["n_sessions_tuned"], r["n_sessions_scored"]) for r in rows} == {
        ("final", "12", "3")}
    before = final_csv.read_bytes()
    out = invoke(project, "--final")
    assert out.exit_code == 1 and "already been scored" in out.output
    assert final_csv.read_bytes() == before


def grid_args(project: Path) -> dict:
    return {"labels_dir": project / "labels", "sizes_csv": project / "results" / "encoder_sizes.csv",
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


def test_missing_tags_and_sizes_are_reported(project, caplog):
    (project / "labels" / "A1.txt").unlink()
    with caplog.at_level(logging.WARNING):
        ex.run_grid(["campplus"], SPLITS, ROSTER, load_encoder=None, **grid_args(project))
    assert "NO LABEL TRACK" in caplog.text and "(A1)" in caplog.text
    (project / "results" / "encoder_sizes.csv").unlink()
    with pytest.raises(ValueError, match="measure_all"):
        ex.run_grid(["campplus"], SPLITS, ROSTER, load_encoder=None, **grid_args(project))
