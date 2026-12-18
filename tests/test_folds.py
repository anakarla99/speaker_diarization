"""Rolling-origin folds: synthetic voices, no audio and no encoder."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pytest

import voicereg.experiment as ex
import voicereg.folds as fd
from test_experiment import DEV, ROSTER, SCORED, SPLITS, TUNE, make_sessions
from voicereg.evaluate import choose_threshold, evaluate_by_attendance, threshold_sweep
from voicereg.ingest import SessionMeta
from voicereg.roles import SessionInput, link_sessions

THRESHOLDS = np.arange(0, 1, 0.1)


def meta(module: str, i: int) -> SessionMeta:
    return SessionMeta(f"{module}{i}", module, dt.date(2026, 9, i), Path("x.wav"))


def history(noise: float = 2.5) -> list[SessionInput]:
    return [SessionInput(s.meta.session_id, s.meta.module_id, s.centroids)
            for s in ex.in_date_order(make_sessions(noise=noise))]


def test_windows_expand_and_the_scored_session_is_always_the_next_one():
    sessions = [meta(m, i) for m, n in (("A", 6), ("B", 4)) for i in range(n, 0, -1)]
    folds = fd.rolling_origins(sessions)
    assert [f.origin for f in folds] == [2, 3, 4, 5]
    assert folds[0].tune_ids == {"A1", "A2", "B1", "B2"} and folds[0].scored_ids == {"A3", "B3"}
    # B has run out: it still tunes, and is not scored.
    assert folds[3].tune_ids == {"A1", "A2", "A3", "A4", "A5", "B1", "B2", "B3", "B4"}
    assert folds[3].scored_ids == {"A6"}
    for a, b in zip(folds, folds[1:]):
        assert a.tune_ids < b.tune_ids and a.scored_ids <= b.tune_ids
    assert not any(f.tune_ids & f.scored_ids for f in folds)
    assert fd.rolling_origins([meta("A", 1), meta("A", 2)]) == []


def test_a_fold_matches_a_separate_computation():
    walk, (fold, _) = history(), fd.rolling_origins(DEV)
    (row, _) = fd.run_folds(walk, ROSTER, fd.rolling_origins(DEV), THRESHOLDS,
                            use_cohort=False, max_collisions=1)
    tuning = [h for h in walk if h.session_id in fold.tune_ids]
    threshold = choose_threshold(threshold_sweep(tuning, ROSTER, THRESHOLDS, use_cohort=False), 1)
    assert row["threshold"] == threshold
    for column, ids in ((fd.OWN, fold.tune_ids | fold.scored_ids), (fd.FIXED, TUNE | SCORED)):
        part = [h for h in walk if h.session_id in ids]
        run = link_sessions(part, threshold=threshold, use_cohort=False, relink=False,
                            professor_counts=ROSTER.professor_counts())
        assert row[column] == evaluate_by_attendance(run.registry, ROSTER, ids).mean_jaccard_all_people


def test_a_fold_never_sees_sessions_after_the_scored_one():
    walk, folds = history(), fd.rolling_origins(DEV)[:1]
    seen = folds[0].tune_ids | folds[0].scored_ids
    rng = np.random.default_rng(5)
    noise = [h if h.session_id in seen else SessionInput(h.session_id, h.module_id, tuple(
        type(c)((v := rng.standard_normal(len(c.vector))) / np.linalg.norm(v), c.n_windows,
                c.total_seconds, c.session_id) for c in h.centroids)) for h in walk]
    a, b = (fd.run_folds(w, ROSTER, folds, THRESHOLDS, use_cohort=True, max_collisions=1)[0]
            for w in (walk, noise))
    assert {k: v for k, v in a.items() if k != fd.FIXED} == {k: v for k, v in b.items() if k != fd.FIXED}


def test_equal_thresholds_leave_no_spread_on_the_fixed_sessions():
    rows = fd.run_folds(history(), ROSTER, fd.rolling_origins(DEV), [0.6], use_cohort=True,
                        max_collisions=99)
    s = fd.spread(rows)
    assert s["n_folds"] == 2 and s["threshold_folds_sd"] == s["jaccard_folds_fixed_sd"] == 0
    assert fd.spread([])["jaccard_folds_min"] is None


def test_paired_spread_averages_settings_within_a_fold():
    def row(encoder, origin, cap, value):
        return {"encoder": encoder, "origin": origin, "cohort_prior": "on", "length_cap_s": cap,
                "max_collisions": 1, fd.OWN: value, fd.FIXED: 0.5}
    rows = [row("x", 2, "1", 0.1), row("y", 2, "1", 0.3), row("x", 2, "3", 0.1), row("y", 2, "3", 0.1),
            row("x", 3, "1", 0.5), row("y", 3, "1", 0.4),
            row("x", 3, "3", 0.9)]  # y has no such cell: left out
    s = fd.paired_spread(rows, "x", "y", 1)
    assert (s["diff_folds_min"], s["diff_folds_max"]) == pytest.approx((-0.1, 0.1))
    assert s["n_folds"] == 2 and s["n_folds_positive"] == 1 and s["diff_folds_fixed_max"] == 0
    assert fd.paired_spread(rows, "x", "y", 1, cap="1")["diff_folds_max"] == pytest.approx(0.2)


def test_the_grid_never_puts_a_final_session_in_a_fold(monkeypatch):
    final = {m.session_id for m in SPLITS.final}
    for fold in fd.rolling_origins(DEV):
        assert not final & (fold.tune_ids | fold.scored_ids)
    rows = []
    cells = ex.run_cells("enc", make_sessions(), ROSTER, tune_ids=TUNE, scored_ids=SCORED, caps=[None],
                         thresholds=THRESHOLDS, folds=fd.rolling_origins(DEV), fold_rows=rows)
    assert len(rows) == 2 * len(cells) == 4 and {c["n_folds"] for c in cells} == {2}
