"""Rolling-origin cross-validation of the threshold.

For origin k, tune on the first k sessions of each module and score the next
one, for k = 2, 3, ... Windows only ever expand. Plain k-fold is invalid
here, for the reason make_splits() gives: it would tune on a module's later
sessions and score its earlier ones. The final split is never passed in.

A module with no session left to score still tunes. So the last folds may
score fewer modules than the first ones; `n_sessions_scored` says how many.

WHAT VARIES between folds, in two columns:
  mean_jaccard_all_people  the fold's own walk: its k sessions per module and
                           the scored one, as in the grid. The threshold
                           varies, but so do the sessions and their NUMBER,
                           which moves Jaccard even at a fixed threshold.
  jaccard_fixed_sessions   the same threshold on the same sessions in every
                           fold: all the non-final ones. Only the threshold
                           varies. It is a sensitivity, not a held-out score:
                           those sessions include the ones tuned on.

The bootstrap (intervals.py) is the opposite: threshold and sessions fixed,
people redrawn. Neither contains the other. Folds share most of their tuning
sessions, so their spread is a range, not a standard error.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np

from voicereg.evaluate import (
    choose_threshold,
    evaluate_by_attendance,
    quiet_linking,
    threshold_sweep,
)
from voicereg.ingest import Roster, SessionMeta
from voicereg.roles import SessionInput, link_sessions

log = logging.getLogger(__name__)

MIN_ORIGIN = 2
OWN, FIXED = "mean_jaccard_all_people", "jaccard_fixed_sessions"


@dataclass(frozen=True)
class Fold:
    origin: int  # k: sessions per module tuned on, at most
    tune_ids: frozenset[str]
    scored_ids: frozenset[str]


def rolling_origins(sessions: Iterable[SessionMeta], min_origin: int = MIN_ORIGIN) -> list[Fold]:
    """One fold per origin. Pass the non-final sessions only."""
    by_module: dict[str, list[SessionMeta]] = defaultdict(list)
    for s in sessions:
        by_module[s.module_id].append(s)
    ordered = [sorted(m, key=lambda s: (s.date, s.session_id)) for m in by_module.values()]
    return [Fold(k, frozenset(s.session_id for m in ordered for s in m[:k]),
                 frozenset(m[k].session_id for m in ordered if len(m) > k))
            for k in range(min_origin, max(map(len, ordered), default=0))]


def run_folds(history: Sequence[SessionInput], roster: Roster, folds: Sequence[Fold],
              thresholds: Sequence[float], *, use_cohort: bool,
              max_collisions: int) -> list[dict[str, object]]:
    """Tune and score every fold. `history` holds all the non-final sessions
    in date order. A fold whose budget no threshold meets is logged and left out."""
    def quality(sessions: Sequence[SessionInput], threshold: float) -> float:
        with quiet_linking():
            run = link_sessions(sessions, threshold=threshold, use_cohort=use_cohort, relink=False,
                                professor_counts=roster.professor_counts())
        return evaluate_by_attendance(run.registry, roster,
                                      [s.session_id for s in sessions]).mean_jaccard_all_people

    rows: list[dict[str, object]] = []
    fixed: dict[float, float] = {}
    for fold in folds:
        tuning = [s for s in history if s.session_id in fold.tune_ids]
        points = threshold_sweep(tuning, roster, thresholds, use_cohort=use_cohort)
        try:
            threshold = choose_threshold(points, max_collisions=max_collisions)
        except ValueError as exc:
            log.warning("SKIPPED fold %d, max_collisions=%d: %s", fold.origin, max_collisions, exc)
            continue
        if threshold not in fixed:
            fixed[threshold] = quality(history, threshold)
        walk = [s for s in history if s.session_id in fold.tune_ids | fold.scored_ids]
        rows.append({"origin": fold.origin, "threshold": threshold,
                     OWN: quality(walk, threshold), FIXED: fixed[threshold],
                     "n_sessions_tuned": len(fold.tune_ids),
                     "n_sessions_scored": len(fold.scored_ids)})
    return rows


def _range(name: str, values: Sequence[float]) -> dict[str, float | None]:
    if not len(values):
        return {f"{name}_min": None, f"{name}_max": None, f"{name}_sd": None}
    return {f"{name}_min": float(min(values)), f"{name}_max": float(max(values)),
            f"{name}_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None}


def spread(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Spread over the folds of one cell, as columns."""
    return {"n_folds": len(rows),
            **_range("threshold_folds", [r["threshold"] for r in rows]),
            **_range("jaccard_folds", [r[OWN] for r in rows]),
            **_range("jaccard_folds_fixed", [r[FIXED] for r in rows])}


def paired_spread(rows: Sequence[Mapping[str, object]], a: str, b: str, budget: int,
                  cohort: str = "all", cap: str = "all") -> dict[str, object]:
    """Spread over folds of b - a, averaged over the settings both encoders have.

    `rows` are fold rows of any encoders, with their cell columns.
    """
    cells: dict[tuple, dict[str, Mapping[str, object]]] = defaultdict(dict)
    for r in rows:
        if (r["max_collisions"] == budget and cohort in ("all", r["cohort_prior"])
                and cap in ("all", r["length_cap_s"])):
            cells[r["origin"], r["cohort_prior"], r["length_cap_s"]][r["encoder"]] = r
    by_fold: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for (origin, *_), both in cells.items():
        if a in both and b in both:
            by_fold[origin].append((both[b][OWN] - both[a][OWN], both[b][FIXED] - both[a][FIXED]))
    means = np.array([np.mean(by_fold[k], axis=0) for k in sorted(by_fold)]).reshape(-1, 2)
    return {"n_folds": len(means), "n_folds_positive": int((means[:, 0] > 0).sum()),
            **_range("diff_folds", means[:, 0]), **_range("diff_folds_fixed", means[:, 1])}
