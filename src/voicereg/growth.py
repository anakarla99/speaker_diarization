"""Before and after adding modules, asked as two separate questions.

The headline linking quality of a larger dataset cannot be compared with the
old one. It is a mean over other people, and new modules change every
attendance signature, so the same linking would score differently. Hence:

(a) DOES MORE DATA HELP THE PEOPLE ALREADY THERE? This module. The scored
    set is held fixed: the BEFORE dataset's non-final sessions and the people
    of its roster. Every walk starts from an empty registry, in date order:

      before                the before sessions only, tuned on their bootstrap
      after                 the after sessions, a superset, tuned on THEIR
                            bootstrap: the system as it would be run
      after_same_threshold  the after sessions at the before walk's threshold:
                            what the extra sessions do to the registry alone

    Each walk is scored through Registry.scoring_view() of the before
    sessions, against the BEFORE roster: the same people, on the same
    sessions, by the same rule. Differences are paired by person and
    resampled exactly as the encoder contrasts are (intervals.py).

(b) HOW DOES THE SYSTEM DO ON THE LARGER POPULATION? Not here: it is the
    ordinary grid on the after dataset (`voicereg experiment`), all modules
    and all people. It is a new headline that replaces the old one, never a
    difference from it.

check_nested() refuses a pair of datasets for which (a) would not hold the
scored set fixed: before's sessions must keep their split in after, before's
modules their roster, and the tuning rule (cover_test_exclude) must not
change along with the data.

WHAT (a) DOES NOT SEE. Collisions that join an old person to somebody heard
only in the new modules are invisible in the before sessions; (b) counts
them. Nothing here is per person on disk: scores stay in memory and only
means over groups are written.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Collection, Mapping, Sequence

import numpy as np

from voicereg.encoders import SpeakerEncoder
from voicereg.evaluate import (
    DEFAULT_MAX_COLLISIONS,
    DEFAULT_THRESHOLDS,
    choose_threshold,
    evaluate_by_attendance,
    quiet_linking,
    roster_discriminability,
    threshold_sweep,
    true_signatures,
    uncovered_pair_counts,
)
from voicereg.experiment import (
    LENGTH_CAPS,
    EncodedSession,
    capped_centroids,
    encode_sessions,
    in_date_order,
    registry_metrics,
    write_rows,
)
from voicereg.extract import WindowParams
from voicereg.ingest import Roster, Splits
from voicereg.intervals import RESAMPLED, PersonScores, Resampling, make_resampling, paired_difference
from voicereg.roles import LinkRun, SessionInput, link_sessions

log = logging.getLogger(__name__)

ARMS = ("before", "after", "after_same_threshold")
CONTRASTS = (
    ("before", "after", "new modules join the walk; each walk tuned on its own bootstrap"),
    ("before", "after_same_threshold", "new modules join the walk; threshold held at before's"),
)
METRICS = ("mean_jaccard_all_people", "identities_per_person", "fragmentation_rate_roster",
           "n_identities", "n_collisions_suspected", "n_collisions_detected")
ALL = "all"


@dataclass(frozen=True)
class Dataset:
    """One side of the comparison: its splits and its roster."""

    splits: Splits
    roster: Roster

    @property
    def tune_ids(self) -> set[str]:
        return {m.session_id for m in self.splits.bootstrap}

    @property
    def walk_ids(self) -> set[str]:
        """The non-final sessions: tuned on, then scored. Never the final ones."""
        return {m.session_id for m in (*self.splits.bootstrap, *self.splits.validation)}


def check_nested(before: Dataset, after: Dataset) -> None:
    """Raise ValueError unless (a) can hold the scored set fixed."""
    problems = []
    for part in ("bootstrap", "validation", "final"):
        b = {m.session_id for m in getattr(before.splits, part)}
        a = {m.session_id for m in getattr(after.splits, part)}
        if not b <= a:
            problems.append(f"{len(b - a)} {part} session(s) of before are not {part} in after")
    for module_id, entry in before.roster.modules.items():
        if after.roster.modules.get(module_id) != entry:
            problems.append(f"module {module_id} has another roster after")
    if before.roster.cover_test_exclude != after.roster.cover_test_exclude:
        problems.append("cover_test_exclude differs, so the tuning rule would change with the data")
    if not after.walk_ids - before.walk_ids:
        problems.append("after adds no sessions to the walk")
    if problems:
        raise ValueError("before and after are not nested:\n  - " + "\n  - ".join(problems))


# --------------------------------------------------------------------------
# Walks and their scores on the fixed set
# --------------------------------------------------------------------------


def walk(history: Sequence[SessionInput], roster: Roster, threshold: float,
         use_cohort: bool) -> LinkRun:
    with quiet_linking():
        return link_sessions(history, threshold=threshold, use_cohort=use_cohort, relink=False,
                             professor_counts=roster.professor_counts())


def tuned_threshold(history: Sequence[SessionInput], tune_ids: Collection[str], roster: Roster,
                    thresholds: Sequence[float], use_cohort: bool, budget: int) -> float:
    """As in the grid: the sweep sees the tuning sessions only."""
    tuning = [h for h in history if h.session_id in tune_ids]
    points = threshold_sweep(tuning, roster, thresholds, use_cohort=use_cohort)
    return choose_threshold(points, max_collisions=budget)


def score_on(run: LinkRun, roster: Roster,
             session_ids: Collection[str]) -> tuple[dict[str, object], PersonScores]:
    """The run judged on `session_ids` alone, against `roster`."""
    view = run.registry.scoring_view({s: roster.session_modules[s] for s in session_ids})
    scores = evaluate_by_attendance(view, roster, session_ids).person_scores
    return registry_metrics(view, roster, session_ids), scores


def growth_cells(encoder: str, sessions: Sequence[EncodedSession], before: Dataset, after: Dataset,
                 *, caps: Sequence[float | None] = LENGTH_CAPS,
                 thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
                 budget: int = DEFAULT_MAX_COLLISIONS,
                 scores: dict[tuple[str, str], dict[str, PersonScores]] | None = None
                 ) -> list[dict[str, object]]:
    """One row per (cohort, cap): the three arms side by side, on before's set.

    `sessions` are after's non-final sessions. `scores`, if given, gets each
    arm's person scores under the key (cohort, cap).
    """
    fixed = before.walk_ids
    if {s.meta.session_id for s in sessions} != after.walk_ids:
        raise ValueError("pass exactly the after dataset's non-final sessions")
    ordered = in_date_order(sessions)
    rows = []
    for cap in caps:
        history = [SessionInput(s.meta.session_id, s.meta.module_id, capped_centroids(s, cap))
                   for s in ordered]
        history_before = [h for h in history if h.session_id in fixed]
        for use_cohort in (False, True):
            key = ("on" if use_cohort else "off", "full" if cap is None else f"{cap:g}")
            t_before = tuned_threshold(history_before, before.tune_ids, before.roster, thresholds,
                                       use_cohort, budget)
            t_after = tuned_threshold(history, after.tune_ids, after.roster, thresholds,
                                      use_cohort, budget)
            runs = {
                "before": (t_before, walk(history_before, before.roster, t_before, use_cohort)),
                "after": (t_after, walk(history, after.roster, t_after, use_cohort)),
                "after_same_threshold": (t_before, walk(history, after.roster, t_before, use_cohort)),
            }
            row: dict[str, object] = {"encoder": encoder, "cohort_prior": key[0],
                                      "length_cap_s": key[1], "max_collisions": budget}
            for arm, (threshold, run) in runs.items():
                metrics, of_people = score_on(run, before.roster, fixed)
                row[f"threshold_{arm}"] = threshold
                row.update({f"{m}_{arm}": metrics[m] for m in METRICS})
                if scores is not None:
                    scores.setdefault(key, {})[arm] = of_people
            row["n_sessions_scored"] = len(fixed)
            row["n_sessions_walked_after"] = len(after.walk_ids)
            rows.append(row)
    return rows


# --------------------------------------------------------------------------
# Paired differences, groups, covering-test power
# --------------------------------------------------------------------------


def growth_differences(scores: Mapping[str, Mapping[tuple[str, str], Mapping[str, PersonScores]]],
                       resampling: Resampling, budget: int) -> list[dict[str, object]]:
    """after - before, paired by person: per encoder over its settings, then
    each setting alone, then every encoder and setting together."""
    def matrix(cells: Sequence[Mapping[str, PersonScores]], arm: str) -> np.ndarray:
        return np.array([resampling.vector(c[arm]) for c in cells])

    blocks: list[tuple[str, str, str, list[Mapping[str, PersonScores]]]] = []
    for encoder, by_key in scores.items():
        blocks.append((encoder, ALL, ALL, list(by_key.values())))
        blocks += [(encoder, cohort, cap, [cell]) for (cohort, cap), cell in by_key.items()]
    pooled = [cell for by_key in scores.values() for cell in by_key.values()]
    if len(scores) > 1:
        blocks.append((ALL, ALL, ALL, pooled))

    rows = []
    for a, b, contrast in CONTRASTS:
        for encoder, cohort, cap, cells in blocks:
            for by in RESAMPLED:
                rows.append({
                    "encoder": encoder, "arm_a": a, "arm_b": b, "contrast": contrast,
                    "cohort_prior": cohort, "length_cap_s": cap, "max_collisions": budget,
                    "n_settings": len(cells), "resampled": by,
                    **paired_difference(matrix(cells, a), matrix(cells, b), resampling, by),
                })
    return rows


def bridging_people(before: Dataset, after: Dataset) -> set[str]:
    """People of before's roster who also attend a module that only after has."""
    new = set(after.roster.modules) - set(before.roster.modules)
    return {p for p in true_signatures(before.roster, before.walk_ids)
            if any(p in after.roster.people_in(m) for m in new)}


def group_means(scores: Mapping[str, Mapping[tuple[str, str], Mapping[str, PersonScores]]],
                groups: Mapping[str, Collection[str]]) -> list[dict[str, object]]:
    """Mean linking quality of each group, per arm. Descriptive: no interval.
    Means over groups only; nobody's own score is written."""
    rows = []
    every = {ALL: [c for by_key in scores.values() for c in by_key.values()]} if len(scores) > 1 else {}
    for encoder, cells in {**{e: list(k.values()) for e, k in scores.items()}, **every}.items():
        for group, people in groups.items():
            means = {arm: float(np.mean([[c[arm][p] for p in people] for c in cells])) for arm in ARMS}
            rows.append({"encoder": encoder, "group": group, "n_people": len(people),
                         "n_settings": len(cells),
                         **{f"mean_jaccard_all_people_{arm}": v for arm, v in means.items()},
                         **{f"diff_{b}": means[b] - means["before"] for b in ARMS[1:]}})
    return rows


def covering_power(question: str, dataset: Dataset) -> dict[str, object]:
    """How many merges of two people the roster can reveal on the walk's
    sessions: proven (nobody excluded) and suspected (cover_test_exclude out)."""
    roster, ids = dataset.roster, dataset.walk_ids
    truth = true_signatures(roster, ids)
    row: dict[str, object] = {
        "question": question, "n_modules": len({roster.session_modules[s] for s in ids}),
        "n_sessions": len(ids), "n_people": len(truth),
        "n_unique_signatures": roster_discriminability(roster, ids).n_unique,
        "cover_test_exclude": " ".join(sorted(roster.cover_test_exclude)),
    }
    for who, keep in (("all", lambda p: True), ("students", lambda p: p.startswith("S"))):
        people = {p: s for p, s in truth.items() if keep(p)}
        proven, pairs = uncovered_pair_counts(people)
        suspected, pairs_left = uncovered_pair_counts(
            {p: s for p, s in people.items() if p not in roster.cover_test_exclude})
        row.update({f"pairs_{who}": pairs, f"proven_revealable_{who}": proven,
                    f"pairs_{who}_without_excluded": pairs_left,
                    f"suspected_revealable_{who}": suspected})
    return row


# --------------------------------------------------------------------------
# The whole comparison
# --------------------------------------------------------------------------


def run_growth(encoders: Sequence[str], before: Dataset, after: Dataset, *, out_csv: Path,
               params: WindowParams, cache_dir: Path, device: str,
               load_encoder: Callable[[str], SpeakerEncoder],
               caps: Sequence[float | None] = LENGTH_CAPS,
               thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
               budget: int = DEFAULT_MAX_COLLISIONS) -> list[dict[str, object]]:
    """Question (a) for every encoder. Writes `out_csv` (one row per cell),
    and next to it <stem>_paired.csv, <stem>_groups.csv and <stem>_power.csv.
    The final split of either dataset is neither extracted nor scored."""
    check_nested(before, after)
    metas = [*after.splits.bootstrap, *after.splits.validation]
    resampling = make_resampling(before.roster, before.walk_ids)  # the draws of before's grid
    scores: dict[str, dict[tuple[str, str], dict[str, PersonScores]]] = {}
    rows: list[dict[str, object]] = []
    out_csv = Path(out_csv)
    partial = out_csv.with_name(out_csv.name + ".partial")
    for name in encoders:
        try:
            sessions = encode_sessions(metas, name, lambda: load_encoder(name), params, cache_dir,
                                       device, caps)
        except Exception as exc:  # an unavailable encoder must not cost the others
            log.error("SKIPPED %s, no rows for it: %s", name, exc)
            continue
        rows += growth_cells(name, sessions, before, after, caps=caps, thresholds=thresholds,
                             budget=budget, scores=scores.setdefault(name, {}))
        write_rows(partial, rows)
        log.info("%s: done", name)
    if not rows:
        raise RuntimeError("no encoder could be run; nothing written")
    partial.replace(out_csv)

    bridging = bridging_people(before, after)
    everyone = set(resampling.people)
    extra = {
        "paired": growth_differences(scores, resampling, budget),
        "groups": group_means(scores, {
            "everyone": sorted(everyone),
            "also_in_new_modules": sorted(bridging),
            "only_in_old_modules": sorted(everyone - bridging),
        }),
        "power": [covering_power("a: before's sessions and people, both arms", before),
                  covering_power("b: after's sessions and people", after)],
    }
    for suffix, extra_rows in extra.items():
        write_rows(out_csv.with_name(f"{out_csv.stem}_{suffix}.csv"), extra_rows)
    for r in extra["paired"]:
        if r["encoder"] == ALL or r["length_cap_s"] == ALL and r["resampled"] == RESAMPLED[0]:
            log.info("%s, %s -> %s, resampling %s: %+.3f [%+.3f, %+.3f] %s", r["encoder"],
                     r["arm_a"], r["arm_b"], r["resampled"], r["diff"], r["diff_lo"],
                     r["diff_hi"], r["verdict"].upper())
    return rows
