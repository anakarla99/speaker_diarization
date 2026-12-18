"""Grid runner: {encoder} x {cohort prior on/off} x {utterance length cap}
x {collisions tolerated while tuning}.

One tidy CSV, one row per cell, with the encoder's measured size repeated
on each of its rows.

TIME ORDER. Every cell starts from an empty registry and walks the sessions
in date order. A voice is compared only with voices from earlier sessions,
and nothing decided for a session is revised afterwards: no re-linking.
Never score against a registry that was filled first. It would already
contain the sessions being scored, and the future ones too.

  dev run   tunes the threshold on bootstrap, scores validation
  --final   tunes it on bootstrap + validation, scores the final split, once

NO LABELS. Nothing here knows whose voice is whose. The roster says which
people are enrolled in which module, as codes; it tunes the threshold and
scores the result, through attendance alone. So there is no EER, precision
or recall: they would need to know who each voice is.

COLLISIONS. `max_collisions` is a budget for TUNING, on SUSPECTED merges:
identities heard where no single person was expected, ignoring the codes in
the roster's cover_test_exclude. An excluded person's own identity can be
one of them. Three columns follow the suspected count:
  n_collisions_suspected_tuning  in the tuning sweep, at most the budget
  n_collisions_suspected_scored  suspected only because of scored sessions
  n_collisions_suspected         the registry after the whole walk
The first two need not add up to the third: by date, scored sessions fall
between tuning ones, so the walk can link differently from the sweep.
`n_collisions_detected` is the strict count, with nobody excluded: those
merges are proven. Neither count sees a merge within one module.

INTERVALS. jaccard_lo and jaccard_hi are the 95% bootstrap interval of
`mean_jaccard_all_people`, drawing people; the *_modules columns draw whole
modules instead. Differences between encoders are paired, in a second file,
<out>_paired.csv. See intervals.py. Scores of single people stay in memory.

FOLDS. A dev run also tunes and scores each cell at every rolling origin of
the non-final sessions: <out>_folds.csv, with the spread in the *_folds*
columns of the other two files. It covers the choice of threshold and
sessions, which the bootstrap holds fixed. See folds.py. Not with --final.

RE-LINKING. An arm beside the walk, never part of it: once the walk is over,
ONE relink_history() round merges mutually nearest identities in a copy of
the registry. <out>_relinked.csv puts "linked" (the same numbers as here)
next to "relinked". Its threshold comes from the tuning sessions, under the
same collision budget, by two rules with a row each (`relink_rule`):
  best_quality  best mean Jaccard, as for linking; often this merges nothing
  most_merging  fewest identities the budget allows: the trade at full size
The merges themselves do use everything heard so far, the
scored sessions too: this describes a registry after maintenance, not the
decisions made while the sessions arrived.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Collection, Iterable, Mapping, MutableMapping, Sequence

import numpy as np

from voicereg.encoders import SpeakerEncoder
from voicereg.evaluate import (
    DEFAULT_MAX_COLLISIONS,
    DEFAULT_THRESHOLDS,
    choose_most_merging,
    choose_threshold,
    detect_collisions,
    detect_fragmentation,
    evaluate_by_attendance,
    evaluate_headcount,
    evaluate_professor,
    quiet_linking,
    relink_sweep,
    suspect_collisions,
    threshold_sweep,
    true_signatures,
)
from voicereg.extract import (
    SessionEmbeddings,
    WindowParams,
    extract_sessions,
    l2_normalise,
    vad_folder,
)
from voicereg.folds import Fold, paired_spread, rolling_origins, run_folds, spread
from voicereg.ingest import Roster, SessionMeta, Splits
from voicereg.intervals import (
    CellKey,
    PersonScores,
    Resampling,
    cell_intervals,
    describe,
    make_resampling,
    paired_differences,
)
from voicereg.registry import Registry
from voicereg.roles import LinkRun, SessionInput, link_sessions, relinked
from voicereg.session import Centroid, cluster_session, uninterrupted_runs

log = logging.getLogger(__name__)

GRID_ENCODERS = ("res2net", "ecapa512", "resnet34", "eres2net", "campplus", "ecapa1024")
LENGTH_CAPS: tuple[float | None, ...] = (1.0, 3.0, 10.0, 30.0, None)  # seconds; None = full

SIZE_COLUMNS = (
    "architecture", "training_data", "embedding_dim", "params", "macs_3s", "flops_3s",
    "state_dict_bytes", "cpu_threads", "cpu_rtf", "cpu_rtf_std", "cpu_peak_rss_mb",
    "cpu_peak_delta_mb", "gpu_rtf", "gpu_rtf_std", "gpu_peak_mb", "cpu_name", "gpu_name",
)


# --------------------------------------------------------------------------
# One encoder's view of the sessions
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class EncodedSession:
    """A clustered session. Clustering always uses the full windows: the
    length cap varies how much speech describes a voice, not who spoke."""

    meta: SessionMeta
    windows: SessionEmbeddings = field(repr=False)
    labels: np.ndarray = field(repr=False)
    centroids: tuple[Centroid, ...] = field(repr=False)
    # Embeddings of shorter windows, for caps below the window length.
    short: Mapping[float, SessionEmbeddings] = field(default_factory=dict, repr=False)


def encode(meta: SessionMeta, windows: SessionEmbeddings,
           short: Mapping[float, SessionEmbeddings] | None = None) -> EncodedSession:
    labels, centroids = cluster_session(windows)
    return EncodedSession(meta, windows, labels, tuple(centroids), short or {})


def in_date_order(sessions: Iterable[EncodedSession]) -> list[EncodedSession]:
    return sorted(sessions, key=lambda s: (s.meta.date, s.meta.session_id))


# --------------------------------------------------------------------------
# Utterance length cap
# --------------------------------------------------------------------------


def select_windows(mine: np.ndarray, starts: np.ndarray, ends: np.ndarray,
                   cap_s: float) -> np.ndarray:
    """At most `cap_s` seconds of a voice, as window indices.

    Taken from the middle of its longest uninterrupted turn, then of the
    next longest, until the budget is spent. The middle of a turn is least
    likely to contain anyone else. Always at least one window.
    """
    mine = np.flatnonzero(mine)
    runs = uninterrupted_runs(mine, starts)
    chosen: list[np.ndarray] = []
    left = cap_s
    for run in sorted(runs, key=len, reverse=True):  # stable: ties go to the earliest
        covered = ends[run] - starts[run[0]]  # by the first 1, 2, ... windows of the run
        n = int(np.searchsorted(covered, left + 1e-6, side="right"))
        if n == 0:
            break
        first = (len(run) - n) // 2
        chosen.append(run[first:first + n])
        left -= covered[n - 1]
    return np.sort(np.concatenate(chosen)) if chosen else np.array([mine[len(mine) // 2]])


def capped_centroids(session: EncodedSession, cap_s: float | None) -> tuple[Centroid, ...]:
    """Each voice's centroid from at most `cap_s` seconds of its speech.

    Both sides of every comparison are capped: the registry holds these
    same centroids. `total_seconds` stays the true talk-time, so the role
    inference is identical across caps.
    """
    if cap_s is None:
        return session.centroids
    w = session.windows
    window_s = float(w.ends[0] - w.starts[0])
    out = []
    for k, c in enumerate(session.centroids):
        rows = select_windows(session.labels == k, w.starts, w.ends, max(cap_s, window_s))
        x = w.embeddings
        if cap_s < window_s - 1e-6:  # one short window, from the middle of the chosen one
            s = session.short[cap_s]
            middle = (w.starts[rows[0]] + w.ends[rows[0]]) / 2
            rows = np.array([np.abs((s.starts + s.ends) / 2 - middle).argmin()])
            x = s.embeddings
        out.append(Centroid(l2_normalise(x[rows].mean(axis=0, keepdims=True))[0], len(rows),
                            c.total_seconds, c.session_id))
    return tuple(out)


# --------------------------------------------------------------------------
# Linking decisions: encoder + threshold + registry
# --------------------------------------------------------------------------


def person_scores(run: LinkRun, roster: Roster) -> dict[str, float]:
    """Each roster person's Jaccard after the last session. In memory only."""
    ids = [r.session_id for r in run.records]
    return evaluate_by_attendance(run.registry, roster, ids).person_scores


def roster_metrics(run: LinkRun, roster: Roster) -> dict[str, object]:
    """State of the registry after the last session, judged by attendance."""
    return registry_metrics(run.registry, roster, [r.session_id for r in run.records])


def registry_metrics(registry: Registry, roster: Roster,
                     session_ids: Collection[str]) -> dict[str, object]:
    """roster_metrics() of any registry, judged on `session_ids`. For a
    subset of a walk, pass Registry.scoring_view() of it, or fragmentation
    and collisions would still see the other sessions."""
    attendance = evaluate_by_attendance(registry, roster, session_ids)
    fragmentation = detect_fragmentation(registry, roster)
    n_collisions = len(detect_collisions(registry, roster))
    n_suspected = len(suspect_collisions(registry, roster))
    return {
        "mean_jaccard_matched": attendance.mean_jaccard,
        "mean_jaccard_all_people": attendance.mean_jaccard_all_people,
        "n_identities": len(registry),
        "n_collisions_detected": n_collisions,  # proven; a lower bound, see evaluate.py
        "n_collisions_suspected": n_suspected,
        "collision_rate_roster": _ratio(n_collisions, len(registry)),
        "fragmentation_rate_roster": _ratio(fragmentation.n_fragmented,
                                            len(fragmentation.identities_of)),
        "identities_per_person": fragmentation.factor,  # per person found
    }


RELINK_METRICS = (
    "n_identities", "identities_per_person", "fragmentation_rate_roster", "n_collisions_suspected",
    "n_collisions_detected", "mean_jaccard_all_people", "jaccard_lo", "jaccard_hi",
)


RELINK_RULES = {"best_quality": choose_threshold, "most_merging": choose_most_merging}


def relink_arms(run: LinkRun, tuning: LinkRun, roster: Roster, thresholds: Sequence[float],
                max_collisions: int, resampling: Resampling) -> list[dict[str, object]]:
    """The registry as linked and after one re-linking round, side by side.
    One row per rule; each re-links the registry as linked, not the other's.

    `tuning` is the walk over the tuning sessions alone. It decides the
    re-linking threshold. If no merge helps there, the highest threshold
    wins and nothing is merged.
    """
    def measure(r: LinkRun) -> dict[str, object]:
        return {**roster_metrics(r, roster), **cell_intervals(person_scores(r, roster), resampling)}

    points, before, rows = relink_sweep(tuning, roster, thresholds), measure(run), []
    for rule, choose in RELINK_RULES.items():
        threshold = choose(points, max_collisions=max_collisions)
        with quiet_linking():
            merged = relinked(run, threshold=threshold)
        after = measure(merged)
        rows.append({
            "relink_rule": rule,
            "relink_threshold": threshold,
            "n_merges": len(run.registry) - len(merged.registry),
            **{f"{m}_{arm}": values[m] for m in RELINK_METRICS
               for arm, values in (("linked", before), ("relinked", after))},
        })
    return rows


def suspected_from_scoring(run: LinkRun, roster: Roster, scored: Collection[str]) -> int:
    """Suspected collisions that only the scored sessions give away.

    Without its scored sessions, such an identity could still be one person.
    One already suspect from tuning sessions alone is not counted.
    """
    truth = true_signatures(roster, [r.session_id for r in run.records])
    cover = [s for p, s in truth.items() if p not in roster.cover_test_exclude]
    return sum(any(signature.issuperset(set(c.sessions) - set(scored)) for signature in cover)
               for c in suspect_collisions(run.registry, roster))


def label_free_metrics(run: LinkRun, roster: Roster, scored: Collection[str]) -> dict[str, object]:
    """Role inference and headcount judged by the roster.

    The professor is judged over the whole walk, as attendance needs all of
    it. The headcount is judged in the scored sessions only. The roster
    count is a ceiling, since enrolled people may be absent or silent, so
    finding fewer voices is not an error but finding more always is. Voices
    come from clustering, so headcount is the same in all cells of an encoder.

    These are SANITY CHECKS, NOT EVIDENCE that roles are right. On the
    pilot10 sessions both scored 1.0 even with random voices and random
    talk-time. record_session() refuses to give a professor a second module,
    which is nearly all that attendance could catch, and clustering stops at
    session.MAX_SPEAKERS voices, below most modules' headcount. Only a value
    under 1 is informative.
    """
    professor = evaluate_professor(run.registry, roster)
    headcount = evaluate_headcount([r for r in run.records if r.session_id in scored], roster)
    within = [found <= ceiling for _, found, ceiling in headcount.per_session]
    return {
        "professor_accuracy_roster": professor.accuracy,  # empty if no module is verifiable
        "professor_modules_verifiable": sum(m.verifiable for m in professor.modules),
        "headcount_within_bound": _ratio(sum(within), len(within)),
    }


def _ratio(a: float, b: float) -> float | None:
    return float(a / b) if b else None


# --------------------------------------------------------------------------
# Cells
# --------------------------------------------------------------------------


def run_cells(encoder: str, sessions: Iterable[EncodedSession], roster: Roster, *,
              tune_ids: Collection[str], scored_ids: Collection[str],
              caps: Sequence[float | None] = LENGTH_CAPS,
              thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
              max_collisions: Sequence[int] = (DEFAULT_MAX_COLLISIONS,),
              resampling: Resampling | None = None,
              scores: MutableMapping[CellKey, PersonScores] | None = None,
              folds: Sequence[Fold] = (),
              fold_rows: list[dict[str, object]] | None = None,
              relink_rows: list[dict[str, object]] | None = None) -> list[dict[str, object]]:
    """All cells of one encoder. The sessions may come in any order.

    Each cell has its own threshold, tuned on `tune_ids`: cap and cohort
    both shift the scores, and a shared one would favour whichever cell it
    came from.

    The sweep is the expensive part and does not depend on `max_collisions`,
    so each (cap, cohort) is swept once and every budget picks from the same
    points. A budget that no threshold meets is logged and has no row.

    Pass the same `resampling` for every encoder, or they cannot be compared
    on the same draws. `scores`, if given, is filled with each cell's scores.
    `folds` adds the spread over them to each row, and one row per cell and
    fold to `fold_rows` if given. `relink_rows`, if given, gets one row per
    cell and re-linking rule comparing the registry before and after re-linking.
    """
    tune_ids, scored_ids = set(tune_ids), set(scored_ids)
    if tune_ids & scored_ids:
        raise ValueError("a session cannot both tune the threshold and be scored")
    walk = in_date_order(sessions)
    if {s.meta.session_id for s in walk} != tune_ids | scored_ids:
        raise ValueError("sessions must be exactly those tuned on and those scored")

    resampling = resampling or make_resampling(roster, tune_ids | scored_ids)
    rows = []
    for cap in caps:
        history = [SessionInput(s.meta.session_id, s.meta.module_id, capped_centroids(s, cap))
                   for s in walk]
        long_enough = [cap is None or c.total_seconds >= cap
                       for s in walk if s.meta.session_id in scored_ids for c in s.centroids]
        for use_cohort in (False, True):
            tuning = [h for h in history if h.session_id in tune_ids]
            points = threshold_sweep(tuning, roster, thresholds, use_cohort=use_cohort)
            cell = {
                "encoder": encoder,
                "cohort_prior": "on" if use_cohort else "off",
                "length_cap_s": "full" if cap is None else f"{cap:g}",
            }
            for budget in max_collisions:
                try:
                    threshold = choose_threshold(points, max_collisions=budget)
                except ValueError as exc:
                    log.warning("SKIPPED cell %s, max_collisions=%d: %s",
                                ", ".join(f"{k}={v}" for k, v in cell.items()), budget, exc)
                    continue
                with quiet_linking():
                    run = link_sessions(history, threshold=threshold, use_cohort=use_cohort,
                                        relink=False, professor_counts=roster.professor_counts())
                of_people = person_scores(run, roster)
                if scores is not None:
                    scores[cell["cohort_prior"], cell["length_cap_s"], budget] = of_people
                if relink_rows is not None:
                    with quiet_linking():
                        tuned = link_sessions(tuning, threshold=threshold, use_cohort=use_cohort,
                                              relink=False, professor_counts=roster.professor_counts())
                    relink_rows += [{**cell, "max_collisions": budget, "threshold": threshold, **r}
                                    for r in relink_arms(run, tuned, roster, thresholds, budget, resampling)]
                of_folds = run_folds(history, roster, folds, thresholds, use_cohort=use_cohort,
                                     max_collisions=budget) if folds else []
                if fold_rows is not None:
                    fold_rows += [{**cell, "max_collisions": budget, **r} for r in of_folds]
                rows.append({
                    **cell,
                    "max_collisions": budget,
                    "threshold": threshold,
                    **label_free_metrics(run, roster, scored_ids),
                    "voices_reaching_cap": float(np.mean(long_enough)),
                    **roster_metrics(run, roster),
                    **cell_intervals(of_people, resampling),
                    **(spread(of_folds) if folds else {}),
                    "n_collisions_suspected_tuning": next(
                        p.n_collisions_suspected for p in points if p.threshold == threshold),
                    "n_collisions_suspected_scored": suspected_from_scoring(run, roster, scored_ids),
                    "n_sessions_tuned": len(tune_ids),
                    "n_sessions_scored": len(scored_ids),
                })
    return rows


# --------------------------------------------------------------------------
# The grid
# --------------------------------------------------------------------------


def read_sizes(path: Path, encoders: Sequence[str]) -> dict[str, dict[str, str]]:
    """The measured size columns per encoder. Measured, never typed in."""
    path = Path(path)
    if not path.exists():
        raise ValueError(f"{path} not found; run voicereg.encoders.measure_all() first")
    with path.open(newline="", encoding="utf-8") as f:
        sizes = {r["name"]: {c: r[c] for c in SIZE_COLUMNS} for r in csv.DictReader(f)}
    missing = [e for e in encoders if e not in sizes]
    if missing:
        raise ValueError(f"no size measurements for {missing}; run voicereg.encoders.measure_all()")
    return sizes


def encode_sessions(metas: Sequence[SessionMeta], encoder: str,
                    load_encoder: Callable[[], SpeakerEncoder], params: WindowParams,
                    cache_dir: Path, device: str,
                    caps: Sequence[float | None] = LENGTH_CAPS) -> list[EncodedSession]:
    """Cached embeddings of each session, extracting only what is missing."""
    windows = extract_sessions(metas, encoder, load_encoder, params, cache_dir, device).sessions
    short: dict[float, list[SessionEmbeddings]] = {}
    for cap in caps:
        if cap is not None and cap < params.length_s:
            # Own folder: the cache holds one window length per folder.
            # The speech mask does not depend on the window: share it.
            short[cap] = extract_sessions(metas, encoder, load_encoder,
                                          replace(params, length_s=cap, hop_s=cap / 2),
                                          Path(cache_dir) / f"windows_{cap:g}s", device,
                                          vad_dir=vad_folder(cache_dir)).sessions
    return [encode(m, w, {cap: s[i] for cap, s in short.items()})
            for i, (m, w) in enumerate(zip(metas, windows))]


def run_grid(encoders: Sequence[str], splits: Splits, roster: Roster, *,
             sizes_csv: Path, out_csv: Path, params: WindowParams, cache_dir: Path, device: str,
             load_encoder: Callable[[str], SpeakerEncoder], final: bool = False,
             caps: Sequence[float | None] = LENGTH_CAPS,
             max_collisions: Sequence[int] = (DEFAULT_MAX_COLLISIONS,)) -> list[dict[str, object]]:
    """Run every cell and write `out_csv`, and the paired differences between
    encoders to `<out>_paired.csv` if a controlled pair was run. Without
    `final`, also the rolling-origin folds to `<out>_folds.csv`. The
    re-linking arm goes to `<out>_relinked.csv`.

    Without `final`, the final split is not scored or even extracted.
    With it, everything that can fail is tried before anything is scored,
    and an existing result is never replaced.
    """
    out_csv = Path(out_csv)
    if final and out_csv.exists():
        raise ValueError(f"{out_csv} exists: the final sessions have already been scored, once. "
                         "Scoring them again after seeing the result would make them a tuning set.")
    sizes = read_sizes(sizes_csv, encoders)
    tune = [*splits.bootstrap, *splits.validation] if final else [*splits.bootstrap]
    scored = [*splits.final] if final else [*splits.validation]
    metas = [*tune, *scored]
    later = sum(t.date > min(s.date for s in scored) for t in tune)
    if later:
        log.warning("%d tuning sessions (of other modules) are later than the first scored one. "
                    "The registry never sees the future, but the threshold does.", later)

    def prepared(name: str) -> list[EncodedSession]:
        return encode_sessions(metas, name, lambda: load_encoder(name), params, cache_dir,
                               device, caps)

    if final:
        for name in encoders:
            prepared(name)  # raises now, not halfway through the only run; cached afterwards

    resampling = make_resampling(roster, {m.session_id for m in metas})
    scores: dict[str, dict[CellKey, PersonScores]] = {}
    folds = [] if final else rolling_origins(metas)
    fold_rows: list[dict[str, object]] = []
    relink_rows: list[dict[str, object]] = []
    rows: list[dict[str, object]] = []
    partial = out_csv.with_name(out_csv.name + ".partial")
    for name in encoders:
        try:
            sessions = prepared(name)
        except Exception as exc:  # an unavailable encoder must not cost the others
            if final:
                raise
            log.error("SKIPPED %s, no rows for it: %s", name, exc)
            continue
        cells = run_cells(name, sessions, roster, caps=caps, max_collisions=max_collisions,
                          tune_ids={m.session_id for m in tune},
                          scored_ids={m.session_id for m in scored},
                          resampling=resampling, scores=scores.setdefault(name, {}),
                          folds=folds, fold_rows=fold_rows, relink_rows=relink_rows)
        rows += [{"scored_split": "final" if final else "validation", **cell, **sizes[name]}
                 for cell in cells]
        write_rows(partial, rows)
        log.info("%s: %d cells done", name, len(cells))
    if not rows:
        raise RuntimeError("no encoder could be run, or no cell met its collision budget; "
                           "nothing written")
    partial.replace(out_csv)

    paired = paired_differences(scores, resampling)
    if folds:
        paired = [{**r, **paired_spread(fold_rows, r["encoder_a"], r["encoder_b"], r["max_collisions"],
                                        r["cohort_prior"], r["length_cap_s"])} for r in paired]
    for suffix, extra in (("paired", paired), ("folds", fold_rows), ("relinked", relink_rows)):
        path = out_csv.with_name(f"{out_csv.stem}_{suffix}.csv")
        path.unlink(missing_ok=True)  # one from an earlier grid would not match these rows
        if extra:
            write_rows(path, extra)
    for line in describe(paired):
        log.info(line)
    return rows


def write_rows(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows({k: _cell(v) for k, v in row.items()} for row in rows)


def _cell(value: object) -> object:
    if not isinstance(value, float):
        return value
    return "" if np.isnan(value) else round(value, 6)
