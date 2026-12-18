"""Resampled confidence intervals for linking quality, and for the difference
between two encoders.

(Nothing to do with the "bootstrap" split of the sessions, despite the name
of the method.)

Linking quality is a mean over the PEOPLE on the roster: the Jaccard of the
identity each is paired with, 0 if none. Two ways of resampling it:

  people    draw people with replacement. The main interval. It treats
            people as independent, which they are not: they share sessions.
  modules   draw whole modules with replacement, the robustness check.
            Somebody in several modules weighs the average number of times
            theirs were drawn, so that drawing each module once gives back
            the plain mean over people.

PAIRED. Every cell and every encoder is evaluated on the SAME draws, so the
interval of a difference holds only what differs between the two encoders,
not how hard the drawn people are.

CLASSMATES. People with identical attendance are interchangeable to the
roster, so which of them holds which score is arbitrary. No mean depends on
it, but a paired difference drawn by people does. `rank_ties` fixes one
convention, the best score to the first of them, for every encoder alike.
That gives the NARROWEST interval. Reversing one encoder gives the widest,
reported next to it, and a difference counts as excluding 0 only if both do.
Drawing modules never depends on it: people with identical attendance are
always drawn together.

NOT COVERED: the linking, the threshold and the pairing of identities with
people are held fixed. Other recordings of the same people would add
variation that these intervals do not show. folds.py varies the threshold
and the sessions, with the people fixed.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Collection, Mapping, Sequence

import numpy as np

from voicereg.evaluate import true_signatures
from voicereg.ingest import Roster

DRAWS = 2000
SEED = 0
LEVEL = (2.5, 97.5)  # percentiles
RESAMPLED = ("people", "modules")

CellKey = tuple[str, str, int]  # cohort prior, length cap, collision budget
PersonScores = Mapping[str, float]

# (a, b, what differs). The difference reported is b - a.
CONTROLLED_PAIRS = (
    ("resnet34", "resnet34-vox", "same architecture, training corpus differs"),
    ("ecapa512", "ecapa1024", "same architecture and corpus, 2.4x the size"),
    ("res2net", "ecapa1024", "smallest to largest; architecture and corpus differ too"),
)


@dataclass(frozen=True, eq=False)
class Resampling:
    """The draws, shared by everything that is compared."""

    people: tuple[str, ...]
    ties: tuple[tuple[int, ...], ...]  # positions of people with identical attendance
    weights: Mapping[str, np.ndarray] = field(repr=False)  # each (draws, people)

    def interval(self, values: np.ndarray, by: str = "people") -> tuple[float, float]:
        """Percentile interval of the mean of one value per person."""
        w = self.weights[by]
        low, high = np.percentile(w @ values / w.sum(axis=1), LEVEL)
        return float(low), float(high)

    def vector(self, scores: PersonScores) -> np.ndarray:
        return np.array([scores[p] for p in self.people], dtype=float)

    def rank_ties(self, values: np.ndarray, reverse: bool = False) -> np.ndarray:
        """Hand the scores of interchangeable people out in descending order."""
        out = np.array(values, dtype=float)
        for group in self.ties:
            ordered = np.sort(out[list(group)])
            out[list(group)] = ordered if reverse else ordered[::-1]
        return out


def make_resampling(roster: Roster, session_ids: Collection[str],
                    draws: int = DRAWS, seed: int = SEED) -> Resampling:
    signatures = true_signatures(roster, session_ids)
    people = tuple(signatures)
    by_signature: dict[frozenset[str], list[int]] = defaultdict(list)
    for i, p in enumerate(people):
        by_signature[signatures[p]].append(i)

    modules = sorted({roster.session_modules[s] for s in session_ids})
    member = np.array([[m in {roster.session_modules[s] for s in signatures[p]} for m in modules]
                       for p in people], dtype=float)
    rng = np.random.default_rng(seed)
    n, k = len(people), len(modules)
    drawn_modules = rng.multinomial(k, np.full(k, 1 / k), size=draws)
    return Resampling(
        people=people,
        ties=tuple(tuple(g) for g in by_signature.values()),
        weights={
            "people": rng.multinomial(n, np.full(n, 1 / n), size=draws).astype(float),
            "modules": drawn_modules @ (member / member.sum(axis=1, keepdims=True)).T,
        },
    )


def cell_intervals(scores: PersonScores, resampling: Resampling) -> dict[str, float]:
    values = resampling.vector(scores)
    low, high = resampling.interval(values, "people")
    module_low, module_high = resampling.interval(values, "modules")
    return {"jaccard_lo": low, "jaccard_hi": high,
            "jaccard_lo_modules": module_low, "jaccard_hi_modules": module_high}


def verdict(low: float, high: float, wide_low: float, wide_high: float) -> str:
    if low <= 0 <= high:
        return "includes 0: not established"
    if wide_low <= 0 <= wide_high:
        return "includes 0 for some pairings of classmates: not established"
    return "excludes 0"


def paired_differences(cells: Mapping[str, Mapping[CellKey, PersonScores]], resampling: Resampling,
                       pairs: Sequence[tuple[str, str, str]] = CONTROLLED_PAIRS
                       ) -> list[dict[str, object]]:
    """b - a for each pair whose encoders are both in `cells`.

    One block per collision budget: first the average over the settings both
    encoders have, each person's scores averaged before resampling, then
    each setting alone. Two rows each, one per way of resampling.
    """
    rows: list[dict[str, object]] = []
    for a, b, contrast in pairs:
        if a not in cells or b not in cells:
            continue
        shared = [key for key in cells[a] if key in cells[b]]
        for budget in sorted({key[2] for key in shared}):
            keys = [key for key in shared if key[2] == budget]
            # (settings, people): the same draw of people meets both encoders.
            xa, xb = (np.array([resampling.vector(cells[e][key]) for key in keys]) for e in (a, b))
            blocks = [("all", "all", np.arange(len(keys)))] + [
                (key[0], key[1], np.array([i])) for i, key in enumerate(keys)]
            for cohort, cap, rows_of in blocks:
                for by in RESAMPLED:
                    rows.append({
                        "encoder_a": a, "encoder_b": b, "contrast": contrast,
                        "cohort_prior": cohort, "length_cap_s": cap, "max_collisions": budget,
                        "n_settings": len(rows_of), "resampled": by,
                        **paired_difference(xa[rows_of], xb[rows_of], resampling, by),
                    })
    return rows


def paired_difference(xa: np.ndarray, xb: np.ndarray, resampling: Resampling,
                      by: str) -> dict[str, object]:
    """b - a, each person's scores averaged over the rows (settings) first.
    Both have one column per person of `resampling`, in its order."""
    def ranked(x: np.ndarray, reverse: bool = False) -> np.ndarray:
        return np.mean([resampling.rank_ties(row, reverse) for row in x], axis=0)

    difference = ranked(xb) - ranked(xa)
    low, high = resampling.interval(difference, by)
    # The widest the interval gets: the two encoders disagree on every classmate.
    wide_low, wide_high = resampling.interval(ranked(xb) - ranked(xa, reverse=True), by)
    return {
        "jaccard_a": float(xa.mean()), "jaccard_b": float(xb.mean()),
        "diff": float(difference.mean()), "diff_lo": low, "diff_hi": high,
        "diff_lo_widest": wide_low, "diff_hi_widest": wide_high,
        "verdict": verdict(low, high, wide_low, wide_high),
    }


def describe(rows: Sequence[Mapping[str, object]]) -> list[str]:
    """The averages over settings, in words."""
    lines = []
    for r in rows:
        if r["length_cap_s"] != "all":
            continue
        lines.append(f"{r['encoder_a']} -> {r['encoder_b']} ({r['contrast']}), budget {r['max_collisions']}, "
                     f"resampling {r['resampled']}: {r['diff']:+.3f} "
                     f"[{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}] {r['verdict'].upper()}")
        if r.get("n_folds") and r["resampled"] == RESAMPLED[0]:
            lines.append(f"    over {r['n_folds']} rolling origins: {r['diff_folds_min']:+.3f} to "
                         f"{r['diff_folds_max']:+.3f}, positive in {r['n_folds_positive']}; by the "
                         f"threshold alone: {r['diff_folds_fixed_min']:+.3f} to {r['diff_folds_fixed_max']:+.3f}")
    return lines
