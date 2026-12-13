"""Open-set matching, threshold, cohort constraint.

`match_session` only decides; it never changes the registry, so the same
session can be scored under many settings. `apply_match` writes a decision
into the registry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from voicereg.registry import Identity, Registry
from voicereg.session import Centroid


@dataclass(frozen=True, eq=False)
class MatchResult:
    session_id: str
    threshold: float
    codes: tuple[str | None, ...]     # per voice: the matched code, or None = NEW identity
    candidate_codes: tuple[str, ...]  # columns of `scores`
    scores: np.ndarray = field(repr=False)  # (n_voices, n_candidates) cosine similarity

    def at_threshold(self, threshold: float) -> MatchResult:
        """The decision at another threshold, from the stored scores alone."""
        chosen = assign(self.scores, threshold)
        codes = tuple(None if j is None else self.candidate_codes[j] for j in chosen)
        return replace(self, threshold=threshold, codes=codes)


def score_matrix(centroids: Sequence[Centroid], candidates: Sequence[Identity]) -> np.ndarray:
    """Cosine similarity of every (voice, candidate) pair."""
    return np.array(
        [[person.similarity(voice.vector) for person in candidates] for voice in centroids],
        dtype=float,
    ).reshape(len(centroids), len(candidates))


def assign(scores: np.ndarray, threshold: float) -> list[int | None]:
    """One-to-one assignment: each voice's candidate index, or None if new.

    Two voices in one session cannot be the same person, so voices compete
    for candidates and are resolved jointly, not by per-voice argmax.

    The solver maximises the margin above the threshold, with a rejected
    pair worth 0. Maximising raw similarity and thresholding afterwards
    would be wrong: it can trade away a strong match to improve a pair that
    is then rejected anyway.
    """
    if threshold is None or not math.isfinite(threshold):
        raise ValueError("matching needs a tuned threshold; none is set")
    accepted = scores >= threshold
    # The tiny bonus makes a score exactly at the threshold beat "new".
    gain = np.where(accepted, scores - threshold + 1e-9, 0.0)
    chosen: list[int | None] = [None] * len(scores)
    for i, j in zip(*linear_sum_assignment(gain, maximize=True)):
        if accepted[i, j]:
            chosen[i] = int(j)
    return chosen


def candidates_for(registry: Registry, module_id: str | None) -> list[Identity]:
    """The module's cohort if it has one, else the whole registry.

    A module heard for the first time has no cohort yet, so its people are
    looked for everywhere: some may be known from other modules.
    """
    cohort = registry.cohort_for(module_id) if module_id is not None else []
    return cohort or list(registry)


def match_session(centroids: Sequence[Centroid], registry: Registry,
                  module_id: str | None = None, *, threshold: float) -> MatchResult:
    """Match one session's voices to known people, or mark them as new.

    `threshold` has no default on purpose: it must be tuned, not guessed.
    """
    session_ids = {c.session_id for c in centroids}
    if len(session_ids) != 1:
        raise ValueError("expected one or more centroids, all from the same session")
    candidates = candidates_for(registry, module_id)
    undecided = MatchResult(
        session_id=session_ids.pop(),
        threshold=threshold,
        codes=(None,) * len(centroids),
        candidate_codes=tuple(p.code for p in candidates),
        scores=score_matrix(centroids, candidates),
    )
    return undecided.at_threshold(threshold)


def apply_match(result: MatchResult, centroids: Sequence[Centroid], registry: Registry,
                module_id: str | None = None) -> list[str]:
    """Write a decision into the registry: matched voices add a centroid to
    their person, the rest become new identities of unknown role. Returns
    the code of every voice."""
    if len(centroids) != len(result.codes) or any(
        c.session_id != result.session_id for c in centroids
    ):
        raise ValueError("these centroids are not the ones that were matched")
    if any(result.session_id in person.sessions_seen for person in registry):
        raise ValueError(f"session {result.session_id} is already in the registry")
    for code in result.codes:
        if code is not None:
            registry.get(code)  # fail before changing anything
    codes = []
    for voice, code in zip(centroids, result.codes):
        if code is None:
            code = registry.add(voice.vector, result.session_id, module_id, "unknown").code
        else:
            registry.update(code, voice.vector, result.session_id, module_id)
        codes.append(code)
    return codes
