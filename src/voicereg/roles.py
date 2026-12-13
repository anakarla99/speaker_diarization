"""Talk-time role inference, retrospective re-linking.

Talk-time is used here and goes no further: it is never logged or stored.

Pipeline for one session: match_session() decides, then record_session()
infers roles, enforces the professor rule and writes to the registry.
relink_history() later repairs people who were split across identities.

A module may have several professors who take turns, so the dominant voice
is compared with ALL its known professors. Linking is told only HOW MANY a
module has, never who they are: roster codes are for scoring
(lead_is_professor).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace
from typing import Mapping, Sequence

import numpy as np

from voicereg.extract import l2_normalise
from voicereg.ingest import Roster
from voicereg.matching import MatchResult, apply_match, assign, candidates_for, match_session
from voicereg.registry import Identity, Registry, Role
from voicereg.session import Centroid

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Role inference
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RoleGuess:
    roles: tuple[Role, ...]  # one per voice
    # Top talk-time / second-place talk-time: 1 = a tie, inf = only one voice.
    confidence: float = field(repr=False)


def infer_roles(centroids: Sequence[Centroid]) -> RoleGuess:
    """Provisionally, whoever talks most is the professor, the rest students."""
    if not centroids:
        raise ValueError("need at least one voice")
    seconds = np.array([c.total_seconds for c in centroids])
    top = int(seconds.argmax())
    second = np.delete(seconds, top).max(initial=0.0)
    return RoleGuess(
        roles=tuple("professor" if i == top else "student" for i in range(len(seconds))),
        confidence=float(seconds[top] / second) if second > 0 else math.inf,
    )


def lead_is_professor(centroids: Sequence[Centroid], people: Sequence[str | None],
                      roster: Roster, module_id: str) -> bool | None:
    """Scoring only: is the dominant voice ANY of the module's professors?

    `people` is the true person of each voice (hand tags). Which professor
    it is does not matter: they may alternate between sessions. None if
    nobody knows whose voice it is.
    """
    lead = people[infer_roles(centroids).roles.index("professor")]
    return None if lead is None else lead in roster.professors_of(module_id)


# --------------------------------------------------------------------------
# Writing a session to the registry
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Violation:
    """A match that would give a professor a second module."""

    session_id: str
    code: str
    reason: str


@dataclass(frozen=True, eq=False)
class SessionRecord:
    """One processed session: what relink_history() needs to revisit it."""

    session_id: str
    module_id: str
    centroids: tuple[Centroid, ...] = field(repr=False)
    codes: tuple[str, ...]  # per voice, as written at the time
    violations: tuple[Violation, ...] = ()


def professors_of(registry: Registry, module_id: str) -> list[Identity]:
    """Identities inferred so far to be professors of the module."""
    return [p for p in registry.cohort_for(module_id) if p.role == "professor"]


def record_session(result: MatchResult, centroids: Sequence[Centroid], registry: Registry,
                   module_id: str, n_professors: int = 1) -> SessionRecord:
    """Write a match decision to the registry, with inferred roles.

    `n_professors` is how many the module has. A dominant voice that is
    none of those already known becomes the next one while there is room,
    unless it is already known as a student. A NEW student who dominates a
    session before the second professor is heard is mistaken for them.

    A professor belongs to one module. A match that breaks this is probably
    a collision, so it is logged and refused: the voice becomes a new
    identity instead. If that was wrong, it is a fragmentation, which
    can be repaired; a collision cannot.
    """
    guess = infer_roles(centroids)
    professors = professors_of(registry, module_id)
    codes = list(result.codes)
    violations: list[Violation] = []
    for i, code in enumerate(codes):
        if code is None:
            continue
        person = registry.get(code)
        if not person.modules - {module_id}:
            continue
        if person.role == "professor":
            reason = f"professor of {_names(person.modules)} matched in {module_id}"
        elif guess.roles[i] == "professor" and not professors:
            reason = f"{person.role} in {_names(person.modules)} matched the professor of {module_id}"
        else:
            continue  # a student may belong to several modules
        log.warning("session %s: PROBABLE COLLISION, match to %s refused: %s",
                    result.session_id, code, reason)
        violations.append(Violation(result.session_id, code, reason))
        codes[i] = None

    written = apply_match(replace(result, codes=tuple(codes)), centroids, registry, module_id)
    for code, role in zip(written, guess.roles):
        person = registry.get(code)
        if role == "student":
            if person.role == "unknown":
                person.role = "student"
        elif person in professors:
            pass  # any of them may lead any session
        elif person.role == "unknown" and len(professors) < n_professors:
            person.role = "professor"
        else:
            # A talkative student, or a professor not recognised. A new
            # identity stays "unknown", so it can still be merged with either.
            log.info("session %s: lead voice %s is none of the known professors of %s (%s)",
                     result.session_id, code, module_id, _names({p.code for p in professors}))
    return SessionRecord(result.session_id, module_id, tuple(centroids), tuple(written),
                         tuple(violations))


# --------------------------------------------------------------------------
# Retrospective re-linking
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Merge:
    kept: str
    retired: str
    similarity: float


@dataclass(frozen=True)
class BlockedMerge:
    code_a: str
    code_b: str
    similarity: float
    reason: str


@dataclass(frozen=True)
class Disagreement:
    """Re-matching an old session now prefers a different person."""

    session_id: str
    voice: int
    current: str
    proposed: str
    similarity: float


@dataclass(frozen=True)
class RelinkReport:
    n_before: int
    n_after: int
    merges: tuple[Merge, ...]
    blocked: tuple[BlockedMerge, ...]
    disagreements: tuple[Disagreement, ...]


def relink_history(registry: Registry, all_sessions: Sequence[SessionRecord], *,
                   threshold: float) -> RelinkReport:
    """Repair early sessions, which were matched before any cohort existed.

    1. Merge identities that are each other's nearest and score at least
       `threshold`. The whole registry is searched, so a student split
       across two modules is found too.
    2. Re-match every session against the merged registry, ignoring that
       session's own centroids. Voices that now prefer someone else are
       reported, not moved.

    One round of merging per call, deliberately: repeating until nothing is
    left is single-linkage clustering, which chains A-B-C into one person
    even when A and C are unalike, i.e. a collision.

    Pass only sessions up to the present; including held-back ones would
    let the future rewrite the past.
    """
    n_before = len(registry)
    merges, blocked = _merge_mutual_nearest(registry, threshold)
    disagreements = [d for s in all_sessions for d in _rematch(registry, s, threshold)]
    log.info("re-linking: %d -> %d identities, %d merges, %d blocked, %d voices disagree",
             n_before, len(registry), len(merges), len(blocked), len(disagreements))
    return RelinkReport(n_before, len(registry), tuple(merges), tuple(blocked),
                        tuple(disagreements))


def identity_similarities(people: Sequence[Identity]) -> np.ndarray:
    """Pairwise similarity of identities: the MAX over their centroid pairs.
    The diagonal is -inf, so nobody is their own nearest."""
    stacked = np.stack([c for p in people for c in p.centroids]).astype(float)
    first = np.cumsum([0] + [len(p.centroids) for p in people[:-1]])
    sims = np.maximum.reduceat(np.maximum.reduceat(stacked @ stacked.T, first, axis=0), first, axis=1)
    np.fill_diagonal(sims, -np.inf)
    return sims


def mutual_nearest(sims: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    """Pairs i < j that are each other's nearest and score >= threshold."""
    nearest = sims.argmax(axis=1)
    return [(i, int(j)) for i, j in enumerate(nearest)
            if i < j and nearest[j] == i and sims[i, j] >= threshold]


def merge_obstacle(a: Identity, b: Identity) -> str | None:
    """Why two identities cannot be the same person, or None if they can."""
    shared = set(a.sessions_seen) & set(b.sessions_seen)
    if shared:
        return f"both heard in {_names(shared)}"
    roles = {a.role, b.role}
    if roles == {"professor", "student"}:
        return "one is a professor, the other a student"
    if "professor" in roles and len(a.modules | b.modules) > 1:
        return f"a professor would belong to {_names(a.modules | b.modules)}"
    return None


def _merge_mutual_nearest(registry: Registry,
                          threshold: float) -> tuple[list[Merge], list[BlockedMerge]]:
    if threshold is None or not math.isfinite(threshold):
        raise ValueError("re-linking needs a tuned threshold; none is set")
    people = list(registry)
    if len(people) < 2:
        return [], []
    sims = identity_similarities(people)

    blocked = []
    for i, j in mutual_nearest(sims, threshold):
        reason = merge_obstacle(people[i], people[j])
        if reason:
            blocked.append(BlockedMerge(people[i].code, people[j].code, float(sims[i, j]), reason))
            log.warning("merge BLOCKED: %s and %s (similarity %.4f): %s",
                        people[i].code, people[j].code, sims[i, j], reason)

    # Someone known to be a different person must not hide the true match.
    allowed = sims.copy()
    for i in range(len(people)):
        for j in range(i + 1, len(people)):
            if sims[i, j] >= threshold and merge_obstacle(people[i], people[j]):
                allowed[i, j] = allowed[j, i] = -np.inf

    merges = []
    for i, j in mutual_nearest(allowed, threshold):  # pairs are disjoint
        merge = Merge(people[i].code, people[j].code, float(allowed[i, j]))
        registry.merge(merge.kept, merge.retired)  # the older identity survives
        merges.append(merge)
        log.info("merged %s into %s (similarity %.4f)", merge.retired, merge.kept, merge.similarity)
    return merges, blocked


def _rematch(registry: Registry, session: SessionRecord, threshold: float) -> list[Disagreement]:
    vectors = [l2_normalise(c.vector[None])[0] for c in session.centroids]
    current = [registry.merged_into.get(code, code) for code in session.codes]
    candidates = candidates_for(registry, session.module_id)
    scores = np.full((len(vectors), len(candidates)), -np.inf)
    for j, person in enumerate(candidates):
        own = [v for v, code in zip(vectors, current) if code == person.code]
        others = [c for c in person.centroids if not any(np.array_equal(c, v) for v in own)]
        if others:
            scores[:, j] = (np.stack(vectors) @ np.stack(others).T).max(axis=1)
    out = []
    for i, j in enumerate(assign(scores, threshold)):
        if j is not None and candidates[j].code != current[i]:
            d = Disagreement(session.session_id, i, current[i], candidates[j].code, float(scores[i, j]))
            out.append(d)
            log.info("session %s: voice %d is stored as %s but now matches %s (similarity %.4f)",
                     d.session_id, d.voice, d.current, d.proposed, d.similarity)
    return out


# --------------------------------------------------------------------------
# The whole pipeline above the encoder
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class SessionInput:
    """A clustered session waiting to be linked."""

    session_id: str
    module_id: str
    centroids: tuple[Centroid, ...] = field(repr=False)


@dataclass(frozen=True, eq=False)
class LinkRun:
    registry: Registry
    records: tuple[SessionRecord, ...]


def link_sessions(sessions: Sequence[SessionInput], *, threshold: float, use_cohort: bool = True,
                  relink: bool = True,
                  professor_counts: Mapping[str, int] | None = None) -> LinkRun:
    """Link sessions, GIVEN IN DATE ORDER, into a new registry.

    `use_cohort=False` searches the whole registry for every voice instead
    of the module's cohort. `relink` adds one relink_history() round at the
    end. `professor_counts` is the number of professors per module
    (Roster.professor_counts); modules left out have one.
    """
    registry = Registry()
    counts = professor_counts or {}
    records = []
    for s in sessions:
        result = match_session(s.centroids, registry, s.module_id if use_cohort else None,
                               threshold=threshold)
        records.append(record_session(result, s.centroids, registry, s.module_id,
                                      counts.get(s.module_id, 1)))
    if relink:
        relink_history(registry, records, threshold=threshold)
    return LinkRun(registry, tuple(records))


def _names(ids: set[str]) -> str:
    return ", ".join(sorted(ids))
