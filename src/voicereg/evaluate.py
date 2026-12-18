"""Linking metrics, collision/fragmentation, threshold sweep, ablation.

Ground truth is the ROSTER, not audio. Each person has an attendance
signature, the sessions their modules put them in. Each registry identity
has an observed one, the sessions it was heard in. Correct linking makes
the two correspond one to one.

What this CANNOT see:
  - People with the same modules have the same signature. Swapping or
    merging two of them leaves no trace, so collisions are a LOWER BOUND.
  - Nor does a merge show if somebody on the roster takes all the modules
    involved. One person who takes every module hides every collision.
    roster_discriminability() measures both effects. Codes listed in the
    roster's cover_test_exclude are ignored by suspect_collisions(), which
    therefore sees more but proves nothing.
  - The roster is enrolment. Someone absent or silent lowers Jaccard even
    when linking is perfect. So do professors who share a module: each is
    expected at all its sessions but teaches only some. Merging them all
    into one identity goes unseen, as they have the same signature.
"""

from __future__ import annotations

import csv
import logging
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Collection, Iterator, Mapping, Protocol, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from voicereg.ingest import Roster
from voicereg.registry import Registry
from voicereg.roles import (LinkRun, SessionInput, Violation, link_sessions, professors_of,
                            relinked)
from voicereg.session import Centroid
from voicereg.verify import AmbiguousLink

log = logging.getLogger(__name__)

LOW_DISCRIMINABILITY = 0.5
DEFAULT_THRESHOLDS = tuple(np.round(np.arange(0.0, 1.001, 0.025), 3).tolist())
# No suspected merge is tolerated while tuning: a collision is fatal and
# fragmentation is not, so a threshold that buys linking quality with one
# suspected merge is not taken. The cost is known: the identity of a person in
# cover_test_exclude becomes suspect once it is linked correctly across enough
# modules, so budget 0 also keeps that person split. It used to be 1 for that
# reason; the pilot10 grid at budget 1 is kept in results/pilot10/budget1/.
DEFAULT_MAX_COLLISIONS = 0
EVERYONE_IS_NEW = 2.0  # no cosine reaches it

Signatures = dict[str, frozenset[str]]


# --------------------------------------------------------------------------
# Signatures
# --------------------------------------------------------------------------


def sessions_in(registry: Registry) -> set[str]:
    """Every session the registry has processed."""
    return {s for identity in registry for s in identity.sessions_seen}


def true_signatures(roster: Roster, session_ids: Collection[str]) -> Signatures:
    """Sessions each roster person belongs in; people with none are left out."""
    people = sorted({p for m in roster.modules for p in roster.people_in(m)})
    signatures = {p: frozenset(roster.attendance_vector(p, session_ids)) for p in people}
    return {p: s for p, s in signatures.items() if s}


def observed_signatures(registry: Registry, session_ids: Collection[str]) -> Signatures:
    """Sessions each identity was heard in; identities with none are left out."""
    wanted = set(session_ids)
    signatures = {i.code: frozenset(wanted.intersection(i.sessions_seen)) for i in registry}
    return {code: s for code, s in signatures.items() if s}


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def jaccard_matrix(rows: Signatures, columns: Signatures) -> np.ndarray:
    return np.array([[jaccard(a, b) for b in columns.values()] for a in rows.values()],
                    dtype=float).reshape(len(rows), len(columns))


@dataclass(frozen=True)
class Discriminability:
    n_people: int
    n_unique: int  # people whose attendance nobody else shares
    groups: tuple[tuple[str, ...], ...]  # people with identical attendance
    # Share of all pairs of people whose merging detect_collisions() could
    # notice, once both have been heard in all their sessions.
    detectable_merges: float
    # The same for suspect_collisions(), among pairs without excluded people.
    suspectable_merges: float

    @property
    def fraction(self) -> float:
        return self.n_unique / self.n_people if self.n_people else 0.0


def _without(signatures: Signatures, codes: Collection[str]) -> Signatures:
    return {p: s for p, s in signatures.items() if p not in codes}


def uncovered_pair_counts(signatures: Signatures) -> tuple[int, int]:
    """(pairs of people whose joint attendance fits no single one, all pairs).

    The first is how many merges of two people the covering test can reveal
    once both have been heard in all their sessions: its power.
    """
    pairs, cover = list(combinations(signatures.values(), 2)), set(signatures.values())
    return sum(not any(s.issuperset(a | b) for s in cover) for a, b in pairs), len(pairs)


def _uncovered_pairs(signatures: Signatures) -> float:
    """Share of pairs of people whose joint attendance fits no single one."""
    uncovered, pairs = uncovered_pair_counts(signatures)
    return uncovered / pairs if pairs else 0.0


def roster_discriminability(roster: Roster,
                            session_ids: Collection[str] | None = None) -> Discriminability:
    """How many people the roster can tell apart, and how many collisions it
    could reveal. Warns if either is low: the scores then mean little."""
    ids = roster.session_modules if session_ids is None else session_ids
    by_signature: dict[frozenset[str], list[str]] = defaultdict(list)
    truth = true_signatures(roster, ids)
    for person, signature in truth.items():
        by_signature[signature].append(person)
    cover = _without(truth, roster.cover_test_exclude)
    result = Discriminability(
        n_people=sum(map(len, by_signature.values())),
        n_unique=sum(len(g) == 1 for g in by_signature.values()),
        groups=tuple(tuple(g) for g in by_signature.values() if len(g) > 1),
        detectable_merges=_uncovered_pairs(truth),
        suspectable_merges=_uncovered_pairs(cover),
    )
    if result.fraction < LOW_DISCRIMINABILITY:
        log.warning(
            "LOW DISCRIMINABILITY: only %d of %d people have a unique attendance signature. "
            "Confusing people who share one is invisible to this evaluation, so its scores "
            "are optimistic.", result.n_unique, result.n_people)
    if result.detectable_merges < LOW_DISCRIMINABILITY:
        log.warning(
            "COLLISIONS MOSTLY INVISIBLE: the roster could reveal only %.0f%% of possible merges "
            "of two people. Zero detected collisions does not mean zero collisions.",
            100 * result.detectable_merges)
    return result


# --------------------------------------------------------------------------
# 1. Attendance
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class AttendanceReport:
    mean_jaccard: float             # over matched pairs
    mean_jaccard_all_people: float  # same total, but a missed person counts as 0
    pairs: tuple[tuple[str, str, float], ...]  # (identity, person, Jaccard)
    unmatched_identities: tuple[str, ...]
    unmatched_people: tuple[str, ...]

    @property
    def person_scores(self) -> dict[str, float]:
        """Everybody's Jaccard, 0 if unmatched. Their mean is mean_jaccard_all_people."""
        return {**dict.fromkeys(self.unmatched_people, 0.0), **{p: score for _, p, score in self.pairs}}


def evaluate_by_attendance(registry: Registry, roster: Roster,
                           session_ids: Collection[str]) -> AttendanceReport:
    """Best one-to-one correspondence between identities and roster people.

    Where people share a signature, which of them an identity is paired
    with is arbitrary; the score is not affected.
    """
    observed = observed_signatures(registry, session_ids)
    truth = true_signatures(roster, session_ids)
    scores = jaccard_matrix(observed, truth)
    codes, people = list(observed), list(truth)
    pairs = tuple(
        (codes[i], people[j], float(scores[i, j]))
        for i, j in zip(*linear_sum_assignment(scores, maximize=True))
        if scores[i, j] > 0
    )
    total = sum(score for *_, score in pairs)
    matched_codes, matched_people = {c for c, *_ in pairs}, {p for _, p, _ in pairs}
    return AttendanceReport(
        mean_jaccard=total / len(pairs) if pairs else 0.0,
        mean_jaccard_all_people=total / len(people) if people else 0.0,
        pairs=pairs,
        unmatched_identities=tuple(c for c in codes if c not in matched_codes),
        unmatched_people=tuple(p for p in people if p not in matched_people),
    )


# --------------------------------------------------------------------------
# 2. Collisions
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Collision:
    code: str
    sessions: tuple[str, ...]
    modules: tuple[str, ...]


def suspect_collisions(registry: Registry, roster: Roster) -> list[Collision]:
    """Like detect_collisions, but ignoring who the roster lists in
    `cover_test_exclude`. Without such codes the two are the same.

    This is a weaker claim. An identity found here and not there may be a
    merge, or may be the excluded person, whose own identity is expected
    here as soon as it is heard in enough modules. Use it to tune and to
    decide what to listen to, never as a count of proven errors.
    """
    return detect_collisions(registry, roster, exclude=roster.cover_test_exclude)


def detect_collisions(registry: Registry, roster: Roster,
                      exclude: Collection[str] = ()) -> list[Collision]:
    """Identities heard in a set of sessions that no single person attended.

    Each one is certainly two or more people merged (or a visitor who is
    not on the roster). The reverse does not hold: merging two people of
    the same module looks normal, so the count is a lower bound.
    """
    truth = _without(true_signatures(roster, sessions_in(registry)), exclude)
    return [
        Collision(i.code, tuple(i.sessions_seen),
                  tuple(sorted({roster.session_modules[s] for s in i.sessions_seen})))
        for i in registry
        if not any(signature.issuperset(i.sessions_seen) for signature in truth.values())
    ]


# --------------------------------------------------------------------------
# 3. Fragmentation
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FragmentationReport:
    n_fragmented: int   # people with more than one identity
    factor: float       # identities per person found; 1 is ideal
    identities_of: Mapping[str, tuple[str, ...]]  # people found -> their identities


def detect_fragmentation(registry: Registry, roster: Roster) -> FragmentationReport:
    """Give every identity to the person it matches best, and count people
    who received several.

    When people share a signature they tie; ties go to whoever has the
    fewest identities so far, so three voices of three indistinguishable
    people count as three whole people, not as one in three pieces.
    """
    ids = sessions_in(registry)
    observed, truth = observed_signatures(registry, ids), true_signatures(roster, ids)
    scores, people = jaccard_matrix(observed, truth), list(truth)
    owned: dict[str, list[str]] = {p: [] for p in people}
    for code, row in zip(observed, scores):
        tied = [people[j] for j in np.flatnonzero(row == row.max())]
        owned[min(tied, key=lambda p: (len(owned[p]), p))].append(code)
    found = {p: tuple(codes) for p, codes in owned.items() if codes}
    return FragmentationReport(
        n_fragmented=sum(len(codes) > 1 for codes in found.values()),
        factor=len(observed) / len(found) if found else 0.0,
        identities_of=found,
    )


# --------------------------------------------------------------------------
# 4. Headcount
# --------------------------------------------------------------------------


class ClusteredSession(Protocol):
    """SessionInput and SessionRecord both qualify."""

    @property
    def session_id(self) -> str: ...
    @property
    def centroids(self) -> Sequence[Centroid]: ...


@dataclass(frozen=True)
class HeadcountReport:
    mae: float
    exact_rate: float
    bias: float  # mean(estimated - expected); negative = too few voices
    per_session: tuple[tuple[str, int, int], ...]  # (session, estimated, expected)


def evaluate_headcount(sessions: Sequence[ClusteredSession], roster: Roster) -> HeadcountReport:
    """Voices found per session against people enrolled. Expect a negative
    bias even from perfect clustering: nobody hears a silent student."""
    if not sessions:
        raise ValueError("need at least one session")
    rows = tuple((s.session_id, len(s.centroids), roster.expected_headcount(s.session_id))
                 for s in sessions)
    errors = np.array([estimated - expected for _, estimated, expected in rows])
    return HeadcountReport(float(np.abs(errors).mean()), float((errors == 0).mean()),
                           float(errors.mean()), rows)


# --------------------------------------------------------------------------
# 5. Professor
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ModuleProfessor:
    module_id: str
    known: tuple[str, ...]     # roster codes
    inferred: tuple[str, ...]  # registry codes, empty if none was inferred
    # There is one, and each fits some professor of the module as well as
    # it fits anybody. Finding fewer than the roster lists is not an error:
    # the others may not have taught yet.
    consistent: bool
    verifiable: bool           # nobody else has the professors' attendance


@dataclass(frozen=True)
class ProfessorReport:
    accuracy: float | None  # over verifiable modules; None if there are none
    consistency: float      # over all modules; optimistic
    modules: tuple[ModuleProfessor, ...]


def evaluate_professor(registry: Registry, roster: Roster) -> ProfessorReport:
    """Are each module's inferred professors really professors of it? ANY
    of them will do, since several may share a module.

    Judged by attendance, as everything here. A student who takes only that
    module attends exactly what the professors do, and then a wrong answer
    cannot be told from a right one. Such modules count towards
    `consistency` but not towards `accuracy`.
    """
    ids = sessions_in(registry)
    truth, observed = true_signatures(roster, ids), observed_signatures(registry, ids)
    rows = []
    for module_id in sorted({roster.session_modules[s] for s in ids}):
        known = tuple(roster.professors_of(module_id))
        inferred = tuple(p.code for p in professors_of(registry, module_id))
        fits = [{p: jaccard(observed[code], s) for p, s in truth.items()} for code in inferred]
        rows.append(ModuleProfessor(
            module_id, known, inferred,
            consistent=bool(fits) and all(max(f[p] for p in known) == max(f.values()) for f in fits),
            verifiable=not any(s == truth[known[0]] for p, s in truth.items() if p not in known),
        ))
    checked = [r.consistent for r in rows if r.verifiable]
    return ProfessorReport(
        accuracy=float(np.mean(checked)) if checked else None,
        consistency=float(np.mean([r.consistent for r in rows])) if rows else 0.0,
        modules=tuple(rows),
    )


# --------------------------------------------------------------------------
# 5b. By role, and the one-module rule for professors
# --------------------------------------------------------------------------


def roster_roles(roster: Roster) -> dict[str, str]:
    """Each roster code's role, from the ROSTER, never from talk-time:
    so a split by it measures recognition, not role inference."""
    roles = {s: "student" for m in roster.modules.values() for s in m.students}
    roles.update({p: "professor" for m in roster.modules.values() for p in m.professors})
    return roles


@dataclass(frozen=True)
class RoleReport:
    """Attendance and fragmentation split by roster role. A mean over an
    empty group is None, never 0. The Jaccard means are over people
    scored (missed ones count as 0); identities per person are over people
    found, as FragmentationReport.factor is, so their group sizes differ."""

    mean_jaccard_professors: float | None
    mean_jaccard_students: float | None
    n_professors_scored: int
    n_students_scored: int
    identities_per_professor: float | None
    identities_per_student: float | None
    n_professors_found: int
    n_students_found: int


def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if values else None


def evaluate_by_role(attendance: AttendanceReport, fragmentation: FragmentationReport,
                     roster: Roster) -> RoleReport:
    """Split evaluate_by_attendance() and detect_fragmentation() by role.
    Adds nothing to them: the overall means are these, weighted by size."""
    roles = roster_roles(roster)
    scores = attendance.person_scores
    jaccard = {r: [s for p, s in scores.items() if roles[p] == r] for r in ("professor", "student")}
    pieces = {r: [len(c) for p, c in fragmentation.identities_of.items() if roles[p] == r]
              for r in ("professor", "student")}
    return RoleReport(
        mean_jaccard_professors=_mean(jaccard["professor"]),
        mean_jaccard_students=_mean(jaccard["student"]),
        n_professors_scored=len(jaccard["professor"]),
        n_students_scored=len(jaccard["student"]),
        identities_per_professor=_mean(pieces["professor"]),
        identities_per_student=_mean(pieces["student"]),
        n_professors_found=len(pieces["professor"]),
        n_students_found=len(pieces["student"]),
    )


def run_violations(run: LinkRun) -> tuple[Violation, ...]:
    """Every match record_session() refused for giving a professor a
    second module, over the whole walk. Codes are REGISTRY identities,
    not roster people, though both look like P001."""
    return tuple(v for r in run.records for v in r.violations)


# --------------------------------------------------------------------------
# 6. Threshold sweep
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SweepPoint:
    threshold: float
    mean_jaccard: float
    mean_jaccard_all_people: float
    n_collisions: int            # proven by the roster
    n_collisions_suspected: int  # what the budget applies to, see suspect_collisions
    n_fragmented: int
    fragmentation_factor: float
    n_identities: int


def threshold_sweep(history: Sequence[SessionInput], roster: Roster,
                    thresholds: Sequence[float] = DEFAULT_THRESHOLDS, *,
                    use_cohort: bool = True) -> list[SweepPoint]:
    """Relink `history` (in date order) at each threshold and score it.

    This takes the stored session centroids, not stored similarity scores.
    Scores saved from one run cannot simply be re-thresholded: another
    threshold puts other people in the registry after the first session, so
    every later comparison is different. Replaying is exact, and needs
    neither audio nor encoder.

    Never pass held-back sessions: the threshold is tuned on this.

    No re-linking round: it would let the last sessions rewrite how the
    first ones were linked, and every score would contain the future.
    """
    points = []
    with quiet_linking():
        for t in thresholds:
            run = link_sessions(history, threshold=t, use_cohort=use_cohort, relink=False,
                                professor_counts=roster.professor_counts())
            points.append(_sweep_point(t, run, roster))
    return points


def relink_sweep(run: LinkRun, roster: Roster,
                 thresholds: Sequence[float] = DEFAULT_THRESHOLDS) -> list[SweepPoint]:
    """Score one re-linking round of `run` at each threshold, to tune it.

    As in threshold_sweep, `run` must hold tuning sessions only. Re-linking
    itself sees similarities and inferred roles, never the roster: the
    roster only says which threshold did best.
    """
    with quiet_linking():
        return [_sweep_point(t, relinked(run, threshold=t), roster) for t in thresholds]


def _sweep_point(threshold: float, run: LinkRun, roster: Roster) -> SweepPoint:
    attendance = evaluate_by_attendance(run.registry, roster, [r.session_id for r in run.records])
    fragmentation = detect_fragmentation(run.registry, roster)
    return SweepPoint(
        threshold=float(threshold),
        mean_jaccard=attendance.mean_jaccard,
        mean_jaccard_all_people=attendance.mean_jaccard_all_people,
        n_collisions=len(detect_collisions(run.registry, roster)),
        n_collisions_suspected=len(suspect_collisions(run.registry, roster)),
        n_fragmented=fragmentation.n_fragmented,
        fragmentation_factor=fragmentation.factor,
        n_identities=len(run.registry),
    )


def choose_threshold(points: Sequence[SweepPoint], max_collisions: int = DEFAULT_MAX_COLLISIONS) -> float:
    """The operating point: best Jaccard where SUSPECTED collisions stay
    within `max_collisions`.

    If the roster excludes somebody from the covering test, linking that
    person correctly may use up one unit of the budget: at the default of 0,
    a threshold that does so does not qualify.

    Collisions are unrecoverable and fragmentation is not, so a threshold
    qualifies only if it and every higher one have at most `max_collisions`;
    a lucky zero in the middle of a bad region does not count. Equal scores
    go to the higher threshold, as merges within a module are never suspected.
    """
    return max(_within_budget(points, max_collisions),
               key=lambda p: (p.mean_jaccard_all_people, p.threshold)).threshold


def choose_most_merging(points: Sequence[SweepPoint], max_collisions: int = DEFAULT_MAX_COLLISIONS) -> float:
    """The other end of the trade: the fewest identities the same budget
    allows, whatever that does to Jaccard. Equal counts go to the higher
    threshold. For re-linking only, see relink_sweep."""
    return min(_within_budget(points, max_collisions),
               key=lambda p: (p.n_identities, -p.threshold)).threshold


def _within_budget(points: Sequence[SweepPoint], max_collisions: int) -> list[SweepPoint]:
    safe: list[SweepPoint] = []
    for p in sorted(points, key=lambda p: -p.threshold):
        if p.n_collisions_suspected > max_collisions:
            break
        safe.append(p)
    if not safe:
        raise ValueError("collisions never drop to the allowed level; sweep higher thresholds")
    return safe


# --------------------------------------------------------------------------
# 7. Everything together, with and without the cohort
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Evaluation:
    n_identities: int
    attendance: AttendanceReport
    collisions: tuple[Collision, ...]
    suspected: tuple[Collision, ...]
    fragmentation: FragmentationReport
    headcount: HeadcountReport
    professor: ProfessorReport
    by_role: RoleReport
    violations: tuple[Violation, ...]


@dataclass(frozen=True, eq=False)
class Arm:
    threshold: float | None  # None for the baseline
    run: LinkRun
    evaluation: Evaluation
    sweep: tuple[SweepPoint, ...] = field(default=(), repr=False)


def evaluate_run(run: LinkRun, roster: Roster) -> Evaluation:
    ids = [r.session_id for r in run.records]
    attendance = evaluate_by_attendance(run.registry, roster, ids)
    fragmentation = detect_fragmentation(run.registry, roster)
    return Evaluation(
        n_identities=len(run.registry),
        attendance=attendance,
        collisions=tuple(detect_collisions(run.registry, roster)),
        suspected=tuple(suspect_collisions(run.registry, roster)),
        fragmentation=fragmentation,
        headcount=evaluate_headcount(run.records, roster),
        professor=evaluate_professor(run.registry, roster),
        by_role=evaluate_by_role(attendance, fragmentation, roster),
        violations=run_violations(run),
    )


def baseline_run(history: Sequence[SessionInput]) -> LinkRun:
    """No linking at all: every voice of every session is a new identity."""
    with quiet_linking():
        return link_sessions(history, threshold=EVERYONE_IS_NEW, relink=False)


def cohort_ablation(history: Sequence[SessionInput], roster: Roster,
                    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
                    threshold: float | None = None) -> dict[str, Arm]:
    """Evaluate with the module cohort, without it, and without any linking.

    Each arm gets its own operating point unless `threshold` is given: the
    cohort changes how many candidates compete, so one shared threshold
    would favour whichever arm it was tuned for. Only the candidate set
    differs; the one-module rule for professors applies to both, and neither
    re-links afterwards (see threshold_sweep). Check roster_discriminability() before trusting
    any of it.
    """
    arms: dict[str, Arm] = {}
    for name, use_cohort in (("with cohort", True), ("without cohort", False)):
        sweep = tuple(threshold_sweep(history, roster, thresholds, use_cohort=use_cohort))
        t = choose_threshold(sweep) if threshold is None else threshold
        with quiet_linking():
            run = link_sessions(history, threshold=t, use_cohort=use_cohort, relink=False,
                                professor_counts=roster.professor_counts())
        arms[name] = Arm(t, run, evaluate_run(run, roster), sweep)
    baseline = baseline_run(history)
    arms["baseline"] = Arm(None, baseline, evaluate_run(baseline, roster))
    return arms


@contextmanager
def quiet_linking() -> Iterator[None]:
    """A sweep links everything dozens of times; its per-match messages
    describe experiments, not results."""
    logger = logging.getLogger("voicereg.roles")
    before, logger.disabled = logger.disabled, True
    try:
        yield
    finally:
        logger.disabled = before


# --------------------------------------------------------------------------
# Links for a human (verify pairs)
# --------------------------------------------------------------------------


def ambiguous_links(run: LinkRun, roster: Roster, encoder: str, threshold: float,
                    min_jaccard: float = 0.5, band: float = 0.05) -> list[AmbiguousLink]:
    """Voice pairs the roster cannot settle, for `voicereg verify pairs`.

    no_roster_match     the identity fits nobody's attendance (Jaccard below
                        `min_jaccard`): its loosest link, or, if heard only
                        once, its nearest voice in another session
    possible_collision  impossible attendance: its least similar two voices
                        from different modules
    near_threshold      a voice whose nearest earlier voice scores within
                        `band` of the threshold, linked or not
    """
    voices = [(r.session_id, r.module_id, v, run.registry.merged_into.get(code, code))
              for r in run.records for v, code in enumerate(r.codes)]
    if not voices:
        return []
    vectors = np.stack([c.vector for r in run.records for c in r.centroids]).astype(float)
    sims = vectors @ vectors.T
    order = {r.session_id: k for k, r in enumerate(run.records)}
    when = np.array([order[v[0]] for v in voices])
    members: dict[str, list[int]] = defaultdict(list)
    for i, v in enumerate(voices):
        members[v[3]].append(i)

    links: list[AmbiguousLink] = []

    def add(i: int, j: int, reason: str, severity: float) -> None:
        (sa, _, va, _), (sb, _, vb, _) = voices[i], voices[j]
        links.append(AmbiguousLink(encoder, sa, va, sb, vb, reason, round(float(severity), 4)))

    truth = true_signatures(roster, list(order))
    observed = observed_signatures(run.registry, list(order))
    for code, row in zip(observed, jaccard_matrix(observed, truth)):
        if row.max() >= min_jaccard:
            continue
        mine = members[code]
        if len(mine) > 1:  # each voice's best link to an earlier one; take the weakest
            best = [max(mine[:k], key=lambda j, i=i: sims[i, j]) for k, i in enumerate(mine) if k]
            i, j = min(zip(mine[1:], best), key=lambda pair: sims[pair])
        else:
            i = mine[0]
            elsewhere = np.flatnonzero(when != when[i])
            if elsewhere.size == 0:
                continue
            j = int(elsewhere[sims[i, elsewhere].argmax()])
        add(j, i, "no_roster_match", 1 - row.max())

    for collision in detect_collisions(run.registry, roster):
        mine = members[collision.code]
        across = [(i, j) for i in mine for j in mine if i < j and voices[i][1] != voices[j][1]]
        if across:
            i, j = min(across, key=lambda pair: sims[pair])
            add(i, j, "possible_collision", 1 - sims[i, j])

    for i in range(len(voices)):
        earlier = np.flatnonzero(when < when[i])
        if earlier.size:
            j = int(earlier[sims[i, earlier].argmax()])
            distance = abs(sims[i, j] - threshold)
            if distance <= band:
                add(j, i, "near_threshold", 1 - distance)
    return links


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------


def summary_rows(arms: Mapping[str, Arm]) -> list[dict[str, object]]:
    rows = []
    for name, arm in arms.items():
        e = arm.evaluation
        rows.append({
            "arm": name,
            "threshold": arm.threshold,
            "mean_jaccard_matched": round(e.attendance.mean_jaccard, 4),
            "mean_jaccard_all_people": round(e.attendance.mean_jaccard_all_people, 4),
            "identities": e.n_identities,
            "identities_without_person": len(e.attendance.unmatched_identities),
            "people_without_identity": len(e.attendance.unmatched_people),
            "collisions_detected": len(e.collisions),
            "collisions_suspected": len(e.suspected),
            "people_fragmented": e.fragmentation.n_fragmented,
            "identities_per_person": round(e.fragmentation.factor, 4),
            "headcount_mae": round(e.headcount.mae, 4),
            "headcount_exact_rate": round(e.headcount.exact_rate, 4),
            "headcount_bias": round(e.headcount.bias, 4),
            "professor_accuracy": e.professor.accuracy,
            "professor_modules_verifiable": sum(m.verifiable for m in e.professor.modules),
            "professor_consistency": round(e.professor.consistency, 4),
            "collision_codes": " ".join(c.code for c in e.collisions),
            "professor_modules_total": len(e.professor.modules),
            **_role_columns(e.by_role),
            "n_professor_rule_violations": len(e.violations),
            "professor_rule_codes": ";".join(sorted({v.code for v in e.violations})),
        })
    return rows


def _role_columns(r: RoleReport) -> dict[str, object]:
    def rounded(x: float | None) -> float | None:
        return None if x is None else round(x, 4)
    return {
        "mean_jaccard_professors": rounded(r.mean_jaccard_professors),
        "mean_jaccard_students": rounded(r.mean_jaccard_students),
        "n_professors_scored": r.n_professors_scored,
        "n_students_scored": r.n_students_scored,
        "identities_per_professor": rounded(r.identities_per_professor),
        "identities_per_student": rounded(r.identities_per_student),
        "n_professors_found": r.n_professors_found,
        "n_students_found": r.n_students_found,
    }


def format_summary(arms: Mapping[str, Arm]) -> str:
    """Metrics down, arms across, for the terminal."""
    rows = summary_rows(arms)
    lines = []
    for key in rows[0]:
        cells = ["-" if r[key] in (None, "") else str(r[key]) for r in rows]
        lines.append(f"{key:30s}" + "".join(f"{c:>16s}" for c in cells))
    return "\n".join(lines)


def write_summary(path: Path, arms: Mapping[str, Arm]) -> None:
    _write_csv(path, summary_rows(arms))


def write_sweep(path: Path, arms: Mapping[str, Arm]) -> None:
    _write_csv(path, [{"arm": name, **vars(p)} for name, arm in arms.items() for p in arm.sweep])


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


PANELS = (
    ("mean_jaccard_all_people", "Mean Jaccard\n(missed person = 0)"),
    ("n_collisions_suspected", "Suspected\ncollisions"),
    ("fragmentation_factor", "Identities\nper person"),
)
ARM_COLOURS = ("#2a78d6", "#eb6834")  # checked for colour-blind separation and contrast
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def plot_sweep(path: Path, arms: Mapping[str, Arm], title: str = "Threshold sweep") -> None:
    """One panel per measure over a shared threshold axis (their units
    differ), one line per arm, a dot at each arm's operating point."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    swept = {name: arm for name, arm in arms.items() if arm.sweep}
    fig = Figure(figsize=(7, 7.5), layout="constrained", facecolor="white")
    axes = fig.subplots(len(PANELS), 1, sharex=True)
    for ax, (column, label) in zip(axes, PANELS):
        for (name, arm), colour in zip(swept.items(), ARM_COLOURS):
            ax.plot([p.threshold for p in arm.sweep], [getattr(p, column) for p in arm.sweep],
                    color=colour, linewidth=2, label=name, clip_on=False, zorder=2.5)
            here = next((p for p in arm.sweep if p.threshold == arm.threshold), None)
            if here is not None:
                ax.plot(here.threshold, getattr(here, column), "o", color=colour, markersize=9,
                        markeredgecolor="white", markeredgewidth=2, zorder=3, clip_on=False)
        ax.set_ylabel(label, color=MUTED)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    axes[0].set_ylim(0, 1.05)
    axes[1].yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, frameon=False,
                   labelcolor=INK, borderaxespad=0.2, borderpad=0)
    fig.suptitle(title, color=INK, fontweight="bold")
    axes[-1].set_xlabel("Matching threshold (cosine similarity); dots mark the operating points",
                        color=MUTED)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
