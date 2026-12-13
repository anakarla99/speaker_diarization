"""Grid runner: {encoder} x {cohort prior on/off} x {utterance length cap}.

One tidy CSV, one row per cell, with the encoder's measured size repeated
on each of its rows.

TIME ORDER. Every cell starts from an empty registry and walks the sessions
in date order. A voice is compared only with voices from earlier sessions,
and nothing decided for a session is revised afterwards: no re-linking.
Never score against a registry that was filled first. It would already
contain the sessions being scored, and the future ones too.

  dev run   tunes the threshold on bootstrap, scores validation
  --final   tunes it on bootstrap + validation, scores the final split, once

TRUTH. EER, accuracy, precision and recall need to know who each voice is.
That comes from hand-tagged label tracks (ingest.load_label_track), matched
to each encoder's voices by time, so no encoder grades itself. Without
tags these columns are empty; the roster-based ones are always filled.
"""

from __future__ import annotations

import csv
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Collection, Iterable, Mapping, Sequence

import numpy as np

from voicereg.encoders import SpeakerEncoder
from voicereg.evaluate import (
    DEFAULT_THRESHOLDS,
    choose_threshold,
    detect_collisions,
    detect_fragmentation,
    evaluate_by_attendance,
    evaluate_headcount,
    evaluate_professor,
    quiet_linking,
    threshold_sweep,
)
from voicereg.extract import (
    SessionEmbeddings,
    WindowParams,
    extract_sessions,
    l2_normalise,
    vad_folder,
)
from voicereg.ingest import Roster, Segment, SessionMeta, Splits, load_label_track
from voicereg.roles import LinkRun, SessionInput, lead_is_professor, link_sessions
from voicereg.session import Centroid, cluster_session, owned_spans, uninterrupted_runs

log = logging.getLogger(__name__)

GRID_ENCODERS = ("res2net", "ecapa512", "resnet34", "eres2net", "campplus", "ecapa1024")
LENGTH_CAPS: tuple[float | None, ...] = (1.0, 3.0, 10.0, 30.0, None)  # seconds; None = full
MIN_TAGGED_S = 3.0  # a voice needs this much tagged speech to be given a person
N_BOOTSTRAP = 500
SEED = 0

SIZE_COLUMNS = (
    "architecture", "training_data", "embedding_dim", "params", "macs_3s", "flops_3s",
    "state_dict_bytes", "cpu_threads", "cpu_rtf", "cpu_rtf_std", "cpu_peak_rss_mb",
    "cpu_peak_delta_mb", "gpu_rtf", "gpu_rtf_std", "gpu_peak_mb", "cpu_name", "gpu_name",
)

Truth = Mapping[str, Sequence[Segment]]  # session_id -> hand-tagged segments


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
# Truth: who each voice really is
# --------------------------------------------------------------------------


def tagged_people(segments: Sequence[Segment]) -> set[str]:
    """People with enough tagged speech in a session to be looked for."""
    seconds: Counter[str] = Counter()
    for s in segments:
        seconds[s.person] += s.end_s - s.start_s
    return {p for p, t in seconds.items() if t >= MIN_TAGGED_S}


def name_voices(session: EncodedSession, segments: Sequence[Segment]) -> tuple[str | None, ...]:
    """The person tagged for most of each voice's tagged time, or None if
    too little was tagged or nobody has more than half."""
    left, right = owned_spans(session.windows.starts, session.windows.ends)
    out: list[str | None] = []
    for k in range(len(session.centroids)):
        mine = session.labels == k
        seconds: Counter[str] = Counter()
        for s in segments:
            shared = np.minimum(right[mine], s.end_s) - np.maximum(left[mine], s.start_s)
            seconds[s.person] += float(np.clip(shared, 0, None).sum())
        person, most = seconds.most_common(1)[0] if seconds else (None, 0.0)
        out.append(person if most >= MIN_TAGGED_S and most > seconds.total() / 2 else None)
    return tuple(out)


def load_truth(labels_dir: Path, metas: Iterable[SessionMeta], roster: Roster) -> dict[str, list[Segment]]:
    """Label tracks of the given sessions; sessions without one are left out."""
    truth = {}
    for m in metas:
        path = Path(labels_dir) / f"{m.session_id}.txt"
        if path.exists():
            truth[m.session_id] = load_label_track(path)
            strangers = {s.person for s in truth[m.session_id]} - roster.people_in(m.module_id)
            if strangers:
                raise ValueError(f"{path.name}: {sorted(strangers)} not on the roster of {m.module_id}")
    return truth


# --------------------------------------------------------------------------
# EER: the encoder's scores, no threshold
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Trials:
    """Voices of the scored sessions against people heard EARLIER."""

    scores: np.ndarray
    probes: np.ndarray    # true person of each voice
    claimed: np.ndarray   # person it was compared with

    @property
    def genuine(self) -> np.ndarray:
        return self.probes == self.claimed


def verification_trials(sessions: Sequence[SessionInput], names: Sequence[Sequence[str | None]],
                        scored: Collection[str], use_cohort: bool) -> Trials:
    """Walk the sessions in the order given; compare first, then remember.

    The people here are the true ones, so one wrong link does not corrupt
    later trials: this measures the encoder, not the linking. The cohort
    prior keeps only people already heard in the module, or everybody if it
    is new, like matching.candidates_for.
    """
    heard: dict[str, list[np.ndarray]] = defaultdict(list)
    cohorts: dict[str, set[str]] = defaultdict(set)
    rows: list[tuple[float, str, str]] = []
    for session, people in zip(sessions, names, strict=True):
        cohort = cohorts[session.module_id]
        voices = [(c.vector, p) for c, p in zip(session.centroids, people, strict=True) if p]
        if session.session_id in scored:
            candidates = sorted(cohort if use_cohort and cohort else heard)
            rows += [(float(max(v @ old for old in heard[c])), p, c)
                     for v, p in voices for c in candidates]
        for v, p in voices:
            heard[p].append(v)
            cohort.add(p)
    scores, probes, claimed = zip(*rows) if rows else ((), (), ())
    return Trials(np.array(scores, dtype=float), np.array(probes, dtype=str),
                  np.array(claimed, dtype=str))


def equal_error_rate(scores: np.ndarray, genuine: np.ndarray,
                     weights: np.ndarray | None = None) -> float:
    """Where false accepts and false rejects are equally frequent,
    interpolated between scores. NaN without trials of both kinds."""
    weights = np.ones(len(scores)) if weights is None else weights
    w_genuine, w_impostor = weights * genuine, weights * ~genuine
    if w_genuine.sum() == 0 or w_impostor.sum() == 0:
        return float("nan")
    values, at = np.unique(scores, return_inverse=True)
    # Threshold k accepts scores >= values[k]; the last one accepts nothing.
    rejected = np.concatenate([[0], np.cumsum(np.bincount(at, w_genuine, len(values)))])
    refused = np.concatenate([[0], np.cumsum(np.bincount(at, w_impostor, len(values)))])
    miss, false_accept = rejected / rejected[-1], 1 - refused / refused[-1]
    gap = miss - false_accept  # rises from -1 to 1
    k = int(np.argmax(gap >= 0))
    share = -gap[k - 1] / (gap[k] - gap[k - 1])
    return float(miss[k - 1] + share * (miss[k] - miss[k - 1]))


def eer_interval(trials: Trials, n: int = N_BOOTSTRAP, seed: int = SEED) -> tuple[float, float]:
    """95% bootstrap interval, resampling PEOPLE. Trials of one person are
    not independent, so resampling trials would look far too certain."""
    people, index = np.unique(np.concatenate([trials.probes, trials.claimed]), return_inverse=True)
    if len(people) < 2:
        return float("nan"), float("nan")
    probe, claimed = index[:len(trials.probes)], index[len(trials.probes):]
    genuine = trials.genuine
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        times = rng.multinomial(len(people), np.full(len(people), 1 / len(people))).astype(float)
        weights = np.where(genuine, times[probe], times[probe] * times[claimed])
        values.append(equal_error_rate(trials.scores, genuine, weights))
    values = np.array(values)[~np.isnan(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    low, high = np.quantile(values, (0.025, 0.975))
    return float(low), float(high)


# --------------------------------------------------------------------------
# Linking decisions: encoder + threshold + registry
# --------------------------------------------------------------------------


def decision_metrics(run: LinkRun, names: Sequence[Sequence[str | None]],
                     scored: Collection[str]) -> dict[str, object]:
    """Judge every decision with what was known when it was made.

    An identity belongs to whoever most of its EARLIER tagged voices are.
    Linking a voice is correct if that is its person; calling it new is
    correct if its person had not been heard. Links to an identity with no
    tagged voice yet, or a tied one, cannot be judged and are only counted.
    """
    owners: dict[str, Counter[str]] = defaultdict(Counter)
    codes_seen: set[str] = set()
    heard: set[str] = set()
    n = correct = linked = linked_right = returning = unjudged = 0
    for record, people in zip(run.records, names, strict=True):
        if record.session_id in scored:
            for code, person in zip(record.codes, people, strict=True):
                if person is None:
                    continue
                if code in codes_seen:
                    top = owners[code].most_common(2)
                    if not top or (len(top) == 2 and top[0][1] == top[1][1]):
                        unjudged += 1
                        continue
                    right = top[0][0] == person
                    linked += 1
                    linked_right += right
                else:
                    right = person not in heard
                n += 1
                correct += right
                returning += person in heard
        codes_seen.update(record.codes)
        for code, person in zip(record.codes, people):
            if person is not None:
                owners[code][person] += 1
                heard.add(person)
    owned = [c for c in owners.values() if c]
    pieces = Counter(person for c in owned for person in c)
    return {
        "accuracy": _ratio(correct, n),
        "precision": _ratio(linked_right, linked),
        "recall": _ratio(linked_right, returning),
        "n_voices_judged": n,
        "n_voices_unjudged": unjudged,
        # Over the whole walk, from the tags.
        "collision_rate_tagged": _ratio(sum(len(c) > 1 for c in owned), len(owned)),
        "fragmentation_rate_tagged": _ratio(sum(k > 1 for k in pieces.values()), len(pieces)),
    }


def roster_metrics(run: LinkRun, roster: Roster) -> dict[str, object]:
    """State of the registry after the last session, judged by attendance."""
    attendance = evaluate_by_attendance(run.registry, roster, [r.session_id for r in run.records])
    fragmentation = detect_fragmentation(run.registry, roster)
    n_collisions = len(detect_collisions(run.registry, roster))
    return {
        "mean_jaccard_matched": attendance.mean_jaccard,
        "mean_jaccard_all_people": attendance.mean_jaccard_all_people,
        "n_identities": len(run.registry),
        "n_collisions_detected": n_collisions,  # a lower bound, see evaluate.py
        "collision_rate_roster": _ratio(n_collisions, len(run.registry)),
        "fragmentation_rate_roster": _ratio(fragmentation.n_fragmented,
                                            len(fragmentation.identities_of)),
    }


def label_free_metrics(run: LinkRun, roster: Roster, scored: Collection[str]) -> dict[str, object]:
    """Role inference and headcount judged by the roster, without any tags.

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


def run_cells(encoder: str, sessions: Iterable[EncodedSession], roster: Roster, truth: Truth, *,
              tune_ids: Collection[str], scored_ids: Collection[str],
              caps: Sequence[float | None] = LENGTH_CAPS,
              thresholds: Sequence[float] = DEFAULT_THRESHOLDS) -> list[dict[str, object]]:
    """All cells of one encoder. The sessions may come in any order.

    Each cell has its own threshold, tuned on `tune_ids`: cap and cohort
    both shift the scores, and a shared one would favour whichever cell it
    came from.
    """
    tune_ids, scored_ids = set(tune_ids), set(scored_ids)
    if tune_ids & scored_ids:
        raise ValueError("a session cannot both tune the threshold and be scored")
    walk = in_date_order(sessions)
    if {s.meta.session_id for s in walk} != tune_ids | scored_ids:
        raise ValueError("sessions must be exactly those tuned on and those scored")

    names = [name_voices(s, truth.get(s.meta.session_id, ())) for s in walk]
    wanted = found = 0  # tagged people who should have, and do have, a voice of their own
    for s, people in zip(walk, names):
        if s.meta.session_id in scored_ids:
            tagged = tagged_people(truth.get(s.meta.session_id, ()))
            wanted, found = wanted + len(tagged), found + len(tagged & set(people))

    # Session by session: is the top talker any professor of the module?
    leads = [lead_is_professor(s.centroids, people, roster, s.meta.module_id)
             for s, people in zip(walk, names) if s.meta.session_id in scored_ids]
    leads = [right for right in leads if right is not None]

    rows = []
    for cap in caps:
        history = [SessionInput(s.meta.session_id, s.meta.module_id, capped_centroids(s, cap))
                   for s in walk]
        long_enough = [cap is None or c.total_seconds >= cap
                       for s in walk if s.meta.session_id in scored_ids for c in s.centroids]
        for use_cohort in (False, True):
            tuning = [h for h in history if h.session_id in tune_ids]
            threshold = choose_threshold(
                threshold_sweep(tuning, roster, thresholds, use_cohort=use_cohort))
            with quiet_linking():
                run = link_sessions(history, threshold=threshold, use_cohort=use_cohort,
                                    relink=False, professor_counts=roster.professor_counts())
            trials = verification_trials(history, names, scored_ids, use_cohort)
            low, high = eer_interval(trials)
            rows.append({
                "encoder": encoder,
                "cohort_prior": "on" if use_cohort else "off",
                "length_cap_s": "full" if cap is None else f"{cap:g}",
                "eer": equal_error_rate(trials.scores, trials.genuine),
                "eer_low": low,
                "eer_high": high,
                "n_genuine": int(trials.genuine.sum()),
                "n_impostor": int((~trials.genuine).sum()),
                "threshold": threshold,
                **decision_metrics(run, names, scored_ids),
                "people_found_rate": _ratio(found, wanted),
                "role_accuracy": _ratio(sum(leads), len(leads)),
                "n_roles_judged": len(leads),
                **label_free_metrics(run, roster, scored_ids),
                "voices_reaching_cap": float(np.mean(long_enough)),
                **roster_metrics(run, roster),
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


def run_grid(encoders: Sequence[str], splits: Splits, roster: Roster, *, labels_dir: Path,
             sizes_csv: Path, out_csv: Path, params: WindowParams, cache_dir: Path, device: str,
             load_encoder: Callable[[str], SpeakerEncoder], final: bool = False,
             caps: Sequence[float | None] = LENGTH_CAPS) -> list[dict[str, object]]:
    """Run every cell and write `out_csv`.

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
    truth = load_truth(labels_dir, metas, roster)
    _check_truth(truth, metas, Path(labels_dir), final)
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
        cells = run_cells(name, sessions, roster, truth, caps=caps,
                          tune_ids={m.session_id for m in tune},
                          scored_ids={m.session_id for m in scored})
        rows += [{"scored_split": "final" if final else "validation", **cell, **sizes[name]}
                 for cell in cells]
        write_rows(partial, rows)
        log.info("%s: %d cells done", name, len(cells))
    if not rows:
        raise RuntimeError("no encoder could be run; nothing written")
    partial.replace(out_csv)
    return rows


def _check_truth(truth: Truth, metas: Sequence[SessionMeta], labels_dir: Path, final: bool) -> None:
    """Earlier sessions need tags too: they say who had already been heard."""
    untagged = [m.session_id for m in metas if not truth.get(m.session_id)]
    if not untagged:
        return
    if final:
        raise ValueError(f"no label track in {labels_dir} for {', '.join(untagged)}; tag them "
                         "before spending the only final run")
    log.warning("NO LABEL TRACK in %s for %d of %d sessions (%s). EER, accuracy, precision and "
                "recall are empty without tags, and unreliable if only some sessions have them: "
                "a returning person whose earlier sessions are untagged counts as new.",
                labels_dir, len(untagged), len(metas), ", ".join(untagged))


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
