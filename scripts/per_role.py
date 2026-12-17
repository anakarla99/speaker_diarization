"""Per-role breakdown of ONE existing grid cell per config, run once.

No tuning, no sweep, no extraction: the threshold is read from the CSV that
the grid already wrote, and embeddings come from the cache or the script
stops. The cell is linked again exactly as run_cells() links it, and the
columns it shares with that CSV are checked against it, so a mismatch means
the inputs changed, not that this breakdown is wrong.

    python scripts/per_role.py
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

from voicereg.config import load_settings
from voicereg.evaluate import Arm, evaluate_run, quiet_linking, summary_rows
from voicereg.experiment import encode, in_date_order, label_free_metrics, roster_metrics
from voicereg.extract import WindowParams, cache_key, cache_path, load_cached
from voicereg.ingest import load_roster, load_sessions_index, make_splits, validate_data
from voicereg.roles import SessionInput, link_sessions

ENCODER = "res2net"   # smallest of the grid, fully cached for both configs
COHORT, CAP, BUDGET = "on", "full", 0
CELLS = (  # config, CSV whose threshold is reused
    ("configs/pilot10.yaml", "results/pilot10/experiments.csv"),
    ("configs/pilot13.yaml", "results/pilot13/experiments_run1_interrupted.csv"),
)
OUT = Path("results/per_role.csv")
# Grid columns that this run must reproduce.
CHECKED = ("threshold", "mean_jaccard_matched", "mean_jaccard_all_people", "n_identities",
           "identities_per_person", "fragmentation_rate_roster", "n_collisions_detected",
           "professor_accuracy_roster", "professor_modules_verifiable")
# Depends on the roster's cover_test_exclude, which pilot10 had when its grid ran.
EXCLUSION_DEPENDENT = ("n_collisions_suspected",)


def grid_row(path: str) -> dict[str, str]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["encoder"] == ENCODER and r["cohort_prior"] == COHORT
                and r["length_cap_s"] == CAP and int(r["max_collisions"]) == BUDGET]
    if len(rows) != 1:
        raise SystemExit(f"{path}: expected one {ENCODER}/{COHORT}/{CAP}/budget {BUDGET} row, got {len(rows)}")
    return rows[0]


def same(a: object, b: str) -> bool:
    if b == "" or a is None:
        return (a is None or a == "") and b == ""
    # The grid CSV keeps 6 decimals: equal means equal once rounded like it.
    return math.isclose(float(a), float(b), rel_tol=0, abs_tol=5e-7)


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; not overwriting it")
    out_rows = []
    for config, grid_csv in CELLS:
        settings = load_settings(Path(config))
        params = WindowParams(settings.window_s, settings.hop_s, settings.min_speech)
        sessions_yaml = settings.sessions_dir / "sessions.yaml"
        roster_yaml = settings.sessions_dir / "roster.yaml"
        validate_data(sessions_yaml, roster_yaml)
        roster = load_roster(roster_yaml, sessions_yaml)
        splits = make_splits(load_sessions_index(sessions_yaml))
        metas = [*splits.bootstrap, *splits.validation]
        key = cache_key(ENCODER, params)
        encoded = []
        for m in metas:
            windows = load_cached(cache_path(settings.cache_dir, ENCODER, m.session_id), key, m.session_id)
            if windows is None:
                raise SystemExit(f"{config}: {m.session_id} not cached for {ENCODER}; NOT extracting")
            encoded.append(encode(m, windows))
        walk = in_date_order(encoded)
        history = [SessionInput(s.meta.session_id, s.meta.module_id, s.centroids) for s in walk]

        expected = grid_row(grid_csv)
        threshold = float(expected["threshold"])
        with quiet_linking():
            run = link_sessions(history, threshold=threshold, use_cohort=True, relink=False,
                                professor_counts=roster.professor_counts())

        scored = {m.session_id for m in splits.validation}
        again = {"threshold": threshold, **roster_metrics(run, roster),
                 **label_free_metrics(run, roster, scored)}
        bad = [c for c in CHECKED if not same(again[c], expected[c])]
        print(f"{config}: {len(metas)} sessions, {ENCODER}, cohort {COHORT}, cap {CAP}, "
              f"threshold {threshold} from {grid_csv}")
        print(f"  reproduces {len(CHECKED) - len(bad)} of {len(CHECKED)} grid columns"
              + (f"; DIFFERS: {', '.join(f'{c} {again[c]} vs {expected[c]}' for c in bad)}" if bad else ""))
        for c in EXCLUSION_DEPENDENT:
            print(f"  {c}: now {again[c]}, grid {expected[c]} (roster cover_test_exclude "
                  f"now {sorted(roster.cover_test_exclude) or 'none'})")
        if bad:
            raise SystemExit("not reproduced; nothing written")

        evaluation = evaluate_run(run, roster)
        pairs = {code: person for code, person, _ in evaluation.attendance.pairs}
        for v in evaluation.violations:
            print(f"  refused: {v.session_id}: registry identity {v.code} "
                  f"(paired by attendance with {pairs.get(v.code, 'nobody')}): {v.reason}")
        row = summary_rows({"with cohort": Arm(threshold, run, evaluation)})[0]
        out_rows.append({"config": config, "encoder": ENCODER, "cohort_prior": COHORT,
                         "length_cap_s": CAP, "max_collisions": BUDGET, "threshold_from": grid_csv,
                         **row})

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(out_rows[0]))
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    sys.exit(main())
