"""Link the cached lecture sessions once and save the registry for live_mic.py.

    python scripts/save_registry.py [--config ...] [--encoder ...] [--threshold ...]

Links one existing grid cell (cohort prior on, full length, budget 0) exactly
as run_cells() does, at the threshold that cell already chose, read from its
grid CSV. Nothing is tuned and nothing is extracted: a session missing from
the cache stops the script.

Writes to results/live/ (gitignored; centroids are biometric templates):
  registry.json + registry.npz  the registry, Registry.save()
  identity_names.json           registry code -> roster code it pairs with by
                                attendance, role, modules, Jaccard; or null
  build.json                    encoder, threshold and window settings, so
                                live_mic.py embeds with the same encoder
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from voicereg.config import PROJECT_ROOT, load_settings
from voicereg.encoders import resolve_name
from voicereg.evaluate import evaluate_run, quiet_linking, roster_roles
from voicereg.experiment import encode, in_date_order
from voicereg.extract import WindowParams, cache_key, cache_path, load_cached
from voicereg.ingest import load_roster, load_sessions_index, make_splits, validate_data
from voicereg.roles import SessionInput, link_sessions

OUT_DIR = PROJECT_ROOT / "results" / "live"
COHORT, CAP, BUDGET = "on", "full", 0
DEFAULT_CONFIG = "configs/pilot13.yaml"
DEFAULT_GRID = "results/pilot13/experiments_run1_interrupted.csv"


def grid_row(path: Path, encoder: str) -> dict[str, str] | None:
    if not path.exists():
        return None
    with path.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["encoder"] == encoder and r["cohort_prior"] == COHORT
                and r["length_cap_s"] == CAP and int(r["max_collisions"]) == BUDGET]
    return rows[0] if len(rows) == 1 else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--encoder", default="res2net")
    ap.add_argument("--threshold", type=float, default=None,
                    help="default: the one the grid CSV chose for this cell")
    ap.add_argument("--grid-csv", default=DEFAULT_GRID, help="where to read the chosen threshold")
    args = ap.parse_args()

    settings = load_settings(Path(args.config))
    encoder = resolve_name(args.encoder)
    params = WindowParams(settings.window_s, settings.hop_s, settings.min_speech)
    row = grid_row(PROJECT_ROOT / args.grid_csv, encoder)
    if args.threshold is not None:
        threshold, source = args.threshold, "--threshold"
    elif row is not None:
        threshold, source = float(row["threshold"]), args.grid_csv
    else:
        raise SystemExit(f"no {encoder}/cohort {COHORT}/cap {CAP}/budget {BUDGET} row in {args.grid_csv}; "
                         "pass --threshold or --grid-csv")

    sessions_yaml = settings.sessions_dir / "sessions.yaml"
    roster_yaml = settings.sessions_dir / "roster.yaml"
    validate_data(sessions_yaml, roster_yaml)
    roster = load_roster(roster_yaml, sessions_yaml)
    splits = make_splits(load_sessions_index(sessions_yaml))
    metas = [*splits.bootstrap, *splits.validation]  # the final split stays held back
    key = cache_key(encoder, params)
    cached = {m.session_id: load_cached(cache_path(settings.cache_dir, encoder, m.session_id), key,
                                        m.session_id) for m in metas}
    missing = [sid for sid, w in cached.items() if w is None]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(metas)} sessions are not cached for {encoder}; "
                         f"NOT extracting. Missing: {', '.join(missing)}")

    print(f"{args.config}: {len(metas)} sessions, {encoder}, cohort {COHORT}, cap {CAP}, "
          f"threshold {threshold} from {source}. Clustering...")
    walk = in_date_order(encode(m, cached[m.session_id]) for m in metas)
    history = [SessionInput(s.meta.session_id, s.meta.module_id, s.centroids) for s in walk]
    with quiet_linking():
        run = link_sessions(history, threshold=threshold, use_cohort=True, relink=False,
                            professor_counts=roster.professor_counts())
    evaluation = evaluate_run(run, roster)

    if row is not None and math.isclose(threshold, float(row["threshold"])):
        same = (len(run.registry) == int(row["n_identities"]) and math.isclose(
            evaluation.attendance.mean_jaccard_all_people, float(row["mean_jaccard_all_people"]),
            abs_tol=5e-7))
        print(f"  grid row reproduced: {'yes' if same else 'NO, inputs differ from the grid run'}")

    roles = roster_roles(roster)
    modules_of = {p: sorted(m for m, r in roster.modules.items() if p in r.students or p in r.professors)
                  for p in roles}
    pairs = {code: (person, score) for code, person, score in evaluation.attendance.pairs}
    names = {}
    for identity in run.registry:
        if identity.code in pairs:
            person, score = pairs[identity.code]
            names[identity.code] = {"roster_code": person, "role": roles[person],
                                    "modules": modules_of[person], "jaccard": round(score, 6)}
        else:
            names[identity.code] = None

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run.registry.save(OUT_DIR / "registry.json")
    (OUT_DIR / "identity_names.json").write_text(json.dumps(names, indent=2), encoding="utf-8")
    (OUT_DIR / "build.json").write_text(json.dumps({
        "config": args.config, "encoder": encoder, "threshold": threshold, "threshold_from": source,
        "cohort_prior": COHORT, "length_cap_s": CAP, "max_collisions": BUDGET,
        "window_s": params.length_s, "hop_s": params.hop_s, "min_speech": params.min_speech,
        "n_sessions": len(metas),
    }, indent=2), encoding="utf-8")

    paired = [s for _, _, s in evaluation.attendance.pairs]
    print(f"  {len(run.registry)} identities, {len(paired)} paired with a roster person, "
          f"mean pairing Jaccard {np.mean(paired):.3f}" if paired else "  nobody paired")
    print(f"Wrote {OUT_DIR / 'registry.json'} (+ .npz), identity_names.json, build.json")


if __name__ == "__main__":
    main()
