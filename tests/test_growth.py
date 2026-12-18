"""Before/after tests: synthetic voices, no audio and no encoder."""

from __future__ import annotations

import csv
import datetime as dt
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import voicereg.experiment as ex
import voicereg.growth as gr
from voicereg.ingest import ModuleRoster, Roster, SessionMeta, make_splits
from voicereg.registry import Registry
from voicereg.session import Centroid

DIM = 64
N = 5  # sessions per module: 3 bootstrap, 1 validation, 1 final
THRESHOLDS = tuple(np.round(np.arange(0.2, 1.0, 0.1), 2))
OLD = {"A": ("P001", ["S001", "S002"]), "B": ("P002", ["S001", "S003"]),
       "C": ("P003", ["S002", "S003"])}
NEW = {"D": ("P004", ["S001", "S004"])}  # S001 bridges old and new


def roster(modules, exclude=frozenset()) -> Roster:
    return Roster(modules={m: ModuleRoster((p,), frozenset(s)) for m, (p, s) in modules.items()},
                  session_modules={f"{m}{i}": m for i in range(1, N + 1) for m in modules},
                  cover_test_exclude=frozenset(exclude))


def dataset(modules, exclude=frozenset()) -> gr.Dataset:
    r = roster(modules, exclude)
    metas = [SessionMeta(s, m, dt.date(2026, 9, int(s[1:])), Path(f"{s}.wav"))
             for s, m in r.session_modules.items()]
    return gr.Dataset(make_splits(metas), r)


BEFORE, AFTER = dataset(OLD), dataset({**OLD, **NEW})


def sessions(data: gr.Dataset, noise: float = 0.3, seed: int = 0) -> list[ex.EncodedSession]:
    """One centroid per enrolled person per session; the professor talks most."""
    rng = np.random.default_rng(seed)
    people = sorted({p for m in data.roster.modules for p in data.roster.people_in(m)})
    voice = {p: rng.standard_normal(DIM) for p in people}
    out = []
    for m in [*data.splits.bootstrap, *data.splits.validation]:
        (prof,) = data.roster.professors_of(m.module_id)
        centroids = []
        for p in sorted(data.roster.people_in(m.module_id)):
            v = voice[p] + noise * rng.standard_normal(DIM)
            centroids.append(Centroid((v / np.linalg.norm(v)).astype(np.float32), 10,
                                      600.0 if p == prof else 60.0, m.session_id))
        out.append(ex.EncodedSession(m, None, None, tuple(centroids)))
    return out


def cells(noise: float = 0.3, scores=None, after=AFTER):
    return gr.growth_cells("enc", sessions(after, noise), BEFORE, after, caps=(None,),
                           thresholds=THRESHOLDS, scores=scores)


# --------------------------------------------------------------------------
# The scoring view
# --------------------------------------------------------------------------


def test_scoring_view_keeps_only_the_given_sessions_and_cannot_match():
    r = Registry()
    a = r.add(np.ones(4), "A1", "A", "student")
    r.update(a.code, np.ones(4), "D1", "D")
    r.add(np.ones(4), "D2", "D", "professor")
    view = r.scoring_view({"A1": "A"})
    assert [(i.code, i.sessions_seen, i.modules) for i in view] == [(a.code, ["A1"], {"A"})]
    assert a.sessions_seen == ["A1", "D1"] and a.modules == {"A", "D"}  # original untouched
    with pytest.raises(ValueError):
        view.get(a.code).similarity(np.ones(4))  # no centroids


# --------------------------------------------------------------------------
# Nesting: what (a) needs to hold the scored set fixed
# --------------------------------------------------------------------------


def test_nested_datasets_pass():
    gr.check_nested(BEFORE, AFTER)


@pytest.mark.parametrize("change, message", [
    (lambda: dataset({**OLD, **NEW}, exclude={"S001"}), "cover_test_exclude"),
    (lambda: dataset({**OLD, "A": ("P001", ["S001"]), **NEW}), "module A"),
    (lambda: BEFORE, "adds no sessions"),
])
def test_unnested_datasets_are_refused(change, message):
    with pytest.raises(ValueError, match=message):
        gr.check_nested(BEFORE, change())


def test_a_session_that_changes_split_is_refused():
    moved = replace(AFTER.splits, bootstrap=AFTER.splits.bootstrap[1:],
                    validation=[AFTER.splits.bootstrap[0], *AFTER.splits.validation])
    with pytest.raises(ValueError, match="bootstrap"):
        gr.check_nested(BEFORE, gr.Dataset(moved, AFTER.roster))


# --------------------------------------------------------------------------
# The arms
# --------------------------------------------------------------------------


def test_before_arm_is_exactly_the_grid_on_the_before_dataset():
    rows = cells(noise=0.6)
    before_only = [s for s in sessions(AFTER, 0.6) if s.meta.session_id in BEFORE.walk_ids]
    grid = ex.run_cells("enc", before_only, BEFORE.roster, caps=(None,), tune_ids=BEFORE.tune_ids,
                        scored_ids={m.session_id for m in BEFORE.splits.validation},
                        thresholds=THRESHOLDS)
    assert len(rows) == len(grid) == 2
    for row, cell in zip(rows, grid):
        assert row["cohort_prior"] == cell["cohort_prior"]
        assert row["threshold_before"] == cell["threshold"]
        for m in gr.METRICS:
            assert row[f"{m}_before"] == pytest.approx(cell[m])


def test_every_arm_scores_the_same_people_on_the_same_sessions():
    scores: dict = {}
    rows = cells(scores=scores)
    people = set(ex.evaluate_by_attendance(Registry(), BEFORE.roster, BEFORE.walk_ids).person_scores)
    assert people == {"P001", "P002", "P003", "S001", "S002", "S003"}  # nobody only in D
    for by_arm in scores.values():
        assert set(by_arm) == set(gr.ARMS)
        assert all(set(s) == people for s in by_arm.values())
    assert all(r["n_sessions_scored"] == len(BEFORE.walk_ids) for r in rows)
    assert all(r["n_sessions_walked_after"] == len(AFTER.walk_ids) for r in rows)


def test_clean_voices_link_perfectly_with_or_without_the_new_module():
    for row in cells(noise=0.05):
        for arm in gr.ARMS:
            assert row[f"mean_jaccard_all_people_{arm}"] == pytest.approx(1.0)
            assert row[f"identities_per_person_{arm}"] == pytest.approx(1.0)


def test_same_threshold_arm_uses_the_before_threshold():
    for row in cells():
        assert row["threshold_after_same_threshold"] == row["threshold_before"]


def test_only_the_non_final_sessions_of_after_are_accepted():
    with pytest.raises(ValueError, match="non-final"):
        gr.growth_cells("enc", sessions(AFTER)[1:], BEFORE, AFTER, caps=(None,))


# --------------------------------------------------------------------------
# Differences, groups, power
# --------------------------------------------------------------------------


def test_differences_are_zero_when_nothing_changes_and_cover_every_block():
    scores = {"x": {}, "y": {}}
    cells(noise=0.05, scores=scores["x"])
    cells(noise=0.05, scores=scores["y"])
    resampling = ex.make_resampling(BEFORE.roster, BEFORE.walk_ids)
    rows = gr.growth_differences(scores, resampling, 1)
    assert {r["encoder"] for r in rows} == {"x", "y", gr.ALL}
    assert all(r["diff"] == pytest.approx(0) and r["diff_lo"] == pytest.approx(0) for r in rows)
    pooled = [r for r in rows if r["encoder"] == gr.ALL]
    assert len(pooled) == len(gr.CONTRASTS) * 2 and all(r["n_settings"] == 4 for r in pooled)


def test_bridging_people_attend_a_new_module():
    assert gr.bridging_people(BEFORE, AFTER) == {"S001"}


def test_covering_power_counts_pairs_by_hand():
    r = Roster(modules={"X": ModuleRoster(("P001",), frozenset({"S001", "S002"})),
                        "Y": ModuleRoster(("P002",), frozenset({"S002"}))},
               session_modules={"X1": "X", "X2": "X", "X3": "X", "Y1": "Y", "Y2": "Y", "Y3": "Y"},
               cover_test_exclude=frozenset({"S002"}))
    metas = [SessionMeta(s, m, dt.date(2026, 9, int(s[1:])), Path(s)) for s, m in r.session_modules.items()]
    row = gr.covering_power("q", gr.Dataset(make_splits(metas), r))
    # S002 attends everything, so covers every pair; without S002 only the
    # cross-module pairs (P001 or S001 with P002) are revealed.
    assert (row["pairs_all"], row["proven_revealable_all"]) == (6, 0)
    assert (row["pairs_all_without_excluded"], row["suspected_revealable_all"]) == (3, 2)
    assert (row["pairs_students"], row["proven_revealable_students"]) == (1, 0)


def test_run_growth_writes_four_files_and_no_single_person(tmp_path, monkeypatch):
    monkeypatch.setattr(gr, "encode_sessions", lambda metas, *a, **k: sessions(AFTER))
    out = tmp_path / "growth.csv"
    gr.run_growth(["x", "y"], BEFORE, AFTER, out_csv=out, params=None, cache_dir=tmp_path,
                  device="cpu", load_encoder=lambda n: None, caps=(None,), thresholds=THRESHOLDS)
    codes = {p for m in AFTER.roster.modules for p in AFTER.roster.people_in(m)}
    for suffix in ("", "_paired", "_groups", "_power"):
        path = out.with_name(f"growth{suffix}.csv")
        text = path.read_text(encoding="utf-8")
        assert not any(code in text for code in codes), suffix
        assert list(csv.DictReader(path.open(encoding="utf-8")))
    groups = list(csv.DictReader(out.with_name("growth_groups.csv").open(encoding="utf-8")))
    assert {(g["group"], g["n_people"]) for g in groups} >= {
        ("everyone", "6"), ("also_in_new_modules", "1"), ("only_in_old_modules", "5")}


def test_cli_refuses_datasets_that_are_not_nested(tmp_path):
    import yaml
    from typer.testing import CliRunner

    from voicereg.cli import app

    configs = []
    for name, modules, exclude in (("before", OLD, []), ("after", {**OLD, **NEW}, ["S002"])):
        audio = tmp_path / name
        audio.mkdir()
        r = roster(modules)
        (audio / "sessions.yaml").write_text(yaml.safe_dump({"sessions": [
            {"session_id": s, "module_id": m, "date": f"2026-09-0{s[1:]}", "audio_file": f"{s}.wav"}
            for s, m in r.session_modules.items()]}))
        (audio / "roster.yaml").write_text(yaml.safe_dump({
            "modules": {m: {"professors": [p], "students": s} for m, (p, s) in modules.items()},
            **({"cover_test_exclude": exclude} if exclude else {})}))
        config = tmp_path / f"{name}.yaml"
        config.write_text(yaml.safe_dump({
            "audio": {"sessions_dir": str(audio)}, "window": {"length_s": 3.0, "hop_s": 1.5},
            "models_dir": str(tmp_path), "cache_dir": str(tmp_path / "cache"),
            "results_dir": str(tmp_path / f"results_{name}")}))
        configs.append(config)
    result = CliRunner().invoke(app, ["growth", "--before", str(configs[0]), "--config",
                                      str(configs[1]), "--encoders", "cam++", "--device", "cpu"])
    assert result.exit_code == 1
    assert "cover_test_exclude" in result.output
    assert not (tmp_path / "results_after" / "growth.csv").exists()
