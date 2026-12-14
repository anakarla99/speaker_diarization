"""Interval tests: made-up scores, no voices at all."""

from __future__ import annotations

import numpy as np
import pytest

from voicereg.ingest import ModuleRoster, Roster
from voicereg.intervals import (
    Resampling,
    cell_intervals,
    describe,
    make_resampling,
    paired_differences,
)

# S001-S008 take one module each, S009 takes both A and B.
ROSTER = Roster(
    modules={m: ModuleRoster((f"P00{i}",), frozenset({f"S00{2 * i - 1}", f"S00{2 * i}"}
                                                     | ({"S009"} if m in "AB" else set())))
             for i, m in enumerate("ABCD", start=1)},
    session_modules={f"{m}{i}": m for m in "ABCD" for i in (1, 2)},
)
IDS = set(ROSTER.session_modules)
KEY = ("on", "full", 1)
PAIR = [("x", "y", "test")]


@pytest.fixture(scope="module")
def resampling() -> Resampling:
    return make_resampling(ROSTER, IDS)


def scores(resampling: Resampling, values) -> dict[str, float]:
    return dict(zip(resampling.people, np.asarray(values, dtype=float), strict=True))


def compare(resampling, x, y) -> dict[str, dict]:
    rows = paired_differences({"x": {KEY: scores(resampling, x)}, "y": {KEY: scores(resampling, y)}},
                              resampling, PAIR)
    return {r["resampled"]: r for r in rows if r["length_cap_s"] == "all"}


def test_draws_are_repeatable_and_cover_everybody(resampling):
    again = make_resampling(ROSTER, IDS)
    assert len(resampling.people) == 13
    for by, w in resampling.weights.items():
        assert w.shape == (2000, 13) and np.array_equal(w, again.weights[by])
    assert (resampling.weights["people"].sum(axis=1) == 13).all()


def test_people_interval_matches_a_plain_bootstrap(resampling):
    x = np.random.default_rng(1).random(13)
    low, high = resampling.interval(x)
    rng = np.random.default_rng(2)
    plain = np.percentile([x[rng.integers(0, 13, 13)].mean() for _ in range(20000)], [2.5, 97.5])
    assert (low, high) == pytest.approx(tuple(plain), abs=0.015)
    got = cell_intervals(scores(resampling, x), resampling)
    assert (got["jaccard_lo"], got["jaccard_hi"]) == (low, high) and low < x.mean() < high


def test_modules_are_drawn_whole_and_a_shared_person_weighs_the_average(resampling):
    w, at = resampling.weights["modules"], {p: i for i, p in enumerate(resampling.people)}
    assert np.array_equal(w[:, at["S001"]], w[:, at["P001"]])
    assert np.allclose(w[:, at["S009"]], (w[:, at["S001"]] + w[:, at["S003"]]) / 2)
    assert np.allclose(sum(w[:, at[f"P00{i}"]] for i in (1, 2, 3, 4)), 4)


def test_a_constant_gain_is_certain_when_paired_however_wide_each_interval_is(resampling):
    x = np.linspace(0, 0.8, 13)
    for r in compare(resampling, x, x + 0.1).values():
        assert r["diff"] == pytest.approx(0.1)
    by_modules = compare(resampling, x, x + 0.1)["modules"]
    assert (by_modules["diff_lo"], by_modules["diff_hi"]) == pytest.approx((0.1, 0.1))
    assert by_modules["verdict"] == "excludes 0"
    each = cell_intervals(scores(resampling, x), resampling)
    assert each["jaccard_hi"] - each["jaccard_lo"] > 0.2  # unpaired, 0.1 would be lost


def test_including_zero_is_said_plainly(resampling):
    x = np.full(13, 0.4)
    y = x + np.where(np.arange(13) % 2, 0.2, -0.2)
    rows = paired_differences({"x": {KEY: scores(resampling, x)}, "y": {KEY: scores(resampling, y)}},
                              resampling, PAIR)
    people = next(r for r in rows if r["resampled"] == "people")
    assert people["diff_lo"] < 0 < people["diff_hi"]
    assert people["verdict"] == "includes 0: not established"
    assert "NOT ESTABLISHED" in describe(rows)[0]
    assert len(describe(rows)) == 2 and len(rows) == 4  # average and one setting, two ways each


def test_which_classmate_has_which_score_changes_nothing(resampling):
    rng = np.random.default_rng(3)
    x, y = rng.random(13), rng.random(13)
    shuffled = y.copy()
    for group in resampling.ties:
        shuffled[list(group)] = rng.permutation(y[list(group)])
    before, after = compare(resampling, x, y), compare(resampling, x, shuffled)
    for by in before:
        for column in before[by]:
            if column.startswith(("jaccard", "diff")):
                assert before[by][column] == pytest.approx(after[by][column])
        assert before[by]["verdict"] == after[by]["verdict"]


def test_an_effect_that_depends_on_pairing_classmates_is_not_established(resampling):
    x = np.zeros(13)
    for group in resampling.ties:
        x[list(group)] = np.linspace(0, 0.9, len(group))
    r = compare(resampling, x, x + 0.05)
    assert r["people"]["diff_lo"] == pytest.approx(0.05)  # narrowest: the same gain for all
    assert r["people"]["diff_lo_widest"] < 0
    assert r["people"]["verdict"].startswith("includes 0 for some pairings")
    # Drawing modules moves classmates together, so it cannot depend on it.
    assert r["modules"]["diff_lo"] == pytest.approx(r["modules"]["diff_lo_widest"])


def test_settings_are_averaged_per_person_and_budgets_kept_apart(resampling):
    flat = lambda v: scores(resampling, np.full(13, v))  # noqa: E731
    x = {("on", "1", 1): flat(0.1), ("on", "3", 1): flat(0.3), ("on", "1", 0): flat(0.5)}
    y = {("on", "1", 1): flat(0.2), ("on", "3", 1): flat(0.6), ("on", "1", 0): flat(0.5)}
    rows = [r for r in paired_differences({"x": x, "y": y}, resampling, PAIR)
            if r["length_cap_s"] == "all" and r["resampled"] == "people"]
    assert [(r["max_collisions"], r["n_settings"]) for r in rows] == [(0, 1), (1, 2)]
    assert [r["diff"] for r in rows] == pytest.approx([0, 0.2])


def test_pairs_with_a_missing_encoder_are_left_out(resampling):
    assert paired_differences({"x": {KEY: scores(resampling, np.zeros(13))}}, resampling, PAIR) == []
