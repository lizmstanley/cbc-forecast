from dataclasses import replace

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from cbc_forecast.model import fit
from cbc_forecast.model.data import CountYear, Inputs
from cbc_forecast.model.fit import REGULARIZATION_C, Model
from cbc_forecast.model.permutation import WEATHER, fit_predict, measure_tests
from cbc_forecast.model.report import UngroupedSpeciesError
from cbc_forecast.model.validate import (
    HeldOutYear,
    add_candidate,
    brier,
    leave_one_year_out,
    score,
)

YEARS = 50
WATER = "open_water"
NOISE = "noise"
GROUPS = {
    "Snow Bunting": "ground feeders",
    "Common Goldeneye": "waterfowl",
    "Gadwall": "dabblers",
}


def _counts(seed: int = 6) -> list[CountYear]:
    """Made-up years where Snow Bunting follows snow depth, Common Goldeneye follows open water,
    and Gadwall is found at random. Mallard is found every year. One year has no weather and
    one has no open water value."""
    rng = np.random.default_rng(seed)
    counts = []
    for i in range(YEARS):
        snow, water = float(rng.uniform(0, 12)), float(rng.uniform(0, 1))
        inputs = Inputs(
            low_f=float(rng.normal(10, 8)),
            high_f=float(rng.normal(25, 8)),
            mean_wind_mph=float(rng.uniform(2, 20)),
            precip_in=float(rng.exponential(0.05)),
            snow_depth_in=snow,
            freezing_degree_days=float(rng.uniform(0, 250)),
            participants=int(rng.integers(30, 120)),
            count_year=1966 + i,
        )
        found = {"Mallard"}
        if rng.random() < 1 / (1 + np.exp(-(snow - 6) * 1.2)):
            found.add("Snow Bunting")
        if rng.random() < 1 / (1 + np.exp(-(water - 0.5) * 12)):
            found.add("Common Goldeneye")
        if rng.random() < 0.5:
            found.add("Gadwall")
        values = {WATER: water, NOISE: float(rng.normal())}
        counts.append(CountYear(1966 + i, frozenset(found), inputs, values))
    counts[12] = replace(counts[12], inputs=None)
    counts[30] = replace(counts[30], candidates={NOISE: counts[30].candidates[NOISE]})
    return counts


def _change(held_out: list[HeldOutYear], species: str, before: str, after: str) -> float:
    """Brier score with `after`'s chance minus with `before`'s: each "weather", "without", or a
    candidate's name."""

    def chance(name: str) -> float:
        return brier(
            held_out,
            species,
            lambda h, s: (
                h.chance(s)
                if name == "weather"
                else h.chance_without_weather(s)
                if name == "without"
                else h.with_candidates[name][s]
            ),
        )

    return chance(after) - chance(before)


def _scikit_learn_fit() -> Pipeline:
    """The model's fit, run to the minimum."""
    regression = LogisticRegression(C=REGULARIZATION_C, tol=1e-12, max_iter=10_000)
    return make_pipeline(StandardScaler(), regression)


def test_the_batched_fit_matches_the_scikit_learn_fit() -> None:
    rng = np.random.default_rng(3)
    design = rng.normal(size=(4, 40, 3)) * [1.0, 10.0, 0.1]
    design[3, :, 1] = 7.0
    found = (rng.random((4, 40)) < 0.4).astype(np.float64)
    target = rng.normal(size=(4, 3))

    chances = fit_predict(design, np.ones((4, 40)), found, target)

    expected = [
        _scikit_learn_fit().fit(design[p], found[p]).predict_proba(target[p : p + 1])[0, 1]
        for p in range(4)
    ]
    assert chances == pytest.approx(expected, abs=1e-6)


def test_unused_row_slots_do_not_change_the_fit() -> None:
    rng = np.random.default_rng(4)
    design = rng.normal(size=(1, 30, 2))
    found = (rng.random((1, 30)) < 0.5).astype(np.float64)
    weights = np.ones((1, 30))
    weights[0, 20:] = 0.0
    padded = design.copy()
    padded[0, 20:] = 1e6

    assert fit_predict(padded, weights, found, design[:, 0]) == pytest.approx(
        fit_predict(design[:, :20], weights[:, :20], found[:, :20], design[:, 0])
    )


def _tight_fit(features: np.ndarray, found: np.ndarray) -> Pipeline:
    return _scikit_learn_fit().fit(features, found)


def test_real_changes_match_leave_one_year_out_with_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The model stops at scikit-learn's default tolerance, a little short of the minimum the
    # batched fit reaches, so this fits it to the same minimum.
    monkeypatch.setattr(fit, "_fit_species", _tight_fit)
    counts = _counts()
    species = Model(counts).modeled
    held_out = leave_one_year_out(counts)
    validation = {s.species: s for s in score(held_out, species).species}

    tests = measure_tests(counts, species, GROUPS, [WATER])

    weather = {t.group: t for t in tests if t.measure == WEATHER}
    for s in species:
        expected = validation[s].brier_model - validation[s].brier_without_weather
        assert weather[GROUPS[s]].brier_change == pytest.approx(expected, abs=1e-8)
    uses_weather = {s for s in species if weather[GROUPS[s]].passes}
    with_water = add_candidate(held_out, counts, WATER, uses_weather, set(species) - uses_weather)
    water = {t.group: t for t in tests if t.measure == WATER}
    for s in species:
        version = "weather" if s in uses_weather else "without"
        expected = _change(with_water, s, version, WATER)
        assert water[GROUPS[s]].brier_change == pytest.approx(expected, abs=1e-8)


def test_measures_pass_only_for_the_groups_they_predict() -> None:
    counts = _counts()
    species = Model(counts).modeled

    tests = measure_tests(counts, species, GROUPS, [WATER, NOISE])

    passed = {(t.measure, t.group) for t in tests if t.passes}
    assert passed == {(WEATHER, "ground feeders"), (WATER, "waterfowl")}
    goldeneye = next(t for t in tests if (t.measure, t.group) == (WATER, "waterfowl"))
    assert (goldeneye.species, goldeneye.share_beaten, goldeneye.p_value) == (1, 1.0, 1 / 201)
    assert goldeneye.brier_change < goldeneye.shuffled_median


def test_the_shuffles_repeat_run_to_run() -> None:
    counts = _counts()
    species = Model(counts).modeled

    first = measure_tests(counts, species, GROUPS, [NOISE])

    assert first == measure_tests(counts, species, GROUPS, [NOISE])


def test_every_species_needs_a_group() -> None:
    counts = _counts()

    with pytest.raises(UngroupedSpeciesError) as error:
        measure_tests(counts, Model(counts).modeled, {"Gadwall": "dabblers"}, [])

    assert error.value.species == ("Common Goldeneye", "Snow Bunting")
