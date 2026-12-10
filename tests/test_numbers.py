import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cbc_forecast.forecast.number_report import write_number_results
from cbc_forecast.forecast.numbers import StoredNumbers, fit_numbers, forecast_numbers
from cbc_forecast.model import permutation
from cbc_forecast.model.candidates import Candidate
from cbc_forecast.model.data import CountYear, Inputs
from cbc_forecast.model.numbers import (
    FREEZING,
    MIN_YEARS_COUNTED,
    RIDGE_ALPHA,
    NumberModel,
    error_range,
    group_total_tests,
    number_species,
    number_tests,
    range_coverage,
    ridge_fit_predict,
)
from cbc_forecast.model.permutation import WEATHER
from cbc_forecast.model.validate import folds

YEARS = 60
OPEN_WATER = "open_water"
OPEN_WATER_CANDIDATE = Candidate(OPEN_WATER, "open water")
GROUPS = {
    "Ring-billed Gull": "gulls",
    "Mallard": "waterfowl",
    "Gadwall": "waterfowl",
    "Common Goldeneye": "divers",
}


def _counts(seed: int = 11) -> list[CountYear]:
    """Made-up years where Ring-billed Gulls fall off with freezing degree-days and Common
    Goldeneyes rise with open water, a candidate measure the weather doesn't carry. Mallard and
    Gadwall numbers are noise."""
    rng = np.random.default_rng(seed)
    counts = []
    for i in range(YEARS):
        freezing = float(rng.uniform(0, 250))
        water = float(rng.uniform(0, 1))
        inputs = Inputs(
            low_f=float(rng.normal(10, 8)),
            high_f=float(rng.normal(25, 8)),
            mean_wind_mph=float(rng.uniform(2, 20)),
            precip_in=float(rng.exponential(0.05)),
            snow_depth_in=float(rng.uniform(0, 12)),
            freezing_degree_days=freezing,
            participants=int(rng.integers(30, 120)),
            count_year=1966 + i,
        )
        logs = {
            "Ring-billed Gull": 6 - 0.02 * freezing + rng.normal(0, 0.3),
            "Mallard": 6 + rng.normal(0, 0.5),
            "Gadwall": 1.5 + rng.normal(0, 0.8),
            "Common Goldeneye": 1 + 4 * water + rng.normal(0, 0.3),
        }
        numbers = {s: round(math.expm1(v)) for s, v in logs.items() if round(math.expm1(v)) > 0}
        counts.append(
            CountYear(inputs.count_year, frozenset(numbers), inputs, {OPEN_WATER: water}, numbers)
        )
    return counts


def _inputs(count: CountYear) -> Inputs:
    assert count.inputs is not None
    return count.inputs


def test_the_batched_ridge_fit_matches_scikit_learn() -> None:
    rng = np.random.default_rng(3)
    design = rng.normal(size=(3, 12, 4)) * [1, 10, 100, 0.1]
    values = rng.normal(size=(3, 12))
    target = rng.normal(size=(3, 4))
    weights = np.ones((3, 12))
    # Unused slots hold junk that must not reach the fit.
    weights[1, 9:] = 0.0
    design[1, 9:] = 1e6

    predicted = ridge_fit_predict(design, weights, values, target)

    for p, rows in enumerate((12, 9, 12)):
        pipeline = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
        pipeline.fit(design[p, :rows], values[p, :rows])
        assert predicted[p] == pytest.approx(pipeline.predict(target[p : p + 1])[0], abs=1e-9)


def test_species_need_numbers_on_enough_counts_with_inputs() -> None:
    inputs = _inputs(_counts()[0])
    with_inputs = [
        CountYear(1966 + i, frozenset(), inputs, {}, {"Mallard": 3} | ({"Smew": 1} if i else {}))
        for i in range(MIN_YEARS_COUNTED)
    ]
    # Smew's tenth count has no inputs, so it is fitted on 9.
    no_inputs = CountYear(1976, frozenset(), None, {}, {"Smew": 1})

    assert number_species([*with_inputs, no_inputs]) == ["Mallard"]


def test_held_out_numbers_match_the_number_model_fitted_without_the_year() -> None:
    counts = _counts()
    species = number_species(counts)

    held_out = number_tests(counts, species, GROUPS, [OPEN_WATER_CANDIDATE])

    for f in (0, 17, len(held_out.years) - 1):
        count, inputs, others = list(folds(counts))[f]
        assert held_out.years[f] == count.year
        with_weather = NumberModel(others, species).predict(inputs)
        without = NumberModel(others, species, use_weather=False).predict(inputs)
        # No group passes weather for Common Goldeneye, so the measure joins the version without.
        added = NumberModel(others, species, use_weather=False, candidate=OPEN_WATER).predict(
            inputs, count.candidates
        )
        for i, s in enumerate(species):
            assert held_out.with_weather[f, i] == pytest.approx(with_weather[s], abs=1e-9)
            assert held_out.without_weather[f, i] == pytest.approx(without[s], abs=1e-9)
            assert held_out.actual[f, i] == pytest.approx(math.log1p(count.numbers.get(s, 0)))
        goldeneye = species.index("Common Goldeneye")
        assert held_out.added[OPEN_WATER][f, goldeneye] == pytest.approx(
            added["Common Goldeneye"], abs=1e-9
        )


def test_a_stored_version_predicts_what_its_model_does() -> None:
    counts = _counts()
    species = number_species(counts)
    model = NumberModel(counts, species, use_weather=False, candidate=OPEN_WATER)
    future = replace(_inputs(counts[-1]), count_year=2026)

    stored = model.version().predict(future, model.recent_log_numbers(2026), {OPEN_WATER: 0.4})

    assert stored == model.predict(future, {OPEN_WATER: 0.4})
    assert len(stored) == len(species)


def test_a_circle_with_no_species_seen_often_enough_forecasts_no_numbers() -> None:
    counts = _counts()[: MIN_YEARS_COUNTED - 1]

    numbers = fit_numbers(counts, [OPEN_WATER_CANDIDATE], GROUPS)

    assert numbers.held_out.species == ()
    assert (
        forecast_numbers(
            StoredNumbers.of(numbers, 2026), replace(_inputs(counts[-1]), count_year=2026), {}
        )
        == {}
    )
    assert {t.group for t in numbers.group_totals} == set(GROUPS.values())


def test_measures_pass_for_numbers_only_in_the_groups_they_predict() -> None:
    counts = _counts()

    held_out = number_tests(counts, number_species(counts), GROUPS, [OPEN_WATER_CANDIDATE])

    passed = {(t.measure, t.group) for t in held_out.tests if t.passes}
    assert passed == {(WEATHER, "gulls"), (OPEN_WATER, "divers")}


def test_group_totals_pass_for_the_measure_that_moves_them() -> None:
    counts = _counts()

    tests = group_total_tests(counts, GROUPS, [OPEN_WATER_CANDIDATE])

    passed = {(t.measure, t.group) for t in tests if t.passes}
    assert {(FREEZING, "gulls"), (OPEN_WATER, "divers")} <= passed
    assert not any(group == "waterfowl" for _, group in passed)
    assert len(tests) == 3 * 3


def test_group_totals_run_enough_shuffles_for_their_family(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A smaller step makes the family's shuffle count depend on its size: 9 tests need 179.
    monkeypatch.setattr(permutation, "SHUFFLES_STEP", 20)

    tests = group_total_tests(_counts(), GROUPS, [OPEN_WATER_CANDIDATE])

    assert {t.shuffles for t in tests} == {179}
    assert (OPEN_WATER, "divers") in {(t.measure, t.group) for t in tests if t.passes}


def test_group_totals_test_a_candidate_only_for_its_own_groups() -> None:
    counts = _counts()
    scoped = Candidate(OPEN_WATER, "open water", frozenset({"divers"}))

    tests = group_total_tests(counts, GROUPS, [scoped])

    every = group_total_tests(counts, GROUPS, [OPEN_WATER_CANDIDATE])
    same = next(t for t in every if (t.measure, t.group) == (OPEN_WATER, "divers"))
    water = [(t.group, t.change, t.p_value) for t in tests if t.measure == OPEN_WATER]
    assert water == [("divers", same.change, same.p_value)]
    assert len(tests) == 3 + 3 + 1


def test_the_range_takes_the_10th_and_90th_percentile_errors() -> None:
    errors = np.arange(10.0)[:, None]

    low, high = error_range(errors)

    assert (low[0], high[0]) == pytest.approx((0.9, 8.1))
    # Left out in turn, 0, 1, 8, and 9 fall outside the others' range: 1 against 1.6 to 8.2.
    assert range_coverage(errors)[0] == pytest.approx(0.6)


def test_the_forecast_number_takes_the_added_measure_when_it_has_a_value() -> None:
    counts = _counts()
    numbers = fit_numbers(counts, [OPEN_WATER_CANDIDATE], GROUPS)
    future = replace(_inputs(counts[-1]), count_year=2026)

    open_lake = forecast_numbers(StoredNumbers.of(numbers, 2026), future, {OPEN_WATER: 0.9})
    frozen = forecast_numbers(StoredNumbers.of(numbers, 2026), future, {OPEN_WATER: 0.1})
    unknown = forecast_numbers(StoredNumbers.of(numbers, 2026), future, {})

    goldeneye = open_lake["Common Goldeneye"]
    assert goldeneye.added_input == OPEN_WATER
    assert goldeneye.typical > 10 * frozen["Common Goldeneye"].typical
    assert unknown["Common Goldeneye"].added_input is None
    log = math.log1p(goldeneye.typical)
    assert math.log1p(goldeneye.low) == pytest.approx(log + numbers.error_low["Common Goldeneye"])
    assert math.log1p(goldeneye.high) == pytest.approx(log + numbers.error_high["Common Goldeneye"])
    assert open_lake["Ring-billed Gull"].source == "weather"
    assert open_lake["Mallard"].source == "without_weather"


def test_number_results_hold_one_summary_row_per_species_and_test(tmp_path: Path) -> None:
    counts = _counts()
    numbers = fit_numbers(counts, [OPEN_WATER_CANDIDATE], GROUPS)

    write_number_results(tmp_path, numbers, counts, GROUPS)

    rows = (tmp_path / "numbers.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == (
        "species,group,years_seen,mse_model,mse_without_weather,mse_history,mse_selected,"
        "error_low,error_high,range_coverage,model,added_input"
    )
    assert [row.split(",")[0] for row in rows[1:]] == sorted(GROUPS)
    assert rows[1].endswith(",without_weather,open_water")
    tests = (tmp_path / "number_tests.csv").read_text(encoding="utf-8").splitlines()
    assert len(tests) == 1 + 3 * 2
    totals = (tmp_path / "group_total_tests.csv").read_text(encoding="utf-8").splitlines()
    assert totals[0].endswith(",passes")
    assert len(totals) == 1 + 3 * 3
    summary = json.loads((tmp_path / "numbers.json").read_text(encoding="utf-8"))
    assert summary["weather"] == {"groups_passed": ["gulls"], "species": 1}
    assert summary["candidates"] == {OPEN_WATER: {"groups_passed": ["divers"], "species": 1}}
    assert summary["species"] == len(GROUPS)
    assert summary["years_scored"] == YEARS - 1
