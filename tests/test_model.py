from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cbc_forecast.model.data import (
    WEATHER_TERMS,
    CountYear,
    FreezeByDnrIce,
    FreezeByIce,
    Inputs,
    freeze_by_dnr_ice,
)
from cbc_forecast.model.fit import (
    LogisticFit,
    Model,
    NoCountsError,
    NoHistoryError,
    SpeciesStatus,
    ValueRange,
    central_interval,
    limited,
    total_distribution,
)
from cbc_forecast.model.report import UngroupedSpeciesError, group_terms, write_results
from cbc_forecast.model.validate import leave_one_year_out, score

YEARS = 60
# The first year has no count before it to give recent found rates, so no fit uses it.
FITTED_YEARS = YEARS - 1


def _synthetic_counts(seed: int = 7) -> list[CountYear]:
    """Made-up years where Snow Bunting is found with deep snow and Wood Duck is not.

    Mallard is found every year, Smew in three years, Gadwall at random.
    """
    rng = np.random.default_rng(seed)
    counts = []
    for i in range(YEARS):
        snow = float(rng.uniform(0, 12))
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
        chance_bunting = 1 / (1 + np.exp(-(snow - 6) * 1.2))
        found = {"Mallard"}
        if rng.random() < chance_bunting:
            found.add("Snow Bunting")
        if rng.random() > chance_bunting:
            found.add("Wood Duck")
        if rng.random() < 0.5:
            found.add("Gadwall")
        if i in (3, 20, 41):
            found.add("Smew")
        counts.append(CountYear(inputs.count_year, frozenset(found), inputs))
    return counts


def _inputs(count: CountYear) -> Inputs:
    assert count.inputs is not None
    return count.inputs


def test_model_recovers_a_known_snow_effect() -> None:
    model = Model(_synthetic_counts())

    bunting = model.coefficients("Snow Bunting")
    duck = model.coefficients("Wood Duck")

    assert bunting["snow_depth_in"] > 0.5
    assert duck["snow_depth_in"] < -0.5
    other_terms = [t for t in WEATHER_TERMS if t != "snow_depth_in"]
    assert max(abs(bunting[t]) for t in other_terms) < bunting["snow_depth_in"] / 2


def test_species_outside_thresholds_get_their_found_rate() -> None:
    model = Model(_synthetic_counts())

    assert model.modeled == ["Gadwall", "Snow Bunting", "Wood Duck"]
    assert model.status("Mallard") is SpeciesStatus.NEAR_CERTAIN
    assert model.status("Smew") is SpeciesStatus.RARE
    assert model.frequencies == {"Mallard": 1.0, "Smew": 3 / FITTED_YEARS}


def test_prediction_moves_with_snow_and_sums_chances() -> None:
    counts = _synthetic_counts()
    model = Model(counts)
    shallow = replace(_inputs(counts[30]), snow_depth_in=0.0)
    deep = replace(_inputs(counts[30]), snow_depth_in=12.0)

    low_snow, high_snow = model.predict(shallow), model.predict(deep)

    assert high_snow.chances["Snow Bunting"] > 0.8 > 0.2 > low_snow.chances["Snow Bunting"]
    assert high_snow.expected_total == pytest.approx(sum(high_snow.chances.values()))
    assert high_snow.chances["Smew"] == 3 / FITTED_YEARS


@pytest.mark.parametrize("use_weather", [True, False], ids=["weather", "without"])
def test_a_stored_version_predicts_what_its_model_does(use_weather: bool) -> None:
    counts = _synthetic_counts()
    model = Model(counts, use_weather=use_weather)
    future = replace(_inputs(counts[-1]), count_year=2026)

    stored = model.version().predict(future, model.recent_found_rates(2026))

    assert stored == pytest.approx(model.predict(future).chances, rel=1e-12)
    assert list(stored) == list(model.predict(future).chances)


def test_a_chance_holds_an_added_measure_to_the_fitted_range() -> None:
    # Snow Bunting is found with more lake ice, from 0.2 to 0.8 on the fitted counts.
    counts = [
        replace(c, candidates={"ice": 0.8 if "Snow Bunting" in c.found else 0.2})
        for c in _synthetic_counts()
    ]
    model = Model(counts, use_weather=False, candidate="ice")
    future = replace(_inputs(counts[-1]), count_year=2026)

    def chance(ice: float) -> float:
        return model.predict(future, {"ice": ice}).chances["Snow Bunting"]

    assert chance(0.0) == pytest.approx(chance(0.2))
    assert chance(1.0) == pytest.approx(chance(0.8))
    assert chance(0.2) < chance(0.5) < chance(0.8)


def test_limited_values_take_the_nearer_end_of_their_range() -> None:
    ranges = {"ice": ValueRange(0.2, 0.8)}

    values = limited({"ice": 0.0, "snow": 40.0}, ranges)

    assert values == {"ice": 0.2, "snow": 40.0}
    assert limited({"ice": 0.9}, ranges) == {"ice": 0.8}
    assert limited({"ice": 0.5}, ranges) == {"ice": 0.5}


@pytest.mark.parametrize("log_odds", [-800.0, 800.0], ids=["far below", "far above"])
def test_a_stored_fit_gives_a_chance_at_extreme_inputs(log_odds: float) -> None:
    fit = LogisticFit((0.0,), (1.0,), (1.0,), 0.0)

    assert fit.chance((log_odds,)) == (0.0 if log_odds < 0 else 1.0)


def test_recent_found_rates_need_a_count_before_the_year() -> None:
    model = Model(_synthetic_counts())

    with pytest.raises(NoHistoryError):
        model.recent_found_rates(1966)


@pytest.mark.parametrize("years", [0, 1], ids=["none", "one"])
def test_fewer_than_two_counts_is_an_error(years: int) -> None:
    with pytest.raises(NoCountsError):
        Model(_synthetic_counts()[:years])


def test_count_missing_weather_is_not_fitted_but_stays_in_the_history() -> None:
    counts = _synthetic_counts()
    with_gap = [*counts[:30], replace(counts[30], inputs=None), *counts[31:]]

    model = Model(with_gap)

    assert model.years == FITTED_YEARS - 1
    assert model.history(counts[31].year)[-1] == with_gap[30]
    assert [h.count.year for h in leave_one_year_out(with_gap)][28:30] == [
        counts[29].year,
        counts[31].year,
    ]


def test_model_without_weather_leaves_out_every_weather_input() -> None:
    counts = _synthetic_counts()

    model = Model(counts, use_weather=False)

    assert model.terms == ("participants", "count_year", "recent_found_rate")
    assert set(model.coefficients("Snow Bunting")) == set(model.terms)


def test_predicting_a_year_with_no_count_before_is_an_error() -> None:
    counts = _synthetic_counts()
    model = Model(counts[1:])

    with pytest.raises(NoHistoryError) as error:
        model.predict(_inputs(counts[0]))

    assert error.value.count_year == counts[0].year


def test_total_distribution_is_poisson_binomial() -> None:
    assert total_distribution([0.5, 0.5]).tolist() == pytest.approx([0.25, 0.5, 0.25])
    assert total_distribution([1.0, 0.2]).tolist() == pytest.approx([0.0, 0.8, 0.2])


@pytest.mark.parametrize(
    ("chances", "interval"),
    [
        # Binomial(10, 0.5): P(X <= 2) = 0.055, P(X <= 3) = 0.172, P(X <= 6) = 0.828,
        # P(X <= 7) = 0.945.
        pytest.param([0.5] * 10, (3, 7), id="binomial"),
        pytest.param([1.0] * 4, (4, 4), id="certain"),
        pytest.param([], (0, 0), id="none"),
    ],
)
def test_central_interval(chances: list[float], interval: tuple[int, int]) -> None:
    assert central_interval(total_distribution(chances), 0.8) == interval


def test_leave_one_year_out_never_sees_the_held_out_year() -> None:
    counts = _synthetic_counts()
    held = 30
    changed = list(counts)
    changed[held] = replace(counts[held], found=frozenset({"Smew", "Wood Duck"}))

    original = leave_one_year_out(counts)[held - 1].prediction
    with_changed_year = leave_one_year_out(changed)[held - 1].prediction

    assert with_changed_year == original
    assert original == Model(counts[:held] + counts[held + 1 :]).predict(_inputs(counts[held]))


def test_baselines_use_up_to_ten_counts_before() -> None:
    counts = _synthetic_counts()[:13]

    held_out = leave_one_year_out(counts)

    assert [h.count.year for h in held_out] == [c.year for c in counts[1:]]
    assert held_out[0].baseline_total == len(counts[0].found)
    assert [c.year for c in held_out[11].prior] == [c.year for c in counts[2:12]]
    assert held_out[11].baseline_total == pytest.approx(
        sum(len(c.found) for c in counts[2:12]) / 10
    )
    assert held_out[11].baseline_rate("Gadwall") == pytest.approx(
        sum("Gadwall" in c.found for c in counts[2:12]) / 10
    )


def test_score_compares_model_with_and_without_weather_and_baseline() -> None:
    held_out = leave_one_year_out(_synthetic_counts())

    validation = score(held_out, ["Snow Bunting"])

    expected_mae = (
        sum(abs(h.prediction.expected_total - h.actual_total) for h in held_out) / FITTED_YEARS
    )
    expected_mae_without_weather = (
        sum(abs(h.without_weather.expected_total - h.actual_total) for h in held_out) / FITTED_YEARS
    )
    expected_brier = (
        sum((h.chance("Snow Bunting") - ("Snow Bunting" in h.count.found)) ** 2 for h in held_out)
        / FITTED_YEARS
    )
    expected_brier_without_weather = (
        sum(
            (h.chance_without_weather("Snow Bunting") - ("Snow Bunting" in h.count.found)) ** 2
            for h in held_out
        )
        / FITTED_YEARS
    )
    bunting = validation.species[0]
    assert validation.years_scored == FITTED_YEARS
    assert validation.total_mae_model == pytest.approx(expected_mae)
    assert validation.total_mae_without_weather == pytest.approx(expected_mae_without_weather)
    assert bunting.brier_model == pytest.approx(expected_brier)
    assert bunting.brier_without_weather == pytest.approx(expected_brier_without_weather)
    # Snow Bunting depends on snow, so weather must help it.
    assert bunting.brier_model < bunting.brier_without_weather < bunting.brier_baseline
    assert validation.species_helped_by_weather == 1


def test_group_terms_needs_a_group_for_every_modeled_species() -> None:
    model = Model(_synthetic_counts())

    with pytest.raises(UngroupedSpeciesError) as error:
        group_terms(model, {"Snow Bunting": "ground feeders", "Wood Duck": "waterfowl"})

    assert error.value.species == ("Gadwall",)


def test_results_are_identical_on_rerun(tmp_path: Path) -> None:
    counts = _synthetic_counts()
    groups = {"Gadwall": "waterfowl", "Snow Bunting": "ground feeders", "Wood Duck": "waterfowl"}
    freeze = [FreezeByIce("open", 3, 12.5), FreezeByIce("frozen", 9, 140.0)]
    freeze_dnr = [FreezeByDnrIce("Nokomis", 4, 3, 150.0, 20.5, 1.0)]

    def write(out: Path) -> dict[str, bytes]:
        model = Model(counts)
        held_out = leave_one_year_out(counts)
        write_results(
            out, model, held_out, score(held_out, model.modeled), freeze, freeze_dnr, groups
        )
        return {p.name: p.read_bytes() for p in sorted(out.iterdir())}

    first, second = write(tmp_path / "first"), write(tmp_path / "second")

    assert second == first
    assert sorted(first) == [
        "coefficients.png",
        "freeze_by_dnr_lake_ice.csv",
        "freeze_by_lake_ice.csv",
        "groups.csv",
        "species.csv",
        "species_total.png",
        "validation.json",
    ]
    species_rows = first["species.csv"].decode().splitlines()
    assert species_rows[0].startswith("species,group,status,years_found,years,chance,low_f")
    assert species_rows[1].startswith("Gadwall,waterfowl,modeled,")
    assert species_rows[2].startswith("Mallard,,near_certain,59,59,1.0000,")


def test_freeze_by_dnr_ice_scores_how_well_freezing_separates_frozen_from_open() -> None:
    pairs = [(True, 200.0), (True, 90.0), (False, 100.0), (False, 10.0)]

    # Of the 4 frozen and open pairs, 3 have the frozen count colder: 200 > 100, 200 > 10, 90 > 10.
    assert freeze_by_dnr_ice("Nokomis", pairs) == FreezeByDnrIce("Nokomis", 4, 2, 145.0, 55.0, 0.75)


def test_freeze_by_dnr_ice_gives_no_score_without_both_frozen_and_open_counts() -> None:
    assert freeze_by_dnr_ice("Harriet", [(True, 120.0), (True, 80.0)]) == FreezeByDnrIce(
        "Harriet", 2, 2, 100.0, None, None
    )
