from dataclasses import replace

import pytest

from cbc_forecast.forecast.choose import ChanceSource, Selection, check_total, select
from cbc_forecast.model.data import CountYear
from cbc_forecast.model.fit import Prediction
from cbc_forecast.model.permutation import WEATHER, MeasureTest, corrected
from cbc_forecast.model.validate import HeldOutYear

SELECTION = Selection(helped=frozenset({"Snowy Owl"}), modeled=frozenset({"Snowy Owl", "Smew"}))
GROUPS = {"Snowy Owl": "owls", "Great Horned Owl": "owls", "Smew": "waterfowl"}


def _prediction(chances: dict[str, float]) -> Prediction:
    return Prediction(chances, sum(chances.values()), 0, 0)


def _held_out(year: int, found: int, weather: float, without: float) -> HeldOutYear:
    """A held-out year whose Snowy Owl chance differs by model; Mallard is a sure thing."""
    species = frozenset(f"species {n}" for n in range(found))
    prior = (CountYear(year - 1, frozenset({"Mallard"}), None),)
    return HeldOutYear(
        CountYear(year, species, None),
        _prediction({"Mallard": 1.0, "Snowy Owl": weather}),
        _prediction({"Mallard": 1.0, "Snowy Owl": without}),
        prior,
    )


def _test(measure: str, group: str, change: float, p_value: float) -> MeasureTest:
    """A test alone in its family, so its adjusted p-value is its p-value."""
    return corrected([MeasureTest(measure, group, 2, change, 0.001, 1 - p_value, p_value, 999)], 1)[
        0
    ]


def test_weather_is_used_for_every_species_of_a_group_that_beat_chance() -> None:
    tests = [_test(WEATHER, "owls", -0.002, 0.03), _test(WEATHER, "waterfowl", -0.002, 0.2)]

    selection = select(tests, GROUPS, ["Snowy Owl", "Great Horned Owl", "Smew"])

    assert selection.helped == {"Snowy Owl", "Great Horned Owl"}
    assert [selection.source(s) for s in ("Snowy Owl", "Smew", "Mallard")] == [
        ChanceSource.WEATHER,
        ChanceSource.WITHOUT_WEATHER,
        ChanceSource.FOUND_RATE,
    ]


def test_each_species_takes_the_chance_of_its_selected_model() -> None:
    weather = _prediction({"Mallard": 0.9, "Snowy Owl": 0.6, "Smew": 0.4})
    without = _prediction({"Mallard": 0.9, "Snowy Owl": 0.2, "Smew": 0.1})

    assert SELECTION.chance(weather.chances, without.chances, "Snowy Owl") == 0.6
    assert SELECTION.chance(weather.chances, without.chances, "Smew") == 0.1
    assert SELECTION.total(weather, without) == pytest.approx(0.9 + 0.6 + 0.1)


def test_the_range_comes_from_the_selected_totals_held_out_errors() -> None:
    # Predicted total is 1.5 each year with weather, 1.0 without; actual totals run 0 to 10.
    held_out = [_held_out(2000 + n, found=n, weather=0.5, without=0.0) for n in range(11)]

    check = check_total(held_out, SELECTION)

    # Errors are -1.5 to 8.5 in steps of 1: the 10th percentile is -0.5, the 90th 7.5.
    assert check.years == 11
    assert (check.error_low, check.error_high) == pytest.approx((-0.5, 7.5))
    assert check.mae == pytest.approx(sum(abs(n - 1.5) for n in range(11)) / 11)
    # History is the one species found the year before.
    assert check.mae_history == pytest.approx(sum(abs(n - 1) for n in range(11)) / 11)


def test_the_range_follows_the_without_weather_chance_for_species_weather_did_not_help() -> None:
    held_out = [_held_out(2000 + n, found=n, weather=0.5, without=0.0) for n in range(11)]
    no_weather = Selection(helped=frozenset(), modeled=frozenset({"Snowy Owl"}))

    check = check_total(held_out, no_weather)

    assert (check.error_low, check.error_high) == pytest.approx((0.0, 8.0))


def test_a_group_adds_the_passing_candidate_with_the_lowest_change() -> None:
    tests = [
        _test(WEATHER, "owls", 0.001, 0.5),
        _test("river", "owls", -0.003, 0.01),
        _test("snow", "owls", -0.004, 0.02),
        _test("lakes", "owls", -0.004, 0.04),
        _test("deep", "owls", -0.009, 0.2),
        _test("river", "waterfowl", 0.0, 0.01),
    ]

    selection = select(tests, GROUPS, ["Snowy Owl", "Great Horned Owl", "Smew"])

    assert selection.helped == set()
    # Lakes and snow tie at the lowest passing change; the first name wins. Deep didn't pass.
    assert selection.added == {"Great Horned Owl": "lakes", "Snowy Owl": "lakes"}


def test_a_species_whose_added_candidate_has_no_chance_falls_back_to_its_version() -> None:
    weather = _prediction({"Mallard": 0.9, "Snowy Owl": 0.6, "Smew": 0.4})
    without = _prediction({"Mallard": 0.9, "Snowy Owl": 0.2, "Smew": 0.1})
    selection = replace(SELECTION, added={"Snowy Owl": "lakes", "Smew": "river"})
    with_candidates = {"lakes": {"Snowy Owl": 0.75}}

    assert selection.chance(weather.chances, without.chances, "Snowy Owl", with_candidates) == 0.75
    assert selection.added_input("Snowy Owl", with_candidates) == "lakes"
    assert selection.chance(weather.chances, without.chances, "Smew", with_candidates) == 0.1
    assert selection.added_input("Smew", with_candidates) is None
    assert selection.total(weather, without, with_candidates) == pytest.approx(0.9 + 0.75 + 0.1)


def test_the_range_follows_an_added_candidates_chance() -> None:
    held_out = [
        replace(
            _held_out(2000 + n, found=n, weather=0.5, without=0.0),
            with_candidates={"lakes": {"Snowy Owl": 1.0}},
        )
        for n in range(11)
    ]
    with_lakes = replace(SELECTION, added={"Snowy Owl": "lakes"})

    check = check_total(held_out, with_lakes)

    # Predicted total is 2.0 each year, so errors run -2 to 8 in steps of 1.
    assert (check.error_low, check.error_high) == pytest.approx((-1.0, 7.0))


def test_a_weather_detail_is_added_only_to_groups_that_do_not_take_weather() -> None:
    gust = "strongest_wind_mph"
    tests = [
        _test(WEATHER, "owls", -0.002, 0.01),
        *(
            replace(_test(gust, group, -0.003, 0.01), is_weather_detail=True)
            for group in ("owls", "waterfowl")
        ),
    ]

    selection = select(tests, GROUPS, ["Snowy Owl", "Smew"])

    assert selection.helped == {"Snowy Owl"}
    assert selection.added == {"Smew": gust}
