import pytest

from cbc_forecast.forecast.choose import ChanceSource, Selection, check_total, select
from cbc_forecast.model.data import CountYear
from cbc_forecast.model.fit import Prediction
from cbc_forecast.model.validate import HeldOutYear, SpeciesScore, Validation

SELECTION = Selection(helped=frozenset({"Snowy Owl"}), modeled=frozenset({"Snowy Owl", "Smew"}))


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


def test_weather_is_used_only_where_it_beat_the_model_without_it() -> None:
    validation = Validation(
        years_scored=10,
        total_mae_model=0.0,
        total_mae_without_weather=0.0,
        total_mae_baseline=0.0,
        total_interval_coverage=0.0,
        species=(
            SpeciesScore("Snowy Owl", 0.10, 0.12, 0.2),
            SpeciesScore("Smew", 0.12, 0.12, 0.2),
            SpeciesScore("Gadwall", 0.15, 0.11, 0.2),
        ),
    )

    selection = select(validation, ["Snowy Owl", "Smew", "Gadwall"])

    assert selection.helped == {"Snowy Owl"}
    assert [selection.source(s) for s in ("Snowy Owl", "Smew", "Mallard")] == [
        ChanceSource.WEATHER,
        ChanceSource.WITHOUT_WEATHER,
        ChanceSource.FOUND_RATE,
    ]


def test_each_species_takes_the_chance_of_its_selected_model() -> None:
    weather = _prediction({"Mallard": 0.9, "Snowy Owl": 0.6, "Smew": 0.4})
    without = _prediction({"Mallard": 0.9, "Snowy Owl": 0.2, "Smew": 0.1})

    assert SELECTION.chance(weather, without, "Snowy Owl") == 0.6
    assert SELECTION.chance(weather, without, "Smew") == 0.1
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
