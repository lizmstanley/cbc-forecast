import math

import pytest

from cbc_forecast.forecast.choose import TotalCheck
from cbc_forecast.pooled.fit import transferred_terms
from cbc_forecast.pooled.forecast_model import PooledFamily, PooledModel, PooledSpecies
from cbc_forecast.pooled.table import SHARED_TERMS, WEATHER_TERMS

PARTICIPANTS, COUNT_YEAR = 40, 2015
# Centers the circle's own inputs at PARTICIPANTS and COUNT_YEAR, so only weather moves a fit.
LOCAL = ((math.log(PARTICIPANTS), float(COUNT_YEAR), 0.0), (1.0, 1.0, 1.0))


def _species(
    weights: dict[str, float], p_values: dict[str, float], *, is_water: bool = False
) -> PooledSpecies:
    terms = transferred_terms(SHARED_TERMS, is_water, has_open_country=False)
    coefficients = tuple(weights.get(t, 0.0) for t in terms) + (0.0, 0.0, 0.0)
    return PooledSpecies(coefficients, 0.0, *LOCAL, is_water, 0.0, p_values)


def _model(
    chances: dict[str, PooledSpecies],
    numbers: dict[str, PooledSpecies],
    found: dict[str, PooledSpecies] | None = None,
) -> PooledModel:
    return PooledModel(
        terms=SHARED_TERMS,
        term_mean=(0.0,) * len(SHARED_TERMS),
        term_spread=(1.0,) * len(SHARED_TERMS),
        open_share=0.5,
        offsets={},
        effort={"log_car_hours": 2.0},
        chances=PooledFamily(1.0, chances, {}, {}),
        numbers=PooledFamily(
            1.0, numbers, dict.fromkeys(numbers, -1.0), dict.fromkeys(numbers, 1.0)
        ),
        total=TotalCheck(1, 0.0, 0.0, 0.0, 0.0),
        ice={},
        when_found=None
        if found is None
        else PooledFamily(1.0, found, dict.fromkeys(found, -0.5), dict.fromkeys(found, 0.5)),
    )


def test_each_weather_input_is_set_to_the_region_s_mean_with_the_rest_as_forecast() -> None:
    owl = _species({"low_f": 1.0, "high_f": 0.5, "log_car_hours": 3.0}, {})
    model = _model({"Snowy Owl": owl}, {"Snowy Owl": owl})
    weather = {"low_f": 1.0, "high_f": 2.0}

    pushes = {
        p.term: p for p in model.weather_pushes(weather, PARTICIPANTS, COUNT_YEAR)["Snowy Owl"]
    }

    # The forecast's link is 1 + 1 + 6 from the low, the high, and car hours; each push drops one.
    assert pushes["low_f"].chance == pytest.approx(1 / (1 + math.exp(-7.0)))
    assert pushes["high_f"].chance == pytest.approx(1 / (1 + math.exp(-7.0)))
    assert pushes["high_f"].log_number == pytest.approx(7.0)
    assert pushes["snow_depth_in"].log_number == pytest.approx(8.0)


def test_pushes_cover_the_weather_terms_and_leave_out_effort() -> None:
    model = _model({"Snowy Owl": _species({}, {})}, {})

    pushes = model.weather_pushes({}, PARTICIPANTS, COUNT_YEAR)["Snowy Owl"]

    assert tuple(p.term for p in pushes) == WEATHER_TERMS


def test_a_species_pooled_for_numbers_alone_has_no_chance_push() -> None:
    model = _model({}, {"Mallard": _species({"low_f": 1.0}, {})})

    (low, *_) = model.weather_pushes({"low_f": 2.0}, PARTICIPANTS, COUNT_YEAR)["Mallard"]

    assert low.chance is None
    assert low.chance_p_value is None
    assert low.log_number == pytest.approx(0.0)


def test_an_input_is_clear_when_its_effect_or_its_open_water_interaction_is() -> None:
    p_values = {
        "low_f": 0.3,
        "low_f_x_open_water": 0.02,
        "high_f": 0.05,
        "snow_depth_in": 0.051,
        "log_car_hours": 0.001,
    }
    duck = _species({}, p_values, is_water=True)
    model = _model({"Mallard": duck}, {})

    pushes = {p.term: p for p in model.weather_pushes({}, PARTICIPANTS, COUNT_YEAR)["Mallard"]}

    assert pushes["low_f"].chance_p_value == 0.02
    assert pushes["low_f"].is_chance_clear is True
    assert pushes["high_f"].is_chance_clear is True
    assert pushes["snow_depth_in"].is_chance_clear is False
    assert pushes["fog"].is_chance_clear is None
    assert pushes["low_f"].is_number_clear is None


def test_the_interaction_moves_with_its_input_at_the_circle_s_open_water_share() -> None:
    duck = _species({"low_f": 1.0, "low_f_x_open_water": 2.0}, {}, is_water=True)
    model = _model({}, {"Mallard": duck})

    _, numbers = model.predict({"low_f": 3.0}, PARTICIPANTS, COUNT_YEAR)
    pushes = model.weather_pushes({"low_f": 3.0}, PARTICIPANTS, COUNT_YEAR)["Mallard"]

    # 3 from the low and 2 * 3 * 0.5 from its interaction, both gone at the mean.
    assert numbers["Mallard"][0] == pytest.approx(6.0)
    assert pushes[0].term == "low_f"
    assert pushes[0].log_number == pytest.approx(0.0)


def test_the_pooled_number_when_found_is_raised_to_the_number_over_every_count() -> None:
    # Over every count, more geese with a higher low; when found, fewer.
    geese = _species({"low_f": 1.0}, {})
    found_geese = _species({"low_f": -1.0}, {})
    model = _model({}, {"Canada Goose": geese}, {"Canada Goose": found_geese})

    def logs(low: float) -> tuple[float, tuple[float, float, float]]:
        weather = {"low_f": low}
        _, numbers = model.predict(weather, 40, 2026)
        return numbers["Canada Goose"][0], model.when_found_numbers(weather, 40, 2026)[
            "Canada Goose"
        ]

    overall, found = logs(-2.0)
    assert found[0] > overall
    overall, found = logs(2.0)
    assert found == pytest.approx((overall, overall - 0.5, overall + 0.5))
    assert _model({}, {"Canada Goose": geese}).when_found_numbers({"low_f": 2.0}, 40, 2026) == {}
