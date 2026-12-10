import math
from datetime import UTC, date, datetime, timedelta

import pytest
from conftest import CENTRAL

from cbc_forecast.pooled.stand_in_checks import check_stand_ins
from cbc_forecast.pooled.stand_ins import (
    CLEAR,
    HEAVY,
    LIGHT,
    NONE,
    Conditions,
    Hour,
    IceCheck,
    check_ice,
    check_term,
    count_day_stand_ins,
    metar_conditions,
    offsets,
    recent_effort,
    stand_in_vector,
)
from cbc_forecast.pooled.table import SHARED_TERMS

COUNT_DATE = date(2024, 12, 14)


@pytest.mark.parametrize(
    ("codes", "expected"),
    [
        pytest.param("-SN BR", Conditions(LIGHT, NONE, is_foggy=False), id="light snow, mist"),
        pytest.param("+RA FG", Conditions(NONE, HEAVY, is_foggy=True), id="heavy rain, fog"),
        pytest.param("SN", Conditions(HEAVY, NONE, is_foggy=False), id="moderate is heavy"),
        pytest.param("-FZRA", Conditions(NONE, LIGHT, is_foggy=False), id="freezing rain"),
        pytest.param("BLSN", CLEAR, id="blowing snow"),
        pytest.param("VCSN", CLEAR, id="vicinity"),
        pytest.param("-SHSN FZFG", Conditions(LIGHT, NONE, is_foggy=True), id="showers"),
        pytest.param(None, CLEAR, id="none"),
    ],
)
def test_metar_codes_read_as_counters_record_weather(
    codes: str | None, expected: Conditions
) -> None:
    assert metar_conditions(codes) == expected


def _hours(start_hour: int, count: int, **changes: object) -> list[Hour]:
    first = datetime(2024, 12, 14, start_hour, tzinfo=CENTRAL).astimezone(UTC)
    return [
        Hour(
            first + timedelta(hours=i),
            float(10 + i),
            float(5 + i),
            Conditions(LIGHT if i == 3 else NONE, NONE, is_foggy=False),
        )
        for i in range(count)
    ]


def test_the_count_hours_give_the_low_high_strongest_wind_and_heaviest_weather() -> None:
    night = Hour(datetime(2024, 12, 14, 9, tzinfo=UTC), -30.0, 60.0, Conditions(HEAVY, HEAVY, True))

    values = count_day_stand_ins([night, *_hours(7, 10)], COUNT_DATE, CENTRAL, 3.0)

    assert values == {
        "low_f": 10.0,
        "high_f": 19.0,
        "max_wind_mph": 14.0,
        "snow_falling": LIGHT,
        "rain_falling": NONE,
        "fog": 0.0,
        "snow_depth_in": 3.0,
    }


def test_too_few_count_hours_leave_a_term_unknown() -> None:
    hours = [Hour(h.start, h.temperature_f, None, None) for h in _hours(7, 7)]

    assert count_day_stand_ins(hours, COUNT_DATE, CENTRAL, None) == {}


def test_a_steady_difference_becomes_an_offset_and_noise_does_not() -> None:
    steady = check_term([10.0, 20.0, 30.0], [5.0, 15.0, 25.0])
    noisy = check_term([0.0, 10.0, 0.0, 10.0], [5.0, 5.0, 5.0, 5.0])

    assert (steady.mean_difference, steady.offset_error, steady.is_offset) == (5.0, 0.0, True)
    assert noisy.is_offset is False


def test_an_offset_leaves_out_the_year_it_is_for() -> None:
    recorded = {
        2020: {"max_wind_mph": 10.0},
        2021: {"max_wind_mph": 12.0},
        2022: {"max_wind_mph": 4.0},
    }
    stand_ins = {
        2020: {"max_wind_mph": 15.0},
        2021: {"max_wind_mph": 16.0},
        2022: {"max_wind_mph": 10.0},
    }

    assert offsets(recorded, stand_ins, 2022)["max_wind_mph"] == pytest.approx(-4.5)
    assert offsets(recorded, stand_ins)["low_f"] == 0.0


def test_recent_effort_is_the_log_of_the_last_five_counts_with_a_value() -> None:
    hours = {year: {"log_car_hours": float(year - 2000)} for year in range(2010, 2020)}
    hours[2018] = {}

    effort = recent_effort(hours, 2019)

    assert effort == {"log_car_hours": pytest.approx(math.log1p((17 + 16 + 15 + 14 + 13) / 5))}


def test_the_stand_in_vector_adds_offsets_and_leaves_ice_unknown() -> None:
    vector = stand_in_vector({"low_f": 10.0}, {"low_f": -2.0}, {"log_foot_hours": 3.0})

    by_term = dict(zip(SHARED_TERMS, vector, strict=True))
    assert by_term["low_f"] == 8.0
    assert by_term["log_foot_hours"] == 3.0
    assert math.isnan(by_term["still_water_frozen"])


def test_ice_counts_as_estimable_only_when_an_estimate_beats_the_mean() -> None:
    levels = [0.0, 1.0, 2.0, 3.0, 1.0, 2.0]

    tracked = check_ice(levels, {"freezing_degree_days": [0, 100, 200, 300, 100, 200]})
    unrelated = check_ice(levels, {"freezing_degree_days": [2, 9, 1, 4, 7, 3]})

    assert tracked.estimates["freezing_degree_days"] == pytest.approx(0.0, abs=1e-9)
    assert tracked.is_estimable
    assert unrelated.is_estimable is False


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        pytest.param(0.95, False, id="5% better"),
        pytest.param(0.9, True, id="10% better"),
    ],
)
def test_ice_needs_a_tenth_less_error_than_the_mean_to_count_as_estimable(
    error: float, expected: bool
) -> None:
    assert IceCheck(40, 1.0, {"freezing_degree_days": error}).is_estimable is expected


def test_checks_with_no_counts_to_compare_come_back_empty() -> None:
    recorded = {2000: {"low_f": 1.0}, 2001: {"low_f": 2.0}}
    ice = {2000: {"freezing_degree_days": 5.0}, 2001: {"freezing_degree_days": 9.0}}

    checks = check_stand_ins(recorded, recorded, ice)

    assert checks.terms["low_f"].counts == 2
    assert checks.terms["high_f"].counts == 0
    assert math.isnan(checks.terms["high_f"].mean_absolute_error)
    still = checks.ice["still_water_frozen"]
    assert (still.counts, still.estimates, still.is_estimable) == (0, {}, False)
