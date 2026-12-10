from datetime import date, datetime, time, timedelta

import pytest
from conftest import CENTRAL

from cbc_forecast.airport_weather.detail import (
    FOG_HOURS,
    FREEZING_RAIN_HOURS,
    LOWEST_WIND_CHILL,
    NORTH_WIND_BEFORE,
    RAIN_HOURS,
    SNOW_HOURS,
    STRONGEST_WIND,
    Precipitation,
    Report,
    count_hour_measures,
    detail_values,
    north_wind_before,
    precipitation,
    wind_chill_f,
)

COUNT_DATE = date(2024, 12, 14)


def _report(
    hour: int,
    *,
    day: date = COUNT_DATE,
    temperature: float | None = 20.0,
    wind: float | None = 10.0,
    direction: float | None = 180.0,
    gust: float | None = None,
    codes: str | None = None,
) -> Report:
    at = datetime.combine(day, time(hour, 53), tzinfo=CENTRAL)
    return Report(at, temperature, wind, direction, gust, codes)


@pytest.mark.parametrize(
    ("codes", "kinds"),
    [
        pytest.param(None, set(), id="none"),
        pytest.param("-SN BR", {Precipitation.SNOW}, id="light snow and mist"),
        pytest.param("+SHSN", {Precipitation.SNOW}, id="snow shower"),
        pytest.param("SG", {Precipitation.SNOW}, id="snow grains"),
        pytest.param("BLSN", set(), id="blowing snow alone"),
        pytest.param("-SN BLSN", {Precipitation.SNOW}, id="snow and blowing snow"),
        pytest.param("-DZ", {Precipitation.RAIN}, id="drizzle"),
        pytest.param("-FZRA", {Precipitation.FREEZING_RAIN}, id="freezing rain"),
        pytest.param("FZDZ FG", {Precipitation.FREEZING_RAIN, Precipitation.FOG}, id="fzdz fog"),
        pytest.param("-RASN", {Precipitation.RAIN, Precipitation.SNOW}, id="rain and snow"),
        pytest.param("FZFG", {Precipitation.FOG}, id="freezing fog"),
        pytest.param("VCFG", set(), id="fog in the vicinity"),
        pytest.param("VCSH", set(), id="showers in the vicinity"),
        pytest.param("HZ", set(), id="haze"),
    ],
)
def test_present_weather_codes_read_as_kinds(codes: str | None, kinds: set[Precipitation]) -> None:
    assert precipitation(codes) == kinds


def test_wind_chill_follows_the_nws_formula_and_falls_back_to_the_temperature() -> None:
    # The NWS wind chill chart: 0 °F with a 15 mph wind feels like -19 °F.
    assert wind_chill_f(0.0, 15.0) == pytest.approx(-19.4, abs=0.05)
    assert wind_chill_f(0.0, 2.0) == 0.0
    assert wind_chill_f(55.0, 20.0) == 55.0


def test_count_hours_give_shares_strongest_wind_and_lowest_wind_chill() -> None:
    # Count hours are 7:00 to 16:59; the 6:53 and 17:53 reports fall outside them.
    reports = [
        _report(6, wind=40.0, codes="FZRA"),
        _report(7, codes="-SN"),
        _report(8, codes="-SN BR"),
        _report(9, codes="FG"),
        _report(10, gust=31.0),
        _report(11, temperature=0.0, wind=15.0),
        *(_report(hour) for hour in range(12, 17)),
        _report(17, temperature=-30.0),
    ]

    measures = count_hour_measures(reports, COUNT_DATE, CENTRAL)

    assert measures == {
        SNOW_HOURS: pytest.approx(0.2),
        RAIN_HOURS: 0.0,
        FREEZING_RAIN_HOURS: 0.0,
        FOG_HOURS: pytest.approx(0.1),
        STRONGEST_WIND: 31.0,
        LOWEST_WIND_CHILL: pytest.approx(wind_chill_f(0.0, 15.0)),
    }


def test_too_few_count_hours_give_no_measures() -> None:
    reports = [_report(hour) for hour in range(7, 14)]

    assert count_hour_measures(reports, COUNT_DATE, CENTRAL) == {}


def test_hours_without_wind_leave_only_the_shares() -> None:
    reports = [_report(hour, wind=None if hour > 8 else 5.0) for hour in range(7, 17)]

    assert set(count_hour_measures(reports, COUNT_DATE, CENTRAL)) == {
        SNOW_HOURS,
        RAIN_HOURS,
        FREEZING_RAIN_HOURS,
        FOG_HOURS,
    }


def test_reports_stored_without_direction_give_no_shares_or_strongest_wind() -> None:
    reports = [_report(hour, direction=None) for hour in range(7, 17)]

    assert count_hour_measures(reports, COUNT_DATE, CENTRAL) == {
        LOWEST_WIND_CHILL: pytest.approx(wind_chill_f(20.0, 10.0))
    }


def _days_before(direction: float, hours_per_day: int = 24) -> list[Report]:
    return [
        _report(hour, day=COUNT_DATE - timedelta(days=offset), direction=direction)
        for offset in (1, 2, 3)
        for hour in range(hours_per_day)
    ]


@pytest.mark.parametrize(
    ("direction", "component"),
    [
        pytest.param(0.0, 10.0, id="north"),
        pytest.param(360.0, 10.0, id="north as 360"),
        pytest.param(180.0, -10.0, id="south"),
        pytest.param(90.0, 0.0, id="east"),
        pytest.param(315.0, 7.0711, id="northwest"),
    ],
)
def test_north_wind_is_the_mean_component_from_the_north_over_the_days_before(
    direction: float, component: float
) -> None:
    reports = [*_days_before(direction), _report(12, direction=180.0, wind=50.0)]

    assert north_wind_before(reports, COUNT_DATE, CENTRAL) == pytest.approx(component, abs=1e-4)


def test_north_wind_needs_60_reports_before_the_count() -> None:
    assert north_wind_before(_days_before(0.0, 19), COUNT_DATE, CENTRAL) is None
    assert north_wind_before(_days_before(0.0, 20), COUNT_DATE, CENTRAL) == pytest.approx(10.0)


def test_each_detail_comes_from_the_first_station_that_has_it() -> None:
    first = [_report(hour, wind=None, codes="-SN") for hour in range(7, 17)]
    second = [*_days_before(0.0), *(_report(hour, gust=25.0) for hour in range(7, 17))]

    values = detail_values([first, second], COUNT_DATE, CENTRAL)

    assert values[SNOW_HOURS] == 1.0
    assert values[STRONGEST_WIND] == 25.0
    assert values[NORTH_WIND_BEFORE] == pytest.approx(10.0)
