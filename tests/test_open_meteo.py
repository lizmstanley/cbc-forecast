import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from cbc_forecast.forecast.nws import ends_at
from cbc_forecast.forecast.open_meteo import (
    OpenMeteoFormatError,
    fetch_hourly_forecast,
    forecast_url,
    parse_forecast,
)
from cbc_forecast.pooled.stand_ins import CLEAR, HEAVY, LIGHT, NONE, Conditions

FIXTURE = Path(__file__).parent / "fixtures" / "open_meteo" / "forecast.json"
URL = (
    "https://api.open-meteo.com/v1/forecast?latitude=44.8127&longitude=-93.2199"
    "&hourly=temperature_2m%2Cwind_speed_10m%2Cprecipitation%2Csnowfall%2Ccloud_cover"
    "%2Cwind_direction_10m%2Cweather_code"
    "&temperature_unit=fahrenheit&wind_speed_unit=mph&precipitation_unit=inch"
    "&timezone=GMT&forecast_days=16&past_days=1"
)
FIRST = datetime(2026, 12, 14, tzinfo=UTC)


def _document() -> Any:
    return json.loads(FIXTURE.read_bytes())


def _body(document: Any) -> bytes:
    return json.dumps(document).encode()


def test_the_url_asks_for_16_days_of_utc_hours_in_our_units() -> None:
    assert forecast_url(44.81274, -93.219949) == URL


def test_fetch_makes_one_request() -> None:
    requested: list[str] = []

    def get_bytes(url: str) -> bytes:
        requested.append(url)
        return FIXTURE.read_bytes()

    forecast = fetch_hourly_forecast(get_bytes, 44.8127, -93.2199)

    assert requested == [URL]
    assert forecast.temperature_f[FIRST] == 8.0


def test_amounts_belong_to_the_hour_before_their_time_and_instants_to_their_own() -> None:
    document = _document()
    document["hourly"]["precipitation"][1] = 0.2

    forecast = parse_forecast(_body(document), URL)

    # The 01:00 value is the sum from 00:00 to 01:00.
    assert forecast.precip_in[FIRST] == 0.2
    assert min(forecast.precip_in) == datetime(2026, 12, 13, 23, tzinfo=UTC)
    assert (forecast.temperature_f[FIRST], forecast.wind_mph[FIRST]) == (8.0, 8.0)
    assert ends_at(forecast.temperature_f) == datetime(2026, 12, 23, tzinfo=UTC)
    assert ends_at(forecast.snowfall_in) == datetime(2026, 12, 22, 23, tzinfo=UTC)


def test_null_values_are_skipped() -> None:
    document = _document()
    document["hourly"]["temperature_2m"][0] = None

    forecast = parse_forecast(_body(document), URL)

    assert FIRST not in forecast.temperature_f
    assert forecast.temperature_f[datetime(2026, 12, 14, 1, tzinfo=UTC)] == 12.0


def test_weather_codes_give_each_hour_its_snow_rain_and_fog() -> None:
    document = _document()
    times = len(document["hourly"]["time"])
    document["hourly"]["weather_code"] = [73, 61, 45, None, *([0] * (times - 4))]

    conditions = parse_forecast(_body(document), URL).conditions

    hour = timedelta(hours=1)
    assert conditions[FIRST] == Conditions(HEAVY, NONE, is_foggy=False)
    assert conditions[FIRST + hour] == Conditions(NONE, LIGHT, is_foggy=False)
    assert conditions[FIRST + 2 * hour] == Conditions(NONE, NONE, is_foggy=True)
    assert FIRST + 3 * hour not in conditions
    assert conditions[FIRST + 4 * hour] == CLEAR


def test_missing_weather_codes_leave_conditions_out_and_the_rest_parses() -> None:
    document = _document()
    document["hourly"].pop("weather_code", None)

    forecast = parse_forecast(_body(document), URL)

    assert forecast.conditions == {}
    assert forecast.temperature_f[FIRST] == 8.0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d["hourly_units"].update(snowfall="cm"), "snowfall in 'cm'"),
        (lambda d: d.update(utc_offset_seconds=-21600), "not UTC"),
        (lambda d: d["hourly"]["wind_speed_10m"].pop(), "wind_speed_10m has 215 values"),
        (lambda d: d["hourly"]["time"].__setitem__(0, "2026-12-14T00:30"), "whole UTC hour"),
        (lambda d: d["hourly"].pop("precipitation"), "no precipitation values"),
        (lambda d: d["hourly"]["snowfall"].__setitem__(0, "0.1"), "is not a number"),
    ],
    ids=["unit", "offset", "length", "time", "missing", "text"],
)
def test_a_changed_response_stops_with_what_changed(change: Any, message: str) -> None:
    document = _document()
    change(document)

    with pytest.raises(OpenMeteoFormatError, match=message):
        parse_forecast(_body(document), URL)


def test_cloud_cover_and_wind_direction_read_by_hour_and_a_missing_one_is_left_out() -> None:
    document = _document()
    hours = len(document["hourly"]["time"])
    document["hourly"]["cloud_cover"] = [80] + [None] * (hours - 1)
    document["hourly_units"]["cloud_cover"] = "%"

    forecast = parse_forecast(_body(document), URL)

    assert forecast.sky_cover == {FIRST: 80.0}
    assert forecast.wind_direction_deg == {}
    assert forecast.temperature_f[FIRST] == 8.0
