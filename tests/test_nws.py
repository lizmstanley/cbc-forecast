import json
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from conftest import CENTRAL

from cbc_forecast.forecast.nws import (
    NwsFormatError,
    ends_at,
    fetch_hourly_forecast,
    hours_on,
    parse_grid_data,
    parse_grid_data_url,
    points_url,
)
from cbc_forecast.pooled.stand_ins import CLEAR, HEAVY, LIGHT, NONE, Conditions

FIXTURES = Path(__file__).parent / "fixtures" / "nws"
POINTS_URL = "https://api.weather.gov/points/44.8127,-93.2199"
GRID_URL = "https://api.weather.gov/gridpoints/XXX/10,20"


def _fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def _grid(layer: str, uom: str, values: list[dict[str, object]]) -> bytes:
    """The fixture grid with one layer replaced."""
    document = json.loads(_fixture("grid_data.json"))
    document["properties"][layer] = {"uom": uom, "values": values}
    return json.dumps(document).encode()


def test_points_url_rounds_to_the_four_decimals_nws_accepts() -> None:
    assert points_url(44.81274, -93.219949) == "https://api.weather.gov/points/44.8127,-93.2199"


def test_fetch_reads_the_grid_the_point_names() -> None:
    pages = {POINTS_URL: _fixture("points.json"), GRID_URL: _fixture("grid_data.json")}
    requested: list[str] = []

    def get_bytes(url: str) -> bytes:
        requested.append(url)
        return pages[url]

    forecast = fetch_hourly_forecast(get_bytes, 44.8127, -93.2199)

    assert requested == [POINTS_URL, GRID_URL]
    assert ends_at(forecast.temperature_f) == datetime(2026, 12, 20, 6, tzinfo=UTC)


def test_grid_data_url_must_stay_on_the_nws_api() -> None:
    body = json.dumps({"properties": {"forecastGridData": "https://example.com/grid"}}).encode()

    with pytest.raises(NwsFormatError, match="forecastGridData"):
        parse_grid_data_url(body, POINTS_URL)


def test_values_convert_to_fahrenheit_mph_and_inches() -> None:
    forecast = parse_grid_data(_fixture("grid_data.json"), GRID_URL)
    first = datetime(2026, 12, 14, 18, tzinfo=UTC)
    snowy_hour = datetime(2026, 12, 18, 12, tzinfo=UTC)

    assert forecast.temperature_f[first] == pytest.approx(23.0)
    assert forecast.wind_mph[first] == pytest.approx(10.0)
    # 50.8 mm over 6 hours is 2 inches, a third of an inch each hour.
    assert forecast.snowfall_in[snowy_hour] == pytest.approx(2 / 6)


def test_a_level_holds_for_each_hour_of_its_interval_and_null_values_are_skipped() -> None:
    forecast = parse_grid_data(_fixture("grid_data.json"), GRID_URL)

    # P5DT12H from 18Z: 132 hours, then a null hour that adds nothing.
    assert len(forecast.wind_mph) == 132
    assert list(forecast.wind_mph.values()) == pytest.approx([10.0] * 132)


def test_an_amount_spanning_local_midnight_splits_between_the_two_days() -> None:
    # 04Z to 08Z is 10 PM to 2 AM Central: two hours on each local day.
    body = _grid(
        "quantitativePrecipitation",
        "wmoUnit:mm",
        [{"validTime": "2026-12-19T04:00:00+00:00/PT4H", "value": 4 * 25.4}],
    )

    precip = parse_grid_data(body, GRID_URL).precip_in

    assert sum(hours_on(precip, date(2026, 12, 18), CENTRAL)) == pytest.approx(2.0)
    assert sum(hours_on(precip, date(2026, 12, 19), CENTRAL)) == pytest.approx(2.0)


def test_a_layer_in_another_unit_stops_the_parse() -> None:
    body = _grid("temperature", "wmoUnit:degF", [])

    with pytest.raises(NwsFormatError, match="degF"):
        parse_grid_data(body, GRID_URL)


@pytest.mark.parametrize(
    "valid_time",
    [
        pytest.param("2026-12-19T06:30:00+00:00/PT1H", id="not on the hour"),
        pytest.param("2026-12-19T06:00:00+00:00/PT30M", id="minutes"),
        pytest.param("2026-12-19T06:00:00/PT1H", id="no offset"),
        pytest.param("2026-12-19T06:00:00+00:00/P0D", id="no duration"),
        pytest.param("tomorrow/PT1H", id="unreadable"),
    ],
)
def test_an_interval_that_is_not_whole_hours_stops_the_parse(valid_time: str) -> None:
    body = _grid("windSpeed", "wmoUnit:km_h-1", [{"validTime": valid_time, "value": 5}])

    with pytest.raises(NwsFormatError, match="validTime"):
        parse_grid_data(body, GRID_URL)


def test_a_layer_with_only_null_values_stops_the_parse() -> None:
    body = _grid(
        "snowfallAmount",
        "wmoUnit:mm",
        [{"validTime": "2026-12-19T06:00:00+00:00/PT1H", "value": None}],
    )

    with pytest.raises(NwsFormatError, match="no snowfallAmount values"):
        parse_grid_data(body, GRID_URL)


def _weather(*reports: dict[str, object]) -> list[dict[str, object]]:
    return [{"validTime": "2026-12-18T12:00:00+00:00/PT2H", "value": list(reports)}]


@pytest.mark.parametrize(
    ("reports", "expected"),
    [
        pytest.param(
            ({"coverage": "likely", "weather": "snow", "intensity": "light"},),
            Conditions(LIGHT, NONE, is_foggy=False),
            id="light snow likely",
        ),
        pytest.param(
            ({"coverage": "definite", "weather": "rain", "intensity": "moderate"},),
            Conditions(NONE, HEAVY, is_foggy=False),
            id="moderate rain is heavy",
        ),
        pytest.param(
            (
                {"coverage": "chance", "weather": "snow", "intensity": "heavy"},
                {"coverage": "areas", "weather": "fog", "intensity": None},
            ),
            Conditions(NONE, NONE, is_foggy=True),
            id="a chance is not falling",
        ),
        pytest.param(({"coverage": None, "weather": None, "intensity": None},), CLEAR, id="none"),
        pytest.param(
            ({"coverage": "likely", "weather": ["snow"], "intensity": 3},), CLEAR, id="not text"
        ),
    ],
)
def test_the_weather_layer_reads_as_counters_record_weather(
    reports: tuple[dict[str, object], ...], expected: Conditions
) -> None:
    forecast = parse_grid_data(_grid("weather", "", _weather(*reports)), GRID_URL)

    start = datetime(2026, 12, 18, 12, tzinfo=UTC)
    assert forecast.conditions[start] == forecast.conditions[start.replace(hour=13)] == expected
    assert start.replace(hour=14) not in forecast.conditions


def test_a_weather_layer_that_does_not_parse_leaves_conditions_out() -> None:
    forecast = parse_grid_data(_grid("weather", "", [{"validTime": "soon", "value": []}]), GRID_URL)

    assert forecast.conditions == {}
    assert forecast.temperature_f


def test_sky_cover_and_wind_direction_hold_for_each_hour_of_their_interval() -> None:
    interval = [{"validTime": "2026-12-18T12:00:00+00:00/PT2H", "value": 90}]
    body = _grid("skyCover", "wmoUnit:percent", interval)
    document = json.loads(body)
    document["properties"]["windDirection"] = {"uom": "wmoUnit:degree_(angle)", "values": interval}

    forecast = parse_grid_data(json.dumps(document).encode(), GRID_URL)

    start = datetime(2026, 12, 18, 12, tzinfo=UTC)
    assert forecast.sky_cover == {start: 90.0, start.replace(hour=13): 90.0}
    assert forecast.wind_direction_deg == forecast.sky_cover


def test_a_sky_cover_layer_in_another_unit_is_left_out_and_the_rest_parses() -> None:
    interval = [{"validTime": "2026-12-18T12:00:00+00:00/PT2H", "value": 0.9}]

    forecast = parse_grid_data(_grid("skyCover", "wmoUnit:fraction", interval), GRID_URL)

    assert forecast.sky_cover == {}
    assert forecast.temperature_f
