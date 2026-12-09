import json
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from conftest import CENTRAL

from cbc_forecast.airport_weather.iem import Window
from cbc_forecast.rivers.usgs import (
    Reading,
    UsgsFormatError,
    cache_file_name,
    daily_url,
    is_final,
    parse_daily,
)

FIXTURE = Path(__file__).parent / "fixtures" / "usgs" / "daily_jordan.json"
JORDAN = "USGS-05330000"
WINDOW = Window(date(2024, 12, 14), CENTRAL)
DISCHARGE = {
    "monitoring_location_id": JORDAN,
    "time": "2024-12-14",
    "parameter_code": "00060",
    "statistic_id": "00003",
    "value": "2150",
    "unit_of_measure": "ft^3/s",
    "approval_status": "Approved",
    "qualifier": None,
}


def _document(*properties: Mapping[str, object], links: list[object] | None = None) -> bytes:
    features = [{"type": "Feature", "properties": p, "geometry": None} for p in properties]
    document = {"type": "FeatureCollection", "features": features, "links": links or []}
    return json.dumps(document).encode()


def test_daily_url_asks_one_gauge_for_daily_means_of_both_measures_across_the_window() -> None:
    query = parse_qs(urlsplit(daily_url(JORDAN, WINDOW)).query)

    assert query["monitoring_location_id"] == [JORDAN]
    assert query["parameter_code"] == ["00060,00010"]
    assert query["statistic_id"] == ["00003"]
    assert query["time"] == ["2024-11-30/2024-12-14"]


def test_cache_file_name_names_the_gauge_and_days_and_fits_a_file_system() -> None:
    name = cache_file_name(daily_url(JORDAN, WINDOW))

    assert name.startswith("USGS-05330000_2024-11-30_2024-12-14_")
    assert name.endswith(".json")
    assert len(name) < 64
    assert name != cache_file_name(daily_url(JORDAN, Window(date(2024, 12, 15), CENTRAL)))


def test_readings_keep_approval_and_qualifiers_and_leave_out_days_with_no_value() -> None:
    readings = parse_daily(FIXTURE.read_bytes(), "url", JORDAN, WINDOW)

    assert readings == (
        Reading(JORDAN, date(2024, 12, 14), "discharge_cfs", 2150.0, False, ("ESTIMATED",)),
        Reading(JORDAN, date(2024, 11, 30), "water_temp_c", 0.5, True, ()),
        Reading(JORDAN, date(2024, 11, 30), "discharge_cfs", 3190.0, True, ()),
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"monitoring_location_id": "USGS-05331000"}, "monitoring_location_id"),
        ({"statistic_id": "00001"}, "statistic_id"),
        ({"parameter_code": "00065"}, "parameter"),
        ({"unit_of_measure": "degF", "parameter_code": "00010"}, "unit_of_measure"),
        ({"time": "2024-11-29"}, "outside the window"),
        ({"time": "2024-12-15"}, "outside the window"),
        ({"approval_status": "Revised"}, "approval status"),
        ({"value": "Ice"}, "unreadable value"),
        ({"value": "NaN"}, "unreadable value"),
        ({"qualifier": "ESTIMATED"}, "qualifier"),
    ],
    ids=[
        "site",
        "statistic",
        "parameter",
        "unit",
        "before",
        "after",
        "status",
        "value",
        "nan",
        "qual",
    ],
)
def test_unexpected_field_stops_the_parse(change: dict[str, object], message: str) -> None:
    with pytest.raises(UsgsFormatError, match=message):
        parse_daily(_document({**DISCHARGE, **change}), "url", JORDAN, WINDOW)


@pytest.mark.parametrize("field", ["value", "qualifier"])
def test_missing_field_stops_the_parse_instead_of_reading_as_no_value(field: str) -> None:
    properties = {name: value for name, value in DISCHARGE.items() if name != field}

    with pytest.raises(UsgsFormatError, match=f"no {field} field"):
        parse_daily(_document(properties), "url", JORDAN, WINDOW)


def test_second_page_stops_the_parse() -> None:
    body = _document(DISCHARGE, links=[{"rel": "next", "href": "https://example.org"}])

    with pytest.raises(UsgsFormatError, match="more than one page"):
        parse_daily(body, "url", JORDAN, WINDOW)


def test_two_values_for_one_day_and_measure_stop_the_parse() -> None:
    body = _document(DISCHARGE, {**DISCHARGE, "value": "2200"})

    with pytest.raises(UsgsFormatError, match="more than one value"):
        parse_daily(body, "url", JORDAN, WINDOW)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (_document(DISCHARGE), True),
        (_document(DISCHARGE, {**DISCHARGE, "approval_status": "Provisional"}), False),
        (_document(), False),
        (b"<html>busy</html>", False),
        (_document(DISCHARGE, links=[{"rel": "next"}]), False),
    ],
    ids=["approved", "one-provisional", "empty", "not-json", "paged"],
)
def test_only_a_download_of_approved_readings_is_final(body: bytes, expected: bool) -> None:
    assert is_final(body) is expected
