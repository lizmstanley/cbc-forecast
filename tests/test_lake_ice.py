import json
from datetime import date
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from cbc_forecast.circle import circle_settings_path, load_circle_settings
from cbc_forecast.lake_ice.dnr import (
    DnrFormatError,
    IceReport,
    LakeReports,
    NoIceInError,
    parse_reports,
    reports_url,
)
from cbc_forecast.lake_ice.load import TrackedLake, fetch_lake_ice

LAKE_ID = "27999900"
LAKE = TrackedLake(LAKE_ID, "Example")
CIRCLES = Path(__file__).parent.parent / "circles"
IN_URL = reports_url("ice_in", LAKE_ID)
OUT_URL = reports_url("ice_out", LAKE_ID)
NO_RESULTS = json.dumps(
    {"results": None, "status": "ERROR", "message": "Search returned no results."}
).encode()


def _body(values: list[dict[str, str]], lake_id: str = LAKE_ID) -> bytes:
    """Made-up reports shaped like DNR's per-lake JSON."""
    return json.dumps(
        {
            "status": "SUCCESS",
            "message": "Normal execution.",
            "result": {
                "id": lake_id,
                "name": "Example",
                "lat": 44.9,
                "lon": -93.2,
                "values": values,
            },
        }
    ).encode()


def test_reports_url_asks_for_one_lake_and_one_event() -> None:
    parts = urlsplit(OUT_URL)

    assert parts.path == "/cgi-bin/climatology/ice_out_by_lake.cgi"
    assert parse_qs(parts.query) == {"id": [LAKE_ID]}


def test_reports_url_refuses_an_id_that_is_not_eight_digits() -> None:
    with pytest.raises(ValueError, match="8 digits"):
        reports_url("ice_in", "2700&x=1")


def test_parse_keeps_each_source_drops_repeats_and_sorts_by_date() -> None:
    body = _body(
        [
            {"date": "2025-12-04", "source": "MNPCA"},
            {"source": "MNDNR-SCO", "date": "2025-12-01"},
            {"date": "2024-11-30", "source": "MNPCA"},
            {"date": "2025-12-04", "source": "MNPCA"},
        ]
    )

    assert parse_reports(body, IN_URL, "ice_in", LAKE_ID) == LakeReports(
        LAKE_ID,
        44.9,
        -93.2,
        (
            IceReport("ice_in", date(2024, 11, 30), "MNPCA"),
            IceReport("ice_in", date(2025, 12, 1), "MNDNR-SCO"),
            IceReport("ice_in", date(2025, 12, 4), "MNPCA"),
        ),
    )


def test_parse_returns_none_when_dnr_has_no_reports() -> None:
    assert parse_reports(NO_RESULTS, OUT_URL, "ice_out", LAKE_ID) is None


@pytest.mark.parametrize(
    ("body", "detail"),
    [
        pytest.param(b"<html>busy</html>", "not JSON", id="html"),
        pytest.param(b"[]", "not a JSON object", id="array"),
        pytest.param(b'{"status": "ERROR", "message": "down"}', "status 'ERROR'", id="error"),
        pytest.param(_body([], lake_id="27000100"), "answered for lake '27000100'", id="other"),
        pytest.param(_body([{"date": "2025-13-01", "source": "MNPCA"}]), "month", id="date"),
        pytest.param(_body([{"date": "2025-12-01", "source": " "}]), "source", id="source"),
        pytest.param(_body([{"date": "2025-12-01"}]), "source", id="no source"),
    ],
)
def test_parse_names_the_url_when_the_body_is_not_dnr_json(body: bytes, detail: str) -> None:
    with pytest.raises(DnrFormatError, match=detail) as error:
        parse_reports(body, IN_URL, "ice_in", LAKE_ID)

    assert error.value.url == IN_URL


def test_fetch_joins_ice_in_and_ice_out_reports() -> None:
    pages = {
        IN_URL: _body([{"date": "2024-12-02", "source": "MNPCA"}]),
        OUT_URL: _body([{"date": "2025-03-30", "source": "MNPCA"}]),
    }

    ice = fetch_lake_ice(pages.__getitem__, LAKE)

    assert (ice.lake, ice.lat, ice.lon) == (LAKE, 44.9, -93.2)
    assert ice.reports == (
        IceReport("ice_in", date(2024, 12, 2), "MNPCA"),
        IceReport("ice_out", date(2025, 3, 30), "MNPCA"),
    )


def test_fetch_keeps_a_lake_with_no_ice_out_reports() -> None:
    pages = {IN_URL: _body([{"date": "2024-12-02", "source": "MNPCA"}]), OUT_URL: NO_RESULTS}

    assert fetch_lake_ice(pages.__getitem__, LAKE).reports == (
        IceReport("ice_in", date(2024, 12, 2), "MNPCA"),
    )


def test_fetch_stops_when_dnr_has_no_ice_in_for_the_lake() -> None:
    with pytest.raises(NoIceInError) as error:
        fetch_lake_ice({IN_URL: NO_RESULTS}.__getitem__, LAKE)

    assert (error.value.url, error.value.lake) == (IN_URL, "Example")


def test_bloomington_tracks_nine_lakes_with_valid_dnr_ids() -> None:
    settings = load_circle_settings(circle_settings_path("bloomington", CIRCLES))

    assert settings.lake_ice is not None
    lakes = settings.lake_ice.lakes
    assert len(lakes) == 9
    assert lakes[0] == TrackedLake("19002100", "Alimagnet")
    assert all(reports_url("ice_in", lake.dnr_lake_id) for lake in lakes)
