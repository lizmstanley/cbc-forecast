from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from cbc_forecast.forecast.ebird import (
    EbirdFormatError,
    Sighting,
    keyed_downloader,
    match,
    parse_recent,
    recent_url,
)

FIXTURE = Path(__file__).parent / "fixtures" / "ebird" / "recent.json"


def test_recent_url_reaches_past_the_circle_for_the_last_7_days() -> None:
    url = recent_url(44.81274, -93.2199)

    assert url.startswith("https://api.ebird.org/v2/data/obs/geo/recent?")
    assert parse_qs(urlsplit(url).query) == {
        "lat": ["44.8127"],
        "lng": ["-93.2199"],
        "dist": ["13"],
        "back": ["7"],
    }


def test_observations_read_as_name_and_point() -> None:
    sightings = parse_recent(FIXTURE.read_bytes(), "url")

    assert sightings[:2] == (
        Sighting("Snowy Owl", 44.81, -93.22),
        Sighting("Mallard", 44.93, -93.22),
    )


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(b"<html>", id="not JSON"),
        pytest.param(b'{"errors": []}', id="not a list"),
        pytest.param(b'[{"comName": "Mallard", "lat": "44.9", "lng": -93.2}]', id="text lat"),
        pytest.param(b'[{"lat": 44.9, "lng": -93.2}]', id="no name"),
    ],
)
def test_a_response_that_is_not_a_list_of_sightings_stops_the_parse(body: bytes) -> None:
    with pytest.raises(EbirdFormatError):
        parse_recent(body, "url")


def test_sightings_match_model_species_by_name_and_list_the_rest() -> None:
    inside = [
        Sighting("Snowy Owl", 0, 0),
        Sighting("Snowy Owl", 1, 1),
        Sighting("gull sp.", 0, 0),
        Sighting("Rock Pigeon (Feral Pigeon)", 0, 0),
    ]

    recent = match(inside, ["Snowy Owl", "Mallard", "Rock Pigeon"])

    assert recent.species == {"Snowy Owl"}
    assert recent.unmatched == ("Rock Pigeon (Feral Pigeon)", "gull sp.")


@pytest.mark.parametrize("environ", [{}, {"EBIRD_API_KEY": ""}], ids=["unset", "empty"])
def test_no_key_means_no_ebird_downloads(environ: dict[str, str]) -> None:
    assert keyed_downloader(environ) is None
