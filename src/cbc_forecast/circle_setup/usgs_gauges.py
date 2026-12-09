import json
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any
from urllib.parse import urlencode

from cbc_forecast.circle_setup.geo import Box
from cbc_forecast.circle_setup.json_values import number, text
from cbc_forecast.land_cover.load import LatLon
from cbc_forecast.rivers.usgs import DAILY_MEAN, SITE_ID, UsgsFormatError

OGC_URL = "https://api.waterdata.usgs.gov/ogcapi/v1/collections/"
STREAM = "ST"
DISCHARGE = "00060"
# One page holds every stream gauge or series in a search box.
PAGE_LIMIT = 10000
# Words that end a river's name in a USGS station name, as in "MISSISSIPPI RIVER AT ST. PAUL".
PLACE_WORDS = frozenset({"AT", "NEAR", "NR", "BELOW", "BLW", "BL", "ABOVE", "ABV", "AB", "IN"})
RIVER_ABBREVIATIONS = frozenset({"R", "R.", "RIV", "RIV."})
LOWERCASE_WORDS = frozenset({"at", "near", "nr", "below", "blw", "above", "abv", "in", "of", "the"})
# A parsed JSON object; every value read from it is type-checked where it is read.
type Feature = dict[str, Any]


@dataclass(frozen=True)
class StreamGauge:
    site_id: str
    name: str
    place: LatLon


@dataclass(frozen=True)
class DischargeRecord:
    """The span of a gauge's daily mean discharge record."""

    site_id: str
    begin: date
    end: date


def stream_gauges_url(box: Box) -> str:
    """Every stream gauge USGS lists in the box, discontinued ones included."""
    query = urlencode(
        [
            ("f", "json"),
            ("bbox", _bbox(box)),
            ("site_type_code", STREAM),
            ("limit", PAGE_LIMIT),
            ("properties", "monitoring_location_name"),
        ]
    )
    return f"{OGC_URL}monitoring-locations/items?{query}"


def discharge_records_url(box: Box) -> str:
    query = urlencode(
        [
            ("f", "json"),
            ("bbox", _bbox(box)),
            ("parameter_code", DISCHARGE),
            ("statistic_id", DAILY_MEAN),
            ("limit", PAGE_LIMIT),
            ("properties", "monitoring_location_id,begin,end"),
            ("skipGeometry", "true"),
        ]
    )
    return f"{OGC_URL}time-series-metadata/items?{query}"


def parse_stream_gauges(body: bytes, url: str) -> tuple[StreamGauge, ...]:
    """@raises UsgsFormatError: not one full page of monitoring locations."""
    try:
        return tuple(
            _stream_gauge(feature) for feature in _features(body, url) if _is_usgs(feature)
        )
    except (KeyError, TypeError, ValueError) as err:
        raise UsgsFormatError(url, f"unexpected monitoring location: {err}") from err


def parse_discharge_records(body: bytes, url: str) -> tuple[DischargeRecord, ...]:
    """Records with a begin and end date; USGS lists some series with neither.

    @raises UsgsFormatError: not one full page of time series.
    """
    try:
        return tuple(
            DischargeRecord(
                site_id=text(feature["properties"]["monitoring_location_id"]),
                begin=_day(feature["properties"]["begin"]),
                end=_day(feature["properties"]["end"]),
            )
            for feature in _features(body, url)
            if feature["properties"]["begin"] is not None
            and feature["properties"]["end"] is not None
        )
    except (KeyError, TypeError, ValueError) as err:
        raise UsgsFormatError(url, f"unexpected time series: {err}") from err


def river_of(station_name: str) -> str | None:
    """The river a USGS station name puts the gauge on, in title case; None for a creek,
    lake, or other water, or a name with no river before its place words."""
    words: list[str] = []
    for word in station_name.upper().replace(",", " ").split():
        if word in PLACE_WORDS:
            break
        words.append("RIVER" if word in RIVER_ABBREVIATIONS else word)
    if "RIVER" not in words:
        return None
    return " ".join(
        word.lower() if word.lower() in LOWERCASE_WORDS else word.capitalize() for word in words
    )


def plain_name(station_name: str) -> str:
    """A USGS station name in title case, with its place words and state code as written."""
    words = station_name.split()
    cased = [word.lower() if word.lower() in LOWERCASE_WORDS else word.title() for word in words]
    last = words[-1] if words else ""
    if len(last) == 2 and last.isalpha():
        cased[-1] = last.upper()
    return " ".join(cased)


def _features(body: bytes, url: str) -> list[Feature]:
    try:
        payload = json.loads(body)
    except ValueError as err:
        raise UsgsFormatError(url, "not JSON") from err
    if not isinstance(payload, dict) or not isinstance(payload.get("features"), list):
        raise UsgsFormatError(url, "not a feature collection")
    if any(link.get("rel") == "next" for link in payload.get("links", [])):
        raise UsgsFormatError(url, f"more than {PAGE_LIMIT} items; the search box is too big")
    features: list[Feature] = payload["features"]
    return features


def _is_usgs(feature: Feature) -> bool:
    """Other agencies' sites carry other prefixes, which the river loader can't read."""
    site_id = feature.get("id")
    return isinstance(site_id, str) and SITE_ID.fullmatch(site_id) is not None


def _stream_gauge(feature: Feature) -> StreamGauge:
    coordinates = feature["geometry"]["coordinates"]
    if not isinstance(coordinates, list) or len(coordinates) != 2:
        raise ValueError(f"coordinates {coordinates!r}")
    return StreamGauge(
        site_id=text(feature["id"]),
        name=text(feature["properties"]["monitoring_location_name"]),
        place=LatLon(lat=number(coordinates[1]), lon=number(coordinates[0])),
    )


def _day(value: object) -> date:
    return datetime.fromisoformat(text(value)).date()


def _bbox(box: Box) -> str:
    return f"{box.west:.4f},{box.south:.4f},{box.east:.4f},{box.north:.4f}"
