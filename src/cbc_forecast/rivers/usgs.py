import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit

from cbc_forecast.airport_weather.iem import Window

DAILY_URL = "https://api.waterdata.usgs.gov/ogcapi/v1/collections/daily/items"
DAILY_MEAN = "00003"
APPROVED = "Approved"
PROVISIONAL = "Provisional"
# A window holds at most 15 days of 2 measures, so one page covers it.
PAGE_LIMIT = 100
PROPERTIES = (
    "monitoring_location_id",
    "time",
    "parameter_code",
    "statistic_id",
    "value",
    "unit_of_measure",
    "approval_status",
    "qualifier",
)


@dataclass(frozen=True)
class Gauge:
    site_id: str
    river: str
    name: str


@dataclass(frozen=True)
class Measure:
    name: str
    parameter_code: str
    unit: str


SITE_ID = re.compile(r"USGS-[0-9]{8,15}")
MEASURES = {
    m.parameter_code: m
    for m in (
        Measure("discharge_cfs", "00060", "ft^3/s"),
        Measure("water_temp_c", "00010", "degC"),
    )
}


class UsgsFormatError(ValueError):
    """A USGS download no longer has the structure the parser expects."""

    def __init__(self, url: str, detail: str) -> None:
        super().__init__(f"USGS download {url}: {detail}")
        self.url = url
        self.detail = detail


@dataclass(frozen=True)
class Reading:
    site_id: str
    observed_on: date
    measure: str
    value: float
    is_approved: bool
    qualifiers: tuple[str, ...]


def daily_url(site_id: str, window: Window) -> str:
    """Daily means of every measure for one gauge; both day bounds are inclusive."""
    query = urlencode(
        [
            ("f", "json"),
            ("monitoring_location_id", site_id),
            ("parameter_code", ",".join(MEASURES)),
            ("statistic_id", DAILY_MEAN),
            ("time", f"{window.first_day.isoformat()}/{window.target.isoformat()}"),
            ("limit", PAGE_LIMIT),
            ("properties", ",".join(PROPERTIES)),
            ("skipGeometry", "true"),
        ]
    )
    return f"{DAILY_URL}?{query}"


def cache_file_name(url: str) -> str:
    """The gauge and days a daily URL asks for, plus a digest of the whole URL, since the URL
    itself is too long for a file name."""
    query = parse_qs(urlsplit(url).query)
    site_id = query["monitoring_location_id"][0]
    days = query["time"][0].replace("/", "_")
    digest = hashlib.sha256(url.encode()).hexdigest()[:12]
    return f"{site_id}_{days}_{digest}.json"


def parse_daily(body: bytes, url: str, site_id: str, window: Window) -> tuple[Reading, ...]:
    """Readings with a value; a day USGS publishes with no value is left out.

    @raises UsgsFormatError: the download is not one page of daily means for this gauge and
        window, or a field is not what was asked for.
    """
    features = _features(body, url)
    readings = tuple(
        reading
        for feature in features
        if (reading := _reading(_properties(feature, url), url, site_id, window)) is not None
    )
    keys = [(r.observed_on, r.measure) for r in readings]
    if len(set(keys)) != len(keys):
        raise UsgsFormatError(url, "more than one value for a day and measure")
    return readings


def is_final(body: bytes) -> bool:
    """Whether a download holds readings and USGS has approved every one, so a saved copy
    will not go stale."""
    try:
        features = _features(body, "")
    except UsgsFormatError:
        return False
    return bool(features) and all(
        isinstance(f, dict)
        and isinstance(f.get("properties"), dict)
        and f["properties"].get("approval_status") == APPROVED
        for f in features
    )


def _features(body: bytes, url: str) -> list[Any]:
    try:
        document = json.loads(body)
    except ValueError as err:
        raise UsgsFormatError(url, "not JSON") from err
    if not isinstance(document, dict) or not isinstance(document.get("features"), list):
        raise UsgsFormatError(url, "no features list")
    links = document.get("links") or []
    if any(isinstance(link, dict) and link.get("rel") == "next" for link in links):
        raise UsgsFormatError(url, f"more than one page at limit {PAGE_LIMIT}")
    features: list[Any] = document["features"]
    return features


def _properties(feature: Any, url: str) -> Mapping[str, Any]:
    properties = feature.get("properties") if isinstance(feature, dict) else None
    if not isinstance(properties, dict):
        raise UsgsFormatError(url, "a feature has no properties")
    return properties


def _reading(
    properties: Mapping[str, Any], url: str, site_id: str, window: Window
) -> Reading | None:
    _expect(properties, "monitoring_location_id", site_id, url)
    _expect(properties, "statistic_id", DAILY_MEAN, url)
    code = properties.get("parameter_code")
    measure = MEASURES.get(code) if isinstance(code, str) else None
    if measure is None:
        raise UsgsFormatError(url, f"parameter {code!r}")
    _expect(properties, "unit_of_measure", measure.unit, url)
    observed_on = _parsed(properties.get("time"), url, date.fromisoformat)
    if not window.first_day <= observed_on <= window.target:
        raise UsgsFormatError(url, f"day {observed_on} outside the window")
    status = properties.get("approval_status")
    if status not in (APPROVED, PROVISIONAL):
        raise UsgsFormatError(url, f"approval status {status!r}")
    missing = [name for name in ("value", "qualifier") if name not in properties]
    if missing:
        raise UsgsFormatError(url, f"no {', '.join(missing)} field")
    if properties["value"] is None:
        return None
    return Reading(
        site_id=site_id,
        observed_on=observed_on,
        measure=measure.name,
        value=_parsed(properties["value"], url, _finite),
        is_approved=status == APPROVED,
        qualifiers=_qualifiers(properties.get("qualifier"), url),
    )


def _expect(properties: Mapping[str, Any], name: str, expected: str, url: str) -> None:
    if properties.get(name) != expected:
        raise UsgsFormatError(url, f"{name} {properties.get(name)!r}, asked for {expected!r}")


def _qualifiers(value: Any, url: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(q, str) for q in value):
        raise UsgsFormatError(url, f"qualifier {value!r}")
    return tuple(value)


def _finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(text)
    return value


def _parsed[T](value: Any, url: str, parse: Callable[[str], T]) -> T:
    if not isinstance(value, str):
        raise UsgsFormatError(url, f"unreadable value {value!r}")
    try:
        return parse(value)
    except ValueError as err:
        raise UsgsFormatError(url, f"unreadable value {value!r}") from err
