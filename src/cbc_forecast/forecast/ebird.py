import json
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TypeIs
from urllib.parse import urlencode

from cbc_forecast.fetch import PoliteDownloader

EBIRD_URL = "https://api.ebird.org/v2/data/obs/geo/recent"
KEY_VARIABLE = "EBIRD_API_KEY"
KEY_HEADER = "X-eBirdApiToken"
# The circle's radius is 7.5 miles, 12.07 km; the API takes whole km, so 13 reaches past
# its edge and sightings are then clipped to the circle.
RADIUS_KM = 13
DAYS_BACK = 7
CREDIT = "Recent sightings from eBird (https://ebird.org)"


class EbirdFormatError(ValueError):
    """An eBird response no longer has the structure the parser expects."""

    def __init__(self, url: str, detail: str) -> None:
        super().__init__(f"eBird response {url}: {detail}")
        self.url = url
        self.detail = detail


@dataclass(frozen=True)
class Sighting:
    common_name: str
    lat: float
    lon: float


@dataclass(frozen=True)
class RecentSightings:
    """Model species with a sighting inside the circle, and eBird names that match none."""

    species: frozenset[str]
    unmatched: tuple[str, ...]


def keyed_downloader(environ: Mapping[str, str]) -> PoliteDownloader | None:
    """A downloader carrying the forecaster's own key from the environment; None without one.

    The key goes in a header, never the URL, so logged URLs and errors never carry it, and
    the header is not passed on to a redirect target.
    """
    key = environ.get(KEY_VARIABLE)
    return PoliteDownloader(secret_headers={KEY_HEADER: key}) if key else None


def fetch_recent(get_bytes: Callable[[str], bytes], lat: float, lon: float) -> tuple[Sighting, ...]:
    """The latest sighting of each species reported near the point in the last 7 days.

    @raises EbirdFormatError: the response does not parse.
    """
    url = recent_url(lat, lon)
    return parse_recent(get_bytes(url), url)


def recent_url(lat: float, lon: float) -> str:
    query = urlencode(
        [("lat", f"{lat:.4f}"), ("lng", f"{lon:.4f}"), ("dist", RADIUS_KM), ("back", DAYS_BACK)]
    )
    return f"{EBIRD_URL}?{query}"


def parse_recent(body: bytes, url: str) -> tuple[Sighting, ...]:
    """@raises EbirdFormatError: not a list of observations with a name and a location."""
    try:
        observations = json.loads(body)
    except ValueError as err:
        raise EbirdFormatError(url, "not JSON") from err
    if not isinstance(observations, list):
        raise EbirdFormatError(url, "not a list of observations")
    return tuple(_sighting(o, url) for o in observations)


def match(inside: Sequence[Sighting], species: Collection[str]) -> RecentSightings:
    names = {s.common_name for s in inside}
    return RecentSightings(frozenset(names & set(species)), tuple(sorted(names - set(species))))


def _sighting(observation: object, url: str) -> Sighting:
    if not isinstance(observation, dict):
        raise EbirdFormatError(url, f"observation {observation!r} is not an object")
    name, lat, lon = (observation.get(k) for k in ("comName", "lat", "lng"))
    if not isinstance(name, str) or not _is_number(lat) or not _is_number(lon):
        raise EbirdFormatError(url, f"observation {observation!r} lacks comName, lat, or lng")
    return Sighting(name, float(lat), float(lon))


def _is_number(value: object) -> TypeIs[int | float]:
    return isinstance(value, int | float) and not isinstance(value, bool)
