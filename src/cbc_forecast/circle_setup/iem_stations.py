import csv
import json
import re
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from urllib.parse import urlencode

from cbc_forecast.airport_weather.iem import IEM_URL, MISSING, IemFormatError
from cbc_forecast.circle_setup.geo import Box
from cbc_forecast.circle_setup.json_values import number, text
from cbc_forecast.land_cover.load import LatLon

NETWORKS_URL = "https://mesonet.agron.iastate.edu/api/1/networks.json"
STATIONS_URL = "https://mesonet.agron.iastate.edu/geojson/network/{network}.geojson"
ASOS_NETWORK = re.compile(r"[A-Z0-9_]+_ASOS")
CLIMATE_NETWORK = re.compile(r"[A-Z]{2}CLIMATE")
# IEM's threaded records join a city's records into one long series, such as MNTMSP.
THREADED_RECORD = re.compile(r"[A-Z]{2}T[A-Z0-9]{3}")
# A co-op station; XX0000 is the state average.
COOP_STATION = re.compile(r"[A-Z]{2}(?!0000)[0-9]{4}")
SNOW_COLUMNS = ["station", "station_name", "day", "doy", "snowd"]
# PostGIS extended WKB: byte order, geometry type with the SRID flag, SRID, rings, points.
_WKB_HEADER = struct.Struct("<BIIII")
_POLYGON_WITH_SRID = 0x20000003


@dataclass(frozen=True)
class Network:
    network_id: str
    box: Box


@dataclass(frozen=True)
class Station:
    """One station in an IEM network listing.

    @param archive_begin: the first day IEM holds; None when IEM lists none.
    """

    network: str
    station_id: str
    name: str
    place: LatLon
    archive_begin: date | None
    is_online: bool


@dataclass(frozen=True)
class CountSeasons:
    """Count-season days, Dec 14 through Jan 5, for the seasons starting in each year."""

    first_year: int
    last_year: int

    @property
    def first_day(self) -> date:
        return date(self.first_year, 12, 14)

    @property
    def last_day(self) -> date:
        return date(self.last_year + 1, 1, 5)

    @property
    def day_count(self) -> int:
        return (self.last_year - self.first_year + 1) * 23

    def has(self, day: date) -> bool:
        in_season = (day.month == 12 and day.day >= 14) or (day.month == 1 and day.day <= 5)
        return in_season and self.first_day <= day <= self.last_day


def stations_url(network_id: str) -> str:
    if not re.fullmatch(r"[A-Z0-9_]+", network_id):
        raise ValueError(f"IEM: network id must be letters, digits, and _, got {network_id!r}")
    return STATIONS_URL.format(network=network_id)


def parse_networks(body: bytes, url: str) -> tuple[Network, ...]:
    """Every network IEM lists with a bounding box.

    @raises IemFormatError: not IEM's network list, or a box does not parse.
    """
    try:
        rows = json.loads(body)["data"]
        return tuple(
            Network(row["id"], _box(row["extent"])) for row in rows if row.get("extent") is not None
        )
    except (ValueError, KeyError, TypeError, struct.error) as err:
        raise IemFormatError(url, f"unexpected network list: {err}") from err


def parse_stations(body: bytes, url: str, network_id: str) -> tuple[Station, ...]:
    """@raises IemFormatError: not a station list for the network."""
    try:
        features = json.loads(body)["features"]
        return tuple(_station(feature["properties"], feature["geometry"]) for feature in features)
    except (ValueError, KeyError, TypeError) as err:
        raise IemFormatError(url, f"unexpected station list for {network_id}: {err}") from err


def snow_depth_url(station: Station, seasons: CountSeasons) -> str:
    first, last = seasons.first_day, seasons.last_day
    query = urlencode(
        [
            ("network", station.network),
            ("stations", station.station_id),
            ("year1", first.year),
            ("month1", first.month),
            ("day1", first.day),
            ("year2", last.year),
            ("month2", last.month),
            ("day2", last.day),
            ("vars", "snowd"),
            ("what", "download"),
            ("delim", "comma"),
        ]
    )
    return f"{IEM_URL}coop.py?{query}"


def snow_depth_share(body: bytes, url: str, station: Station, seasons: CountSeasons) -> float:
    """The share of count-season days in the seasons with a snow depth reading.

    @raises IemFormatError: the header, a station, or a date is not what was asked for.
    """
    days = {day for day in _snow_depth_days(body, url, station.station_id) if seasons.has(day)}
    return len(days) / seasons.day_count


def _snow_depth_days(body: bytes, url: str, station_id: str) -> Iterator[date]:
    lines = [line for line in body.decode("utf-8").splitlines() if not line.startswith("#")]
    reader = csv.DictReader(lines)
    if reader.fieldnames != SNOW_COLUMNS:
        raise IemFormatError(url, f"columns {reader.fieldnames}, expected {SNOW_COLUMNS}")
    for row in reader:
        if row["station"] != station_id:
            raise IemFormatError(url, f"row for station {row['station']!r}, asked for {station_id}")
        if row["snowd"] in (MISSING, ""):
            continue
        try:
            yield date.fromisoformat(row["day"].replace("/", "-"))
        except ValueError as err:
            raise IemFormatError(url, f"unreadable day {row['day']!r}") from err


def _box(extent: str) -> Box:
    """The bounding box of a polygon in PostGIS extended WKB, as hex."""
    raw = bytes.fromhex(extent)
    order, kind, _srid, rings, points = _WKB_HEADER.unpack_from(raw)
    if order != 1 or kind != _POLYGON_WITH_SRID or rings != 1 or points < 4:
        raise ValueError(f"extent is not a little-endian polygon: {extent[:20]}...")
    coordinates = struct.unpack_from(f"<{2 * points}d", raw, _WKB_HEADER.size)
    lons, lats = coordinates[0::2], coordinates[1::2]
    return Box(south=min(lats), west=min(lons), north=max(lats), east=max(lons))


def _station(properties: dict[str, object], geometry: dict[str, object]) -> Station:
    coordinates = geometry["coordinates"]
    if not isinstance(coordinates, list) or len(coordinates) != 2:
        raise ValueError(f"coordinates {coordinates!r}")
    begin = properties["archive_begin"]
    return Station(
        network=text(properties["network"]),
        station_id=text(properties["sid"]),
        name=text(properties["sname"]),
        place=LatLon(lat=number(coordinates[1]), lon=number(coordinates[0])),
        archive_begin=None if begin is None else date.fromisoformat(text(begin)),
        is_online=properties["online"] is True,
    )
