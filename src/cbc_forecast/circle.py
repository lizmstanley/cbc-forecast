import math
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from cbc_forecast.effort import EFFORT_MEASURES
from cbc_forecast.lake_ice.dnr import LAKE_ID
from cbc_forecast.lake_ice.load import TrackedLake
from cbc_forecast.land_cover.load import LatLon
from cbc_forecast.rivers.usgs import SITE_ID, Gauge

CIRCLES_DIR = Path("circles")
DEFAULT_CIRCLE = "bloomington"
CIRCLE_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")
RESULTS_SOURCES = ("mou", "audubon")
SUPPLEMENT_SOURCES = ("mou", "file")
LAKE_ICE_SOURCES = ("mn_dnr",)
# The same shapes the weather tables accept, so a typo stops here instead of at insert.
HOURLY_STATION = re.compile(r"[A-Z0-9]{3,4}")
DAILY_STATION = re.compile(r"[A-Z0-9]{3,6}")
DAILY_NETWORK = re.compile(r"[A-Z0-9_]+")
AUDUBON_CODE = re.compile(r"[A-Z0-9]{2,6}")
NON_EMPTY = re.compile(r".+")


class CircleSettingsError(ValueError):
    """A circle's settings file is missing, unreadable, or has a missing or invalid field."""

    def __init__(self, path: Path, detail: str) -> None:
        super().__init__(f"circle settings {path}: {detail}")
        self.path = path
        self.detail = detail


class CircleNameError(ValueError):
    """A circle name that is not a plain file name, so it could reach outside the folder."""

    def __init__(self, name: str) -> None:
        super().__init__(f"circle name must be lowercase letters, digits, - and _, got {name!r}")
        self.name = name


@dataclass(frozen=True)
class MouResults:
    """The MOU's published results; `circle_id` is the cid in the circle's MOU page URL."""

    circle_id: int


@dataclass(frozen=True)
class ReportFiles:
    """Report files the compiler made in the Audubon download's layout.

    @param path: a zip or folder, relative to the working directory.
    """

    path: Path


@dataclass(frozen=True)
class AudubonResults:
    """The compiler's own Audubon CBC data: the full download, or per-circle report files.

    @param code: the circle's Audubon count code; the files must be for this circle.
    @param download: Audubon's full download, from `[audubon_download]`: a zip or its
        unzipped folder, relative to the working directory; None when `files` are given instead.
    @param files: CSV reports from `[results]`, relative to the working directory; empty with a
        download.
    @param supplements: sources of counts newer than the download, in the order listed; empty
        without a download.
    @param accessed_on: the day the compiler received the download, from `[audubon_download]`;
        None when the settings leave it out or give `files`.
    """

    code: str
    download: Path | None
    files: tuple[Path, ...]
    supplements: tuple[MouResults | ReportFiles, ...]
    accessed_on: date | None


@dataclass(frozen=True)
class AirportStations:
    """IEM stations for a circle's airport weather.

    @param hourly: ASOS stations, most preferred first; a later station fills only a value the
        ones before it lack.
    @param daily: the daily climate record for snow depth and precipitation.
    @param daily_network: the IEM network the daily record belongs to.
    """

    hourly: tuple[str, ...]
    daily: str
    daily_network: str


@dataclass(frozen=True)
class NorthSnowStations:
    """IEM daily climate records for snow depth north of a circle.

    @param daily_network: the IEM network every one of the records belongs to.
    """

    daily: tuple[str, ...]
    daily_network: str


@dataclass(frozen=True)
class LakeIceSettings:
    """@param source: where ice-in and ice-out dates come from; `mn_dnr` is the Minnesota DNR.
    @param lakes: lakes in or near the circle.
    @param regional_lakes: lakes across the wider region, for how far freeze-up has spread.
    """

    source: str
    lakes: tuple[TrackedLake, ...]
    regional_lakes: tuple[TrackedLake, ...] = ()


@dataclass(frozen=True)
class CircleSettings:
    """Where each of a circle's data sources comes from.

    @param time_zone: the zone a count day and its weather window are local days in.
    @param north_snow: None when the circle has no snow depth stations up north.
    @param lake_ice: None when the circle has no lake ice source.
    @param rivers: USGS stream gauges in or near the circle; None when the circle has none.
    @param ice_gauges: USGS stream gauges upstream of the circle, for whether ice has reached
        the rivers feeding it.
    @param expected_effort: this year's expected effort by measure, from `[expected_effort]`;
        a measure left out takes its recent mean.
    """

    results: MouResults | AudubonResults
    center: LatLon
    time_zone: ZoneInfo
    airport: AirportStations
    north_snow: NorthSnowStations | None
    lake_ice: LakeIceSettings | None
    rivers: tuple[Gauge, ...] | None
    expected_effort: Mapping[str, float]
    ice_gauges: tuple[Gauge, ...] = ()


def circle_settings_path(name: str, circles_dir: Path = CIRCLES_DIR) -> Path:
    """@raises CircleNameError: the name is not lowercase letters, digits, `-`, and `_`."""
    if not CIRCLE_NAME.fullmatch(name):
        raise CircleNameError(name)
    return circles_dir / f"{name}.toml"


def load_circle_settings(path: Path) -> CircleSettings:
    """@raises CircleSettingsError: the file is missing or unreadable, or a field is invalid."""
    try:
        document = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as err:
        raise CircleSettingsError(path, f"cannot read: {err.strerror}") from err
    except UnicodeDecodeError as err:
        raise CircleSettingsError(path, "not UTF-8 text") from err
    except tomllib.TOMLDecodeError as err:
        raise CircleSettingsError(path, f"not valid TOML: {err}") from err
    fields = _Fields(path, document)
    rivers = fields.section("rivers") if "rivers" in document else None
    return CircleSettings(
        results=_bird_data(fields),
        center=_center(fields.section("center")),
        time_zone=_zone(path, fields.text("time_zone")),
        airport=_airport(fields.section("airport_weather")),
        north_snow=_north_snow(fields.section("north_snow")) if "north_snow" in document else None,
        lake_ice=_lake_ice(fields.section("lake_ice")) if "lake_ice" in document else None,
        rivers=_gauges(rivers, "gauges") if rivers is not None else None,
        expected_effort=(
            _expected_effort(fields.section("expected_effort"))
            if "expected_effort" in document
            else {}
        ),
        ice_gauges=(
            _gauges(rivers, "ice_gauges") if rivers is not None and rivers.has("ice_gauges") else ()
        ),
    )


class _Fields:
    """Typed reads of one table in a settings file, naming the field on any error."""

    def __init__(self, path: Path, table: Mapping[str, object], prefix: str = "") -> None:
        self._path = path
        self._table = table
        self._prefix = prefix

    def section(self, key: str) -> _Fields:
        value = self._get(key)
        if not isinstance(value, dict):
            raise self.error(key, "must be a table")
        return _Fields(self._path, value, f"{self._prefix}{key}.")

    def integer(self, key: str) -> int:
        value = self._get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            raise self.error(key, f"must be an integer, got {value!r}")
        return value

    def number(self, key: str) -> float:
        value = self._get(key)
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise self.error(key, f"must be a number, got {value!r}")
        return float(value)

    def keys(self) -> list[str]:
        return list(self._table)

    def text(self, key: str, pattern: re.Pattern[str] | None = None) -> str:
        value = self._get(key)
        if not isinstance(value, str) or (pattern is not None and not pattern.fullmatch(value)):
            raise self.error(key, f"invalid value {value!r}")
        return value

    def calendar_date(self, key: str) -> date:
        value = self._get(key)
        # TOML reads a date with a time as a datetime, which is also a date.
        if isinstance(value, datetime) or not isinstance(value, date):
            raise self.error(key, f"must be a date such as 2026-12-09, got {value!r}")
        return value

    def choice(self, key: str, allowed: tuple[str, ...]) -> str:
        value = self.text(key)
        if value not in allowed:
            raise self.error(key, f"must be one of {', '.join(allowed)}, got {value!r}")
        return value

    def texts(self, key: str, pattern: re.Pattern[str]) -> tuple[str, ...]:
        value = self._get(key)
        if not isinstance(value, list) or not value:
            raise self.error(key, "must be a non-empty list")
        if not all(isinstance(item, str) and pattern.fullmatch(item) for item in value):
            raise self.error(key, f"invalid value in {value!r}")
        if len(set(value)) != len(value):
            raise self.error(key, f"lists a value twice: {value!r}")
        return tuple(value)

    def tables(self, key: str) -> tuple[_Fields, ...]:
        value = self._get(key)
        if not isinstance(value, list) or not value:
            raise self.error(key, "must be a non-empty list")
        if not all(isinstance(item, dict) for item in value):
            raise self.error(key, "must be a list of tables")
        # Numbered from 1, the way a compiler counts entries in the file.
        return tuple(
            _Fields(self._path, item, f"{self._prefix}{key} {i} ")
            for i, item in enumerate(value, start=1)
        )

    def has(self, key: str) -> bool:
        return key in self._table

    def _get(self, key: str) -> object:
        if key not in self._table:
            raise self.error(key, "is missing")
        return self._table[key]

    def error(self, key: str, detail: str) -> CircleSettingsError:
        return CircleSettingsError(self._path, f"{self._prefix}{key} {detail}")


def _bird_data(fields: _Fields) -> MouResults | AudubonResults:
    """The circle's counts: an Audubon download with its supplements, or `[results]`."""
    if fields.has("audubon_download") == fields.has("results"):
        raise fields.error("audubon_download", "or [results] must be set, and not both")
    if fields.has("results"):
        if fields.has("supplement"):
            raise fields.error("supplement", "needs an [audubon_download] to add counts to")
        return _results(fields.section("results"))
    download = fields.section("audubon_download")
    return AudubonResults(
        code=download.text("audubon_code", AUDUBON_CODE),
        download=Path(download.text("path", NON_EMPTY)),
        files=(),
        supplements=_supplements(fields) if fields.has("supplement") else (),
        accessed_on=(
            download.calendar_date("accessed_on") if download.has("accessed_on") else None
        ),
    )


def _results(fields: _Fields) -> MouResults | AudubonResults:
    if fields.choice("source", RESULTS_SOURCES) == "audubon":
        return AudubonResults(
            code=fields.text("audubon_code", AUDUBON_CODE),
            download=None,
            files=tuple(Path(name) for name in fields.texts("files", NON_EMPTY)),
            supplements=(),
            accessed_on=None,
        )
    return _mou_results(fields)


def _mou_results(fields: _Fields) -> MouResults:
    circle_id = fields.integer("circle_id")
    if circle_id <= 0:
        raise fields.error("circle_id", f"must be positive, got {circle_id}")
    return MouResults(circle_id)


def _supplements(fields: _Fields) -> tuple[MouResults | ReportFiles, ...]:
    supplements = tuple(
        _mou_results(entry)
        if entry.choice("source", SUPPLEMENT_SOURCES) == "mou"
        else ReportFiles(Path(entry.text("path", NON_EMPTY)))
        for entry in fields.tables("supplement")
    )
    for later, supplement in enumerate(supplements):
        if supplement in supplements[:later]:
            first = supplements.index(supplement) + 1
            raise fields.error("supplement", f"{later + 1} repeats supplement {first}")
    return supplements


def _center(fields: _Fields) -> LatLon:
    lat, lon = fields.number("lat"), fields.number("lon")
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise fields.error("lat", f"and lon out of range: {lat},{lon}")
    return LatLon(lat=lat, lon=lon)


def _zone(path: Path, key: str) -> ZoneInfo:
    try:
        return ZoneInfo(key)
    except (ZoneInfoNotFoundError, ValueError) as err:
        raise CircleSettingsError(path, f"time_zone {key!r} is not a known time zone") from err


def _airport(fields: _Fields) -> AirportStations:
    return AirportStations(
        hourly=fields.texts("hourly_stations", HOURLY_STATION),
        daily=fields.text("daily_station", DAILY_STATION),
        daily_network=fields.text("daily_network", DAILY_NETWORK),
    )


def _north_snow(fields: _Fields) -> NorthSnowStations:
    return NorthSnowStations(
        daily=fields.texts("daily_stations", DAILY_STATION),
        daily_network=fields.text("daily_network", DAILY_NETWORK),
    )


def _lake_ice(fields: _Fields) -> LakeIceSettings:
    return LakeIceSettings(
        source=fields.choice("source", LAKE_ICE_SOURCES),
        lakes=_lakes(fields, "lakes"),
        regional_lakes=_lakes(fields, "regional_lakes") if fields.has("regional_lakes") else (),
    )


def _lakes(fields: _Fields, key: str) -> tuple[TrackedLake, ...]:
    lakes = tuple(
        TrackedLake(lake.text("dnr_lake_id", LAKE_ID), lake.text("name"))
        for lake in fields.tables(key)
    )
    ids = [lake.dnr_lake_id for lake in lakes]
    if len(set(ids)) != len(ids):
        raise fields.error(key, f"lists a lake twice: {ids}")
    return lakes


def _expected_effort(fields: _Fields) -> dict[str, float]:
    unknown = sorted(set(fields.keys()) - set(EFFORT_MEASURES))
    if unknown:
        raise fields.error(unknown[0], f"is not one of {', '.join(EFFORT_MEASURES)}")
    values = {name: fields.number(name) for name in fields.keys()}
    for name, value in values.items():
        if not math.isfinite(value) or value < 0:
            raise fields.error(name, f"must be 0 or more, got {value!r}")
    return values


def _gauges(fields: _Fields, key: str) -> tuple[Gauge, ...]:
    gauges = tuple(
        Gauge(
            gauge.text("site_id", SITE_ID),
            gauge.text("river", NON_EMPTY),
            gauge.text("name", NON_EMPTY),
        )
        for gauge in fields.tables(key)
    )
    ids = [gauge.site_id for gauge in gauges]
    if len(set(ids)) != len(ids):
        raise fields.error(key, f"lists a gauge twice: {ids}")
    return gauges
