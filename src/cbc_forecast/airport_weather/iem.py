import csv
from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

IEM_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/"
DAYS_BEFORE = 14
MISSING = "M"
SKY_LAYERS = ["skyc1", "skyc2", "skyc3", "skyc4"]
HOURLY_DATA = ["tmpf", "sknt", "drct", "gust", "wxcodes", *SKY_LAYERS]
HOURLY_COLUMNS = ["station", "valid", *HOURLY_DATA]
DAILY_COLUMNS = ["station", "station_name", "day", "doy", "snowd", "precip"]


class IemFormatError(ValueError):
    """An IEM download no longer has the structure the parser expects."""

    def __init__(self, url: str, detail: str) -> None:
        super().__init__(f"IEM download {url}: {detail}")
        self.url = url
        self.detail = detail


@dataclass(frozen=True)
class Window:
    """A target day and the days before it, as local days in the zone."""

    target: date
    zone: ZoneInfo

    @property
    def first_day(self) -> date:
        return self.target - timedelta(days=DAYS_BEFORE)

    @property
    def starts_at(self) -> datetime:
        return _local_midnight(self.first_day, self.zone)

    @property
    def ends_at(self) -> datetime:
        return _local_midnight(self.target + timedelta(days=1), self.zone)


@dataclass(frozen=True)
class HourlyObservation:
    station: str
    observed_at: datetime
    temperature_f: float | None
    wind_speed_kt: float | None
    wind_direction_deg: float | None
    gust_kt: float | None
    present_weather: str | None
    sky_cover: str | None = None


@dataclass(frozen=True)
class DailyObservation:
    station: str
    observed_on: date
    snow_depth_in: float | None
    precip_in: float | None


def hourly_url(station: str, window: Window) -> str:
    """Routine hourly reports only, so each hour counts once in a day's mean."""
    query = urlencode(
        [
            ("station", station),
            *(("data", name) for name in HOURLY_DATA),
            ("sts", _utc_text(window.starts_at)),
            ("ets", _utc_text(window.ends_at)),
            ("tz", "Etc/UTC"),
            ("format", "onlycomma"),
            ("latlon", "no"),
            ("elev", "no"),
            ("missing", MISSING),
            ("report_type", "3"),
        ]
    )
    return f"{IEM_URL}asos.py?{query}"


def daily_url(stations: Sequence[str], network: str, window: Window) -> str:
    """The daily climate record for each station; both day bounds are inclusive."""
    first, last = window.first_day, window.target
    query = urlencode(
        [
            ("network", network),
            *(("stations", station) for station in stations),
            ("year1", first.year),
            ("month1", first.month),
            ("day1", first.day),
            ("year2", last.year),
            ("month2", last.month),
            ("day2", last.day),
            ("vars", "snowd"),
            ("vars", "precip"),
            ("what", "download"),
            ("delim", "comma"),
        ]
    )
    return f"{IEM_URL}coop.py?{query}"


def parse_hourly(
    body: bytes, url: str, station: str, window: Window
) -> tuple[HourlyObservation, ...]:
    """@raises IemFormatError: the header, a station, or a timestamp is not what was asked for."""
    observations = tuple(
        HourlyObservation(
            station=station,
            observed_at=_utc_timestamp(row["valid"], url),
            temperature_f=_reading(row["tmpf"], url),
            wind_speed_kt=_reading(row["sknt"], url),
            wind_direction_deg=_reading(row["drct"], url),
            gust_kt=_reading(row["gust"], url),
            present_weather=None if row["wxcodes"] == MISSING else row["wxcodes"],
            sky_cover=_sky_cover(row),
        )
        for row in _rows(body, url, HOURLY_COLUMNS, (station,))
    )
    outside = [
        o.observed_at
        for o in observations
        if not window.starts_at <= o.observed_at < window.ends_at
    ]
    if outside:
        raise IemFormatError(url, f"reports outside the window, first at {outside[0]}")
    return observations


def parse_daily(
    body: bytes, url: str, stations: Collection[str], window: Window
) -> tuple[DailyObservation, ...]:
    """@raises IemFormatError: the header, a station, or a date is not what was asked for."""
    observations = tuple(
        DailyObservation(
            station=row["station"],
            observed_on=_parsed(row["day"], url, _slash_date),
            snow_depth_in=_reading(row["snowd"], url),
            precip_in=_reading(row["precip"], url),
        )
        for row in _rows(body, url, DAILY_COLUMNS, stations)
    )
    outside = [
        o.observed_on
        for o in observations
        if not window.first_day <= o.observed_on <= window.target
    ]
    if outside:
        raise IemFormatError(url, f"days outside the window, first {outside[0]}")
    return observations


def _rows(
    body: bytes, url: str, columns: list[str], stations: Collection[str]
) -> Iterator[dict[str, str]]:
    lines = [line for line in body.decode("utf-8").splitlines() if not line.startswith("#")]
    reader = csv.DictReader(lines)
    if reader.fieldnames != columns:
        raise IemFormatError(url, f"columns {reader.fieldnames}, expected {columns}")
    for row in reader:
        if row["station"] not in stations:
            raise IemFormatError(
                url, f"row for station {row['station']!r}, asked for {', '.join(stations)}"
            )
        yield row


def _sky_cover(row: dict[str, str]) -> str | None:
    """The layers' codes, lowest first, space-separated; None when no layer has one."""
    codes = [row[layer].strip() for layer in SKY_LAYERS]
    return " ".join(c for c in codes if c not in ("", MISSING)) or None


def _reading(text: str, url: str) -> float | None:
    if text == MISSING:
        return None
    return _parsed(text, url, float)


def _utc_timestamp(text: str, url: str) -> datetime:
    return _parsed(text, url, datetime.fromisoformat).replace(tzinfo=UTC)


def _slash_date(text: str) -> date:
    return date.fromisoformat(text.replace("/", "-"))


def _parsed[T](text: str, url: str, parse: Callable[[str], T]) -> T:
    try:
        return parse(text)
    except ValueError as err:
        raise IemFormatError(url, f"unreadable value {text!r}") from err


def _local_midnight(day: date, zone: ZoneInfo) -> datetime:
    return datetime.combine(day, time(), tzinfo=zone).astimezone(UTC)


def _utc_text(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%MZ")
