import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from cbc_forecast.pooled.stand_ins import HEAVY, LIGHT, NONE, Conditions

NWS_URL = "https://api.weather.gov/"
HOUR = timedelta(hours=1)
DURATION = re.compile(r"P(?:(?P<days>[0-9]+)D)?(?:T(?:(?P<hours>[0-9]+)H)?)?")
KM_PER_MILE = 1.609344
MM_PER_INCH = 25.4

type HourlyValues = Mapping[datetime, float]


class NwsFormatError(ValueError):
    """An NWS response no longer has the structure the parser expects."""

    def __init__(self, url: str, detail: str) -> None:
        super().__init__(f"NWS response {url}: {detail}")
        self.url = url
        self.detail = detail


@dataclass(frozen=True)
class Layer:
    """One gridData layer: its key, the unit it must arrive in, and the conversion to ours."""

    key: str
    unit: str
    convert: Callable[[float], float]
    is_amount: bool


TEMPERATURE = Layer("temperature", "wmoUnit:degC", lambda c: c * 9 / 5 + 32, is_amount=False)
WIND_SPEED = Layer("windSpeed", "wmoUnit:km_h-1", lambda kmh: kmh / KM_PER_MILE, is_amount=False)
PRECIPITATION = Layer(
    "quantitativePrecipitation", "wmoUnit:mm", lambda mm: mm / MM_PER_INCH, is_amount=True
)
SNOWFALL = Layer("snowfallAmount", "wmoUnit:mm", lambda mm: mm / MM_PER_INCH, is_amount=True)
SKY_COVER = Layer("skyCover", "wmoUnit:percent", float, is_amount=False)
WIND_DIRECTION = Layer("windDirection", "wmoUnit:degree_(angle)", float, is_amount=False)
WEATHER = "weather"
# Coverages that say only that weather may come; an hour with nothing likelier reads as clear.
UNLIKELY_COVERAGES = frozenset({"slight_chance", "chance", "isolated", "scattered", "few"})
SNOW_KINDS = frozenset({"snow", "snow_showers"})
RAIN_KINDS = frozenset(
    {"rain", "rain_showers", "drizzle", "freezing_rain", "freezing_drizzle", "thunderstorms"}
)
FOG_KINDS = frozenset({"fog", "freezing_fog", "ice_fog"})
LIGHT_INTENSITIES = frozenset({None, "very_light", "light"})


@dataclass(frozen=True)
class HourlyForecast:
    """Forecast values for each UTC hour, keyed by the hour's start: °F, mph, and inches.

    An amount (precipitation, snowfall) given over several hours is split evenly across them.

    @param conditions: each hour's snow, rain, and fog, where the forecast gives them.
    @param sky_cover: each hour's percent of sky covered, where the forecast gives it.
    @param wind_direction_deg: where each hour's wind blows from, in degrees clockwise from
        north, where the forecast gives it.
    @param long_range_from: for each layer extended past the NWS forecast, by field name, the
        first hour taken from the longer-range forecast; empty for the NWS forecast alone.
    """

    temperature_f: HourlyValues
    wind_mph: HourlyValues
    precip_in: HourlyValues
    snowfall_in: HourlyValues
    conditions: Mapping[datetime, Conditions] = field(default_factory=dict)
    sky_cover: HourlyValues = field(default_factory=dict)
    wind_direction_deg: HourlyValues = field(default_factory=dict)
    long_range_from: Mapping[str, datetime] = field(default_factory=dict)


def fetch_hourly_forecast(
    get_bytes: Callable[[str], bytes], lat: float, lon: float
) -> HourlyForecast:
    """The forecast grid covering the point, one request for the point and one for its grid.

    @raises NwsFormatError: a response does not parse.
    """
    url = points_url(lat, lon)
    grid_url = parse_grid_data_url(get_bytes(url), url)
    return parse_grid_data(get_bytes(grid_url), grid_url)


def points_url(lat: float, lon: float) -> str:
    """NWS redirects coordinates with more than 4 decimals, so they are rounded to 4."""
    return f"{NWS_URL}points/{lat:.4f},{lon:.4f}"


def parse_grid_data_url(body: bytes, url: str) -> str:
    """@raises NwsFormatError: no forecastGridData URL on api.weather.gov."""
    grid_url = _properties(body, url).get("forecastGridData")
    if not isinstance(grid_url, str) or not grid_url.startswith(NWS_URL):
        raise NwsFormatError(url, f"forecastGridData {grid_url!r} is not an {NWS_URL} URL")
    return grid_url


def parse_grid_data(body: bytes, url: str) -> HourlyForecast:
    """@raises NwsFormatError: a layer is missing, in another unit, or has an unreadable time."""
    properties = _properties(body, url)
    return HourlyForecast(
        temperature_f=_hourly(properties, TEMPERATURE, url),
        wind_mph=_hourly(properties, WIND_SPEED, url),
        precip_in=_hourly(properties, PRECIPITATION, url),
        snowfall_in=_hourly(properties, SNOWFALL, url),
        conditions=_conditions(properties, url),
        sky_cover=_pooled_only(properties, SKY_COVER, url),
        wind_direction_deg=_pooled_only(properties, WIND_DIRECTION, url),
    )


def local_midnight(day: date, zone: ZoneInfo) -> datetime:
    return datetime.combine(day, time(), tzinfo=zone).astimezone(UTC)


def local_day(moment: datetime, zone: ZoneInfo) -> date:
    return moment.astimezone(zone).date()


def hours_on(values: HourlyValues, day: date, zone: ZoneInfo) -> list[float]:
    """The values of the hours that start on the local day."""
    return [value for hour, value in sorted(values.items()) if local_day(hour, zone) == day]


def ends_at(values: HourlyValues) -> datetime:
    """The end of the last hour; parsing guarantees at least one."""
    return max(values) + HOUR


def _properties(body: bytes, url: str) -> Mapping[str, object]:
    try:
        document = json.loads(body)
    except ValueError as err:
        raise NwsFormatError(url, "not JSON") from err
    properties = document.get("properties") if isinstance(document, dict) else None
    if not isinstance(properties, dict):
        raise NwsFormatError(url, "no properties object")
    return properties


def _hourly(properties: Mapping[str, object], layer: Layer, url: str) -> dict[datetime, float]:
    grid = properties.get(layer.key)
    if not isinstance(grid, dict) or not isinstance(grid.get("values"), list):
        raise NwsFormatError(url, f"no {layer.key} layer")
    if grid.get("uom") != layer.unit:
        raise NwsFormatError(url, f"{layer.key} in {grid.get('uom')!r}, expected {layer.unit}")
    hourly: dict[datetime, float] = {}
    for entry in grid["values"]:
        if not isinstance(entry, dict) or entry.get("value") is None:
            continue
        hours = _interval_hours(entry.get("validTime"), url)
        value = layer.convert(_number(entry["value"], layer.key, url))
        share = value / len(hours) if layer.is_amount else value
        hourly.update((hour, share) for hour in hours)
    if not hourly:
        raise NwsFormatError(url, f"no {layer.key} values")
    return hourly


def _pooled_only(properties: Mapping[str, object], layer: Layer, url: str) -> HourlyValues:
    """A layer only the pooled forecast reads, so one that is missing or doesn't parse leaves
    its hours out instead of stopping the forecast."""
    try:
        return _hourly(properties, layer, url)
    except NwsFormatError:
        return {}


def _conditions(properties: Mapping[str, object], url: str) -> dict[datetime, Conditions]:
    """Each hour's conditions from the weather layer. Only the pooled forecast reads them, so a
    missing layer or an entry that doesn't parse leaves its hours out instead of stopping the
    forecast."""
    grid = properties.get(WEATHER)
    entries = grid.get("values") if isinstance(grid, dict) else None
    if not isinstance(entries, list):
        return {}
    conditions: dict[datetime, Conditions] = {}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("value"), list):
            continue
        try:
            hours = _interval_hours(entry.get("validTime"), url)
        except NwsFormatError:
            continue
        hour_conditions = _weather_conditions(entry["value"])
        conditions.update((hour, hour_conditions) for hour in hours)
    return conditions


def _weather_conditions(reports: list[object]) -> Conditions:
    snow = rain = NONE
    is_foggy = False
    for report in reports:
        if not isinstance(report, dict):
            continue
        coverage, kind, intensity = (
            value if isinstance(value, str) else None
            for value in (report.get("coverage"), report.get("weather"), report.get("intensity"))
        )
        if coverage in UNLIKELY_COVERAGES:
            continue
        level = LIGHT if intensity in LIGHT_INTENSITIES else HEAVY
        if kind in SNOW_KINDS:
            snow = max(snow, level)
        if kind in RAIN_KINDS:
            rain = max(rain, level)
        is_foggy = is_foggy or kind in FOG_KINDS
    return Conditions(snow, rain, is_foggy)


def _interval_hours(valid_time: object, url: str) -> list[datetime]:
    """The hour starts inside an ISO 8601 interval like 2026-12-18T06:00:00+00:00/PT6H."""
    start_text, _, duration_text = str(valid_time).partition("/")
    duration = DURATION.fullmatch(duration_text)
    try:
        start = datetime.fromisoformat(start_text)
    except ValueError as err:
        raise NwsFormatError(url, f"unreadable validTime {valid_time!r}") from err
    if start.tzinfo is None:
        raise NwsFormatError(url, f"validTime {valid_time!r} has no UTC offset")
    if duration is None or start.minute or start.second:
        raise NwsFormatError(url, f"validTime {valid_time!r} is not whole hours")
    count = 24 * int(duration["days"] or 0) + int(duration["hours"] or 0)
    if count == 0:
        raise NwsFormatError(url, f"validTime {valid_time!r} has no duration")
    return [start.astimezone(UTC) + i * HOUR for i in range(count)]


def _number(value: object, key: str, url: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise NwsFormatError(url, f"{key} value {value!r} is not a number")
    return float(value)
