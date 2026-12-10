import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from enum import StrEnum
from statistics import fmean
from zoneinfo import ZoneInfo

# Christmas Bird Count parties work daylight hours, which in late December run about 7:30 AM
# to 4:30 PM in the US.
COUNT_HOURS = (time(7), time(17))
MIN_COUNT_HOURS = 8
DAYS_BEFORE = 3
MIN_HOURS_BEFORE = 60
WIND_CHILL_MAX_F = 50.0
WIND_CHILL_MIN_MPH = 3.0
KNOTS_TO_MPH = 1.15078
DESCRIPTORS = ("MI", "PR", "BC", "DR", "BL", "SH", "TS", "FZ")
BLOWING = ("DR", "BL")


class Precipitation(StrEnum):
    SNOW = "snow"
    RAIN = "rain"
    FREEZING_RAIN = "freezing_rain"
    FOG = "fog"


SNOW_HOURS = "snow_hours_share"
RAIN_HOURS = "rain_hours_share"
FREEZING_RAIN_HOURS = "freezing_rain_hours_share"
FOG_HOURS = "fog_hours_share"
STRONGEST_WIND = "strongest_wind_mph"
LOWEST_WIND_CHILL = "lowest_wind_chill_f"
NORTH_WIND_BEFORE = "north_wind_before_mph"
SHARE_BY_KIND = {
    Precipitation.SNOW: SNOW_HOURS,
    Precipitation.RAIN: RAIN_HOURS,
    Precipitation.FREEZING_RAIN: FREEZING_RAIN_HOURS,
    Precipitation.FOG: FOG_HOURS,
}


@dataclass(frozen=True)
class Report:
    """One hourly report.

    @param present_weather: METAR present-weather codes, such as '-SN BR'; None when the report
        gives none.
    """

    observed_at: datetime
    temperature_f: float | None
    wind_mph: float | None
    wind_direction_deg: float | None
    gust_mph: float | None
    present_weather: str | None


def precipitation(codes: str | None) -> frozenset[Precipitation]:
    """The kinds of weather falling or hanging at the station: blowing snow, mist, and weather
    only in the vicinity don't count."""
    kinds: set[Precipitation] = set()
    for token in (codes or "").split():
        body = token.lstrip("+-")
        if body.startswith("VC"):
            continue
        descriptor = body[:2] if body[:2] in DESCRIPTORS else ""
        rest = body[len(descriptor) :]
        phenomena = {rest[i : i + 2] for i in range(0, len(rest), 2)}
        if "FG" in phenomena:
            kinds.add(Precipitation.FOG)
        if phenomena & {"RA", "DZ"}:
            is_freezing = descriptor == "FZ"
            kinds.add(Precipitation.FREEZING_RAIN if is_freezing else Precipitation.RAIN)
        if phenomena & {"SN", "SG"} and descriptor not in BLOWING:
            kinds.add(Precipitation.SNOW)
    return frozenset(kinds)


def wind_chill_f(temperature_f: float, wind_mph: float) -> float:
    """The NWS wind chill (2001), or the temperature where the formula doesn't apply."""
    if temperature_f > WIND_CHILL_MAX_F or wind_mph < WIND_CHILL_MIN_MPH:
        return temperature_f
    speed = math.pow(wind_mph, 0.16)
    return 35.74 + 0.6215 * temperature_f - 35.75 * speed + 0.4275 * temperature_f * speed


def count_hour_measures(
    reports: Sequence[Report], count_date: date, zone: ZoneInfo
) -> dict[str, float]:
    """Each count-hour measure with at least `MIN_COUNT_HOURS` reports to go on: the share of
    reports with each kind of precipitation, the strongest wind or gust, and the lowest wind
    chill.

    Reports stored before direction, gusts, and present weather were loaded have none of the
    three, so with no direction in count hours the shares and strongest wind are left out
    rather than read as dry, gust-free hours."""
    start, end = (datetime.combine(count_date, t, tzinfo=zone) for t in COUNT_HOURS)
    hours = [r for r in reports if start <= r.observed_at < end]
    is_detailed = any(r.wind_direction_deg is not None for r in hours)
    measures: dict[str, float] = {}
    if is_detailed and len(hours) >= MIN_COUNT_HOURS:
        kinds = [precipitation(r.present_weather) for r in hours]
        measures |= {name: fmean(kind in k for k in kinds) for kind, name in SHARE_BY_KIND.items()}
    strongest = (
        _over_hours(
            hours,
            lambda r: None if r.wind_mph is None else max(r.wind_mph, r.gust_mph or 0.0),
            max,
        )
        if is_detailed
        else None
    )
    chill = _over_hours(
        hours,
        lambda r: (
            None
            if r.temperature_f is None or r.wind_mph is None
            else wind_chill_f(r.temperature_f, r.wind_mph)
        ),
        min,
    )
    named = {STRONGEST_WIND: strongest, LOWEST_WIND_CHILL: chill}
    return measures | {name: value for name, value in named.items() if value is not None}


def north_wind_before(reports: Sequence[Report], count_date: date, zone: ZoneInfo) -> float | None:
    """The mean wind component from the north, in mph, over the `DAYS_BEFORE` local days before
    the count; a wind from the south is negative. None with fewer than `MIN_HOURS_BEFORE`
    reports of speed and direction."""
    start = datetime.combine(count_date - timedelta(days=DAYS_BEFORE), time(), tzinfo=zone)
    end = datetime.combine(count_date, time(), tzinfo=zone)
    components = [
        r.wind_mph * math.cos(math.radians(r.wind_direction_deg))
        for r in reports
        if start <= r.observed_at < end
        and r.wind_mph is not None
        and r.wind_direction_deg is not None
    ]
    return fmean(components) if len(components) >= MIN_HOURS_BEFORE else None


def _over_hours(
    hours: Sequence[Report],
    value: Callable[[Report], float | None],
    pick: Callable[[list[float]], float],
) -> float | None:
    values = [v for v in map(value, hours) if v is not None]
    return pick(values) if len(values) >= MIN_COUNT_HOURS else None


def detail_values(
    by_station: Sequence[Sequence[Report]], count_date: date, zone: ZoneInfo
) -> dict[str, float]:
    """Each measure from the first station, in preference order, that has it.

    @param by_station: each station's reports from `DAYS_BEFORE` days before the count through
        count day.
    """
    values: dict[str, float] = {}
    for reports in by_station:
        north = north_wind_before(reports, count_date, zone)
        found = count_hour_measures(reports, count_date, zone)
        if north is not None:
            found[NORTH_WIND_BEFORE] = north
        values = found | values
    return values
