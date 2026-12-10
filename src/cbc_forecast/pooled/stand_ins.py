import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time
from statistics import fmean
from zoneinfo import ZoneInfo

import numpy as np

from cbc_forecast.airport_weather.detail import BLOWING, COUNT_HOURS, MIN_COUNT_HOURS
from cbc_forecast.pooled.solve import Array
from cbc_forecast.pooled.table import CLOUD_LEVEL, FALL_LEVEL, wind_from

LIGHT = FALL_LEVEL["light"]
HEAVY = FALL_LEVEL["heavy"]
NONE = FALL_LEVEL["none"]
CLEAR_SKY = CLOUD_LEVEL["clear"]
PARTLY_CLOUDY = CLOUD_LEVEL["partly_cloudy"]
CLOUDY = CLOUD_LEVEL["cloudy"]
# METAR sky cover by layer: few (up to 2 eighths) reads as clear, scattered (3 or 4) as partly
# cloudy, broken, overcast, or a sky hidden by fog or snow (VV) as cloudy.
METAR_SKY = {
    "CLR": CLEAR_SKY,
    "SKC": CLEAR_SKY,
    "NSC": CLEAR_SKY,
    "NCD": CLEAR_SKY,
    "FEW": CLEAR_SKY,
    "SCT": PARTLY_CLOUDY,
    "BKN": CLOUDY,
    "OVC": CLOUDY,
    "VV": CLOUDY,
}
# The same eighths as `METAR_SKY`, as a forecast's percent of sky covered.
CLEAR_UP_TO_PERCENT = 25.0
PARTLY_CLOUDY_UP_TO_PERCENT = 50.0
COMPASS_POINT = 45.0
# The terms whose stand-in can sit off the counters' scale by a steady amount.
OFFSET_TERMS = ("low_f", "high_f", "max_wind_mph", "snow_depth_in", "min_wind_mph")
LEVEL_TERMS = ("snow_falling", "rain_falling", "fog", "cloud_cover")
DIRECTION_TERMS = ("wind_from_north", "wind_from_east")
ICE_TERMS = ("still_water_frozen", "moving_water_frozen")
RECENT_EFFORT_COUNTS = 5
# Counters record the morning and the afternoon.
NOON = time(12)
# Leaving one count out needs at least two.
MIN_CHECKED_COUNTS = 2


@dataclass(frozen=True)
class Conditions:
    """What was falling or hanging in one hour: snow and rain as `FALL_LEVEL` values."""

    snow: float
    rain: float
    is_foggy: bool


CLEAR = Conditions(NONE, NONE, is_foggy=False)


@dataclass(frozen=True)
class Hour:
    """One hour's readings, observed or forecast; None where unknown.

    @param sky: the sky cover as a `CLOUD_LEVEL` value.
    @param wind_direction_deg: where the wind blew from, in degrees clockwise from north.
    """

    start: datetime
    temperature_f: float | None
    wind_mph: float | None
    conditions: Conditions | None
    sky: float | None = None
    wind_direction_deg: float | None = None


def metar_conditions(codes: str | None) -> Conditions:
    """Conditions from METAR present-weather codes such as '-SN BR': light for '-', heavy for
    moderate or '+'. Weather only in the vicinity, blowing snow, and mist don't count."""
    snow = rain = NONE
    is_foggy = False
    for token in (codes or "").split():
        body = token.lstrip("+-")
        if body.startswith("VC"):
            continue
        level = LIGHT if token.startswith("-") else HEAVY
        phenomena = {body[i : i + 2] for i in range(0, len(body), 2)}
        is_foggy = is_foggy or "FG" in phenomena
        if phenomena & {"RA", "DZ"}:
            rain = max(rain, level)
        if phenomena & {"SN", "SG"} and body[:2] not in BLOWING:
            snow = max(snow, level)
    return Conditions(snow, rain, is_foggy)


def metar_sky(codes: str | None) -> float | None:
    """The sky cover of METAR layer codes such as 'FEW BKN', as `CLOUD_LEVEL` reads it: the
    most covered layer. None for no codes or a code `METAR_SKY` doesn't give."""
    levels = [METAR_SKY.get(code) for code in (codes or "").split()]
    known = [level for level in levels if level is not None]
    return max(known) if known and len(known) == len(levels) else None


def percent_sky(percent: float) -> float:
    """A forecast's percent of sky covered, as `CLOUD_LEVEL` reads it."""
    if percent <= CLEAR_UP_TO_PERCENT:
        return CLEAR_SKY
    return PARTLY_CLOUDY if percent <= PARTLY_CLOUDY_UP_TO_PERCENT else CLOUDY


def count_day_stand_ins(
    hours: Sequence[Hour], count_date: date, zone: ZoneInfo, snow_depth_in: float | None
) -> dict[str, float]:
    """Each weather term a forecast can stand in for, by name, from the count hours: the low,
    the high, the strongest and the weakest wind, the heaviest snow and rain, whether any hour
    was foggy, the cloud cover, and the wind direction; snow depth as given. A term with fewer
    than `MIN_COUNT_HOURS` hours to go on is absent."""
    start, end = (datetime.combine(count_date, t, tzinfo=zone) for t in COUNT_HOURS)
    counted = [h for h in hours if start <= h.start < end]
    temperatures = [h.temperature_f for h in counted if h.temperature_f is not None]
    winds = [h.wind_mph for h in counted if h.wind_mph is not None]
    conditions = [h.conditions for h in counted if h.conditions is not None]
    values: dict[str, float] = {}
    if len(temperatures) >= MIN_COUNT_HOURS:
        values |= {"low_f": min(temperatures), "high_f": max(temperatures)}
    if len(winds) >= MIN_COUNT_HOURS:
        values |= {"max_wind_mph": max(winds), "min_wind_mph": min(winds)}
    values |= _cloud_cover(counted, datetime.combine(count_date, NOON, tzinfo=zone))
    values |= _wind_direction(counted)
    if len(conditions) >= MIN_COUNT_HOURS:
        values |= {
            "snow_falling": max(c.snow for c in conditions),
            "rain_falling": max(c.rain for c in conditions),
            "fog": float(any(c.is_foggy for c in conditions)),
        }
    if snow_depth_in is not None:
        values["snow_depth_in"] = snow_depth_in
    return values


def _cloud_cover(hours: Sequence[Hour], noon: datetime) -> dict[str, float]:
    """The cloud cover as counters record it: each half day's level is its hours' mean level,
    rounded half up, and the term is the mean of the two. A foggy hour is cloudy."""
    each = [
        (h.start < noon, CLOUDY if h.conditions is not None and h.conditions.is_foggy else h.sky)
        for h in hours
    ]
    levels = [(is_morning, level) for is_morning, level in each if level is not None]
    morning = [level for is_morning, level in levels if is_morning]
    afternoon = [level for is_morning, level in levels if not is_morning]
    # With `MIN_COUNT_HOURS` of the count hours, each half day has some.
    if len(levels) < MIN_COUNT_HOURS:
        return {}
    return {"cloud_cover": fmean(math.floor(fmean(half) + 0.5) for half in (morning, afternoon))}


def _wind_direction(hours: Sequence[Hour]) -> dict[str, float]:
    """The wind direction as counters record it, one compass point for the day: the hours'
    winds added up, speed and direction, and snapped to the nearest of 8 points; calm when
    every hour was calm. An hour with wind but no direction doesn't count."""
    winds = [
        (h.wind_mph, h.wind_direction_deg or 0.0)
        for h in hours
        if h.wind_mph is not None and (h.wind_mph == 0 or h.wind_direction_deg is not None)
    ]
    if len(winds) < MIN_COUNT_HOURS:
        return {}
    parts = [(speed, wind_from(degrees)) for speed, degrees in winds]
    north = sum(speed * n for speed, (n, _) in parts)
    east = sum(speed * e for speed, (_, e) in parts)
    if north == east == 0:
        return dict.fromkeys(DIRECTION_TERMS, 0.0)
    point = round(math.degrees(math.atan2(east, north)) / COMPASS_POINT) * COMPASS_POINT
    return dict(zip(DIRECTION_TERMS, wind_from(point), strict=True))


def recent_effort(hours_by_year: Mapping[int, Mapping[str, float]], year: int) -> dict[str, float]:
    """Each effort term's log(1 + mean party hours) over the last `RECENT_EFFORT_COUNTS` counts
    before the year with a value; a term no such count has is absent.

    @param hours_by_year: each count's party hours by effort term.
    """
    earlier = sorted((y for y in hours_by_year if y < year), reverse=True)
    names = {name for y in earlier for name in hours_by_year[y]}
    effort = {}
    for name in names:
        values = [hours_by_year[y][name] for y in earlier if name in hours_by_year[y]]
        effort[name] = math.log1p(fmean(values[:RECENT_EFFORT_COUNTS]))
    return effort


@dataclass(frozen=True)
class TermCheck:
    """How a numeric stand-in compared with what the counters recorded on the circle's counts.

    @param mean_difference: recorded minus stand-in.
    @param offset_error: the mean absolute error with each count's offset taken from the
        other counts.
    @param is_offset: whether the offset is added, as it lowers the error.
    """

    counts: int
    mean_difference: float
    mean_absolute_error: float
    offset_error: float
    is_offset: bool


def check_term(recorded: Sequence[float], stand_in: Sequence[float]) -> TermCheck:
    """@param recorded: the counters' values; `stand_in` the stand-ins for the same counts."""
    differences = np.array(recorded) - np.array(stand_in)
    count = len(differences)
    if count < MIN_CHECKED_COUNTS:
        return TermCheck(count, math.nan, math.nan, math.nan, is_offset=False)
    others = (differences.sum() - differences) / (count - 1)
    error = float(np.abs(differences).mean())
    offset_error = float(np.abs(differences - others).mean())
    return TermCheck(
        count, float(differences.mean()), error, offset_error, is_offset=offset_error < error
    )


def offsets(
    recorded: Mapping[int, Mapping[str, float]],
    stand_ins: Mapping[int, Mapping[str, float]],
    left_out: int | None = None,
) -> dict[str, float]:
    """Each `OFFSET_TERMS` term's mean of recorded minus stand-in over the counts with both,
    leaving out `left_out`, when `check_term` says the offset lowers the error; else 0."""
    result = {}
    for term in OFFSET_TERMS:
        pairs = _pairs(recorded, stand_ins, term, left_out)
        is_offset = len(pairs) > 1 and check_term(*zip(*pairs, strict=True)).is_offset
        result[term] = fmean(r - s for r, s in pairs) if is_offset else 0.0
    return result


def stand_in_vector(
    weather: Mapping[str, float],
    offset: Mapping[str, float],
    effort: Mapping[str, float],
    terms: Sequence[str],
) -> Array:
    """The values of `terms` with the offsets added; NaN for a term not given."""
    values = {**weather, **effort}
    return np.array([values[t] + offset.get(t, 0.0) if t in values else math.nan for t in terms])


@dataclass(frozen=True)
class LevelCheck:
    """How often a level stand-in matched what the counters recorded."""

    counts: int
    matched: int
    recorded_some: int
    stand_in_some: int


def check_level(recorded: Sequence[float], stand_in: Sequence[float]) -> LevelCheck:
    pairs = list(zip(recorded, stand_in, strict=True))
    return LevelCheck(
        len(pairs),
        sum(r == s for r, s in pairs),
        sum(r > NONE for r, _ in pairs),
        sum(s > NONE for _, s in pairs),
    )


@dataclass(frozen=True)
class DirectionCheck:
    """How often the stand-in's compass point matched the counters' wind direction.

    @param within_one: matched, or one point (45 degrees) off.
    @param recorded_calm: calm or variable to the counters.
    @param stand_in_calm: every count hour calm.
    """

    counts: int
    matched: int
    within_one: int
    recorded_calm: int
    stand_in_calm: int


def check_direction(
    recorded: Sequence[tuple[float, float]], stand_in: Sequence[tuple[float, float]]
) -> DirectionCheck:
    """@param recorded: the counters' north and east parts; `stand_in` the stand-ins'."""
    gaps = [_points_apart(r, s) for r, s in zip(recorded, stand_in, strict=True)]
    return DirectionCheck(
        len(gaps),
        sum(gap == 0 for gap in gaps),
        sum(gap <= 1 for gap in gaps),
        sum(_is_calm(r) for r in recorded),
        sum(_is_calm(s) for s in stand_in),
    )


def _points_apart(first: tuple[float, float], second: tuple[float, float]) -> int:
    """Compass points between two directions; calm is 0 from calm and 2 from any wind."""
    if _is_calm(first) or _is_calm(second):
        return 0 if _is_calm(first) and _is_calm(second) else 2
    angle = math.degrees(abs(math.atan2(first[1], first[0]) - math.atan2(second[1], second[0])))
    return round(min(angle % 360, 360 - angle % 360) / COMPASS_POINT)


def _is_calm(parts: tuple[float, float]) -> bool:
    return parts == (0.0, 0.0)


def _pairs(
    recorded: Mapping[int, Mapping[str, float]],
    stand_ins: Mapping[int, Mapping[str, float]],
    term: str,
    left_out: int | None,
) -> list[tuple[float, float]]:
    return [
        (values[term], stand_ins[year][term])
        for year, values in sorted(recorded.items())
        if year != left_out and term in values and term in stand_ins.get(year, {})
    ]
