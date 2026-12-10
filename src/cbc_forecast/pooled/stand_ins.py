import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from statistics import fmean
from zoneinfo import ZoneInfo

import numpy as np

from cbc_forecast.airport_weather.detail import BLOWING, COUNT_HOURS, MIN_COUNT_HOURS
from cbc_forecast.pooled.solve import Array
from cbc_forecast.pooled.table import FALL_LEVEL, SHARED_TERMS

LIGHT = FALL_LEVEL["light"]
HEAVY = FALL_LEVEL["heavy"]
NONE = FALL_LEVEL["none"]
# The terms whose stand-in can sit off the counters' scale by a steady amount.
OFFSET_TERMS = ("low_f", "high_f", "max_wind_mph", "snow_depth_in")
LEVEL_TERMS = ("snow_falling", "rain_falling", "fog")
ICE_TERMS = ("still_water_frozen", "moving_water_frozen")
RECENT_EFFORT_COUNTS = 5
MIN_ICE_GAIN = 0.1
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
    """One hour's readings, observed or forecast; None where unknown."""

    start: datetime
    temperature_f: float | None
    wind_mph: float | None
    conditions: Conditions | None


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


def count_day_stand_ins(
    hours: Sequence[Hour], count_date: date, zone: ZoneInfo, snow_depth_in: float | None
) -> dict[str, float]:
    """Each weather term a forecast can stand in for, by name, from the count hours: the low,
    the high, the strongest wind, the heaviest snow and rain, and whether any hour was foggy;
    snow depth as given. A term with fewer than `MIN_COUNT_HOURS` hours to go on is absent."""
    start, end = (datetime.combine(count_date, t, tzinfo=zone) for t in COUNT_HOURS)
    counted = [h for h in hours if start <= h.start < end]
    temperatures = [h.temperature_f for h in counted if h.temperature_f is not None]
    winds = [h.wind_mph for h in counted if h.wind_mph is not None]
    conditions = [h.conditions for h in counted if h.conditions is not None]
    values: dict[str, float] = {}
    if len(temperatures) >= MIN_COUNT_HOURS:
        values |= {"low_f": min(temperatures), "high_f": max(temperatures)}
    if len(winds) >= MIN_COUNT_HOURS:
        values["max_wind_mph"] = max(winds)
    if len(conditions) >= MIN_COUNT_HOURS:
        values |= {
            "snow_falling": max(c.snow for c in conditions),
            "rain_falling": max(c.rain for c in conditions),
            "fog": float(any(c.is_foggy for c in conditions)),
        }
    if snow_depth_in is not None:
        values["snow_depth_in"] = snow_depth_in
    return values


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
    weather: Mapping[str, float], offset: Mapping[str, float], effort: Mapping[str, float]
) -> Array:
    """`SHARED_TERMS` values with the offsets added; NaN for a term not given, ice included."""
    values = {**weather, **effort}
    return np.array(
        [values[t] + offset.get(t, 0.0) if t in values else math.nan for t in SHARED_TERMS]
    )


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
class IceCheck:
    """Leave-one-year-out mean absolute error of estimates of a water ice level (0 open to 3
    frozen): the other counts' mean level, and a straight-line fit on each predictor set.

    @param estimates: by predictor names joined with '+', the error.
    """

    counts: int
    mean_only: float
    estimates: Mapping[str, float]

    @property
    def is_estimable(self) -> bool:
        """Whether the best estimate cuts the mean's error by `MIN_ICE_GAIN`. The best of
        several, picked after scoring them, runs optimistic, so a small gain doesn't count."""
        return min(self.estimates.values(), default=math.inf) <= self.mean_only * (1 - MIN_ICE_GAIN)


def check_ice(levels: Sequence[float], predictors: Mapping[str, Sequence[float]]) -> IceCheck:
    """@param predictors: by name, each count's value, in the order of `levels`."""
    y = np.array(levels)
    if len(y) < MIN_CHECKED_COUNTS:
        return IceCheck(len(y), math.nan, {})
    names = list(predictors)
    sets = [[n] for n in names] + ([names] if len(names) > 1 else [])
    estimates = {
        "+".join(chosen): _loyo_error(np.column_stack([predictors[n] for n in chosen]), y)
        for chosen in sets
    }
    return IceCheck(len(y), _loyo_error(np.empty((len(y), 0)), y), estimates)


def _loyo_error(x: Array, y: Array) -> float:
    design = np.column_stack([np.ones(len(y)), x])
    errors = []
    for i in range(len(y)):
        kept = np.arange(len(y)) != i
        beta = np.linalg.lstsq(design[kept], y[kept], rcond=None)[0]
        estimate = float(np.clip(design[i] @ beta, 0.0, 3.0))
        errors.append(abs(estimate - y[i]))
    return fmean(errors)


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
