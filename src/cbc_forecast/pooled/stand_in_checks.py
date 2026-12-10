import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from cbc_forecast.cbc_results.download import RegionCircle
from cbc_forecast.pooled.ice import COUNT_DAY_TERMS, IceCheck
from cbc_forecast.pooled.iemre import BEFORE_TERMS
from cbc_forecast.pooled.solve import Array
from cbc_forecast.pooled.stand_ins import (
    DIRECTION_TERMS,
    LEVEL_TERMS,
    OFFSET_TERMS,
    DirectionCheck,
    LevelCheck,
    TermCheck,
    check_direction,
    check_level,
    check_term,
    offsets,
    recent_effort,
    stand_in_vector,
)
from cbc_forecast.pooled.table import EFFORT_TERMS, RegionTable

EFFORT_HOURS = dict(
    zip(EFFORT_TERMS, ("foot_hours", "car_hours", "feeder_hours", "owling_hours"), strict=True)
)


@dataclass(frozen=True)
class StandInChecks:
    """How far each forecast stand-in was from what the counters recorded on the circle's
    counts, and whether water ice can be estimated from the weather before and on count day.

    @param direction: None when the table has no wind direction terms.
    """

    terms: Mapping[str, TermCheck]
    levels: Mapping[str, LevelCheck]
    direction: DirectionCheck | None
    ice: Mapping[str, IceCheck]


def recorded_weather(table: RegionTable, code: str) -> dict[int, dict[str, float]]:
    """Each of the circle's fitted counts' recorded weather by count year, without unknowns."""
    own = table.circle == table.code_index(code)
    return {
        int(year): {
            term: float(value)
            for term, value in zip(table.terms, row, strict=True)
            if term not in EFFORT_TERMS
            if not math.isnan(value)
        }
        for year, row in zip(table.year[own], table.shared[own], strict=True)
    }


def effort_hours(circle: RegionCircle) -> dict[int, dict[str, float]]:
    """Each count's party hours by effort term, by count year; an unknown value is absent."""
    return {
        count.year: {
            term: float(hours)
            for term, field in EFFORT_HOURS.items()
            if (hours := getattr(count, field)) is not None
        }
        for count in circle.counts
    }


def held_out_stand_ins(
    recorded: Mapping[int, Mapping[str, float]],
    past: Mapping[int, Mapping[str, float]],
    hours: Mapping[int, Mapping[str, float]],
    years: Sequence[int],
    terms: Sequence[str],
) -> dict[int, Array]:
    """Each year's stand-in values of `terms` as a forecast would have had them: the
    weather stand-ins with offsets from the other years, and effort from the counts before.

    @param recorded: the counters' weather by year; `past` the weather stand-ins by year.
    @param hours: party hours by effort term, by year.
    """
    return {
        year: stand_in_vector(
            past.get(year, {}), offsets(recorded, past, year), recent_effort(hours, year), terms
        )
        for year in years
    }


def own_ice_weather(
    stand_ins: Mapping[int, Array],
    before: Mapping[int, Mapping[str, float]],
    terms: Sequence[str],
) -> dict[int, Array]:
    """Each year's `WEATHER_INPUTS` for the circle as a forecast would have had them: the
    weather before the count, then the count-day stand-ins; a year without the weather before
    is absent.

    @param stand_ins: by year, `held_out_stand_ins` values of `terms`.
    @param before: by year, `BEFORE_TERMS` values.
    """
    count_day = [terms.index(t) for t in COUNT_DAY_TERMS]
    return {
        year: np.r_[[before[year][t] for t in BEFORE_TERMS], values[count_day]]
        for year, values in stand_ins.items()
        if year in before
    }


def with_ice(
    stand_ins: Mapping[int, Array], ice: Mapping[str, IceCheck], terms: Sequence[str]
) -> dict[int, Array]:
    """The stand-ins with each estimable ice term's held-out estimate where it has one.

    @param stand_ins: by year, values of `terms`.
    """
    result = {year: values.copy() for year, values in stand_ins.items()}
    for term, check in ice.items():
        if not check.is_estimable:
            continue
        for year, level in check.held_out.items():
            result[year][terms.index(term)] = level
    return result


def check_stand_ins(
    recorded: Mapping[int, Mapping[str, float]],
    past: Mapping[int, Mapping[str, float]],
    ice: Mapping[str, IceCheck],
    terms: Collection[str],
) -> StandInChecks:
    """Checks each stand-in of `terms`, the table's shared terms.

    @param ice: by ice term, its `check_ice`.
    """
    both = [y for y in sorted(recorded) if y in past]

    def pairs(term: str, years: Sequence[int]) -> tuple[list[float], list[float]]:
        kept = [y for y in years if term in recorded[y] and term in past[y]]
        return [recorded[y][term] for y in kept], [past[y][term] for y in kept]

    directions = [
        y for y in both if all(t in recorded[y] and t in past[y] for t in DIRECTION_TERMS)
    ]
    return StandInChecks(
        terms={t: check_term(*pairs(t, both)) for t in OFFSET_TERMS if t in terms},
        levels={t: check_level(*pairs(t, both)) for t in LEVEL_TERMS if t in terms},
        direction=check_direction(
            [_parts(recorded[y]) for y in directions], [_parts(past[y]) for y in directions]
        )
        if DIRECTION_TERMS[0] in terms
        else None,
        ice=dict(ice),
    )


def _parts(values: Mapping[str, float]) -> tuple[float, float]:
    north, east = (values[t] for t in DIRECTION_TERMS)
    return north, east
