import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from cbc_forecast.cbc_results.download import RegionCircle
from cbc_forecast.pooled.ice import COUNT_DAY_TERMS, IceCheck
from cbc_forecast.pooled.iemre import BEFORE_TERMS
from cbc_forecast.pooled.solve import Array
from cbc_forecast.pooled.stand_ins import (
    LEVEL_TERMS,
    OFFSET_TERMS,
    LevelCheck,
    TermCheck,
    check_level,
    check_term,
    offsets,
    recent_effort,
    stand_in_vector,
)
from cbc_forecast.pooled.table import EFFORT_TERMS, SHARED_TERMS, WEATHER_TERMS, RegionTable

EFFORT_HOURS = dict(
    zip(EFFORT_TERMS, ("foot_hours", "car_hours", "feeder_hours", "owling_hours"), strict=True)
)


@dataclass(frozen=True)
class StandInChecks:
    """How far each forecast stand-in was from what the counters recorded on the circle's
    counts, and whether water ice can be estimated from the weather before and on count day."""

    terms: Mapping[str, TermCheck]
    levels: Mapping[str, LevelCheck]
    ice: Mapping[str, IceCheck]


def recorded_weather(table: RegionTable, code: str) -> dict[int, dict[str, float]]:
    """Each of the circle's fitted counts' recorded weather by count year, without unknowns."""
    own = table.circle == table.code_index(code)
    return {
        int(year): {
            term: float(value)
            for term, value in zip(WEATHER_TERMS, row, strict=False)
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
) -> dict[int, Array]:
    """Each year's stand-in `SHARED_TERMS` values as a forecast would have had them: the
    weather stand-ins with offsets from the other years, and effort from the counts before.

    @param recorded: the counters' weather by year; `past` the weather stand-ins by year.
    @param hours: party hours by effort term, by year.
    """
    return {
        year: stand_in_vector(
            past.get(year, {}), offsets(recorded, past, year), recent_effort(hours, year)
        )
        for year in years
    }


def own_ice_weather(
    stand_ins: Mapping[int, Array], before: Mapping[int, Mapping[str, float]]
) -> dict[int, Array]:
    """Each year's `WEATHER_INPUTS` for the circle as a forecast would have had them: the
    weather before the count, then the count-day stand-ins; a year without the weather before
    is absent.

    @param stand_ins: by year, `held_out_stand_ins` values.
    @param before: by year, `BEFORE_TERMS` values.
    """
    count_day = [SHARED_TERMS.index(t) for t in COUNT_DAY_TERMS]
    return {
        year: np.r_[[before[year][t] for t in BEFORE_TERMS], values[count_day]]
        for year, values in stand_ins.items()
        if year in before
    }


def with_ice(stand_ins: Mapping[int, Array], ice: Mapping[str, IceCheck]) -> dict[int, Array]:
    """The stand-ins with each estimable ice term's held-out estimate where it has one."""
    result = {year: values.copy() for year, values in stand_ins.items()}
    for term, check in ice.items():
        if not check.is_estimable:
            continue
        for year, level in check.held_out.items():
            result[year][SHARED_TERMS.index(term)] = level
    return result


def check_stand_ins(
    recorded: Mapping[int, Mapping[str, float]],
    past: Mapping[int, Mapping[str, float]],
    ice: Mapping[str, IceCheck],
) -> StandInChecks:
    """@param ice: by ice term, its `check_ice`."""
    both = [y for y in sorted(recorded) if y in past]

    def pairs(term: str, years: Sequence[int]) -> tuple[list[float], list[float]]:
        kept = [y for y in years if term in recorded[y] and term in past[y]]
        return [recorded[y][term] for y in kept], [past[y][term] for y in kept]

    return StandInChecks(
        terms={t: check_term(*pairs(t, both)) for t in OFFSET_TERMS},
        levels={t: check_level(*pairs(t, both)) for t in LEVEL_TERMS},
        ice=dict(ice),
    )
