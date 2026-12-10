import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from cbc_forecast.cbc_results.download import RegionCircle
from cbc_forecast.pooled.solve import Array
from cbc_forecast.pooled.stand_ins import (
    ICE_TERMS,
    LEVEL_TERMS,
    OFFSET_TERMS,
    IceCheck,
    LevelCheck,
    TermCheck,
    check_ice,
    check_level,
    check_term,
    offsets,
    recent_effort,
    stand_in_vector,
)
from cbc_forecast.pooled.table import EFFORT_TERMS, WEATHER_TERMS, RegionTable

EFFORT_HOURS = dict(
    zip(EFFORT_TERMS, ("foot_hours", "car_hours", "feeder_hours", "owling_hours"), strict=True)
)


@dataclass(frozen=True)
class StandInChecks:
    """How far each forecast stand-in was from what the counters recorded on the circle's
    counts, and whether water ice can be estimated from what is known before count day."""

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


def check_stand_ins(
    recorded: Mapping[int, Mapping[str, float]],
    past: Mapping[int, Mapping[str, float]],
    ice_predictors: Mapping[int, Mapping[str, float]],
) -> StandInChecks:
    """@param ice_predictors: by year, each measure known before count day that could
    estimate ice; only counts with every measure the circle has are checked."""
    both = [y for y in sorted(recorded) if y in past]
    names = sorted({name for values in ice_predictors.values() for name in values})
    with_predictors = [y for y in both if set(names) <= ice_predictors.get(y, {}).keys()]

    def pairs(term: str, years: Sequence[int]) -> tuple[list[float], list[float]]:
        kept = [y for y in years if term in recorded[y] and term in past[y]]
        return [recorded[y][term] for y in kept], [past[y][term] for y in kept]

    def ice(term: str) -> IceCheck:
        kept = [y for y in with_predictors if term in recorded[y]]
        return check_ice(
            [recorded[y][term] for y in kept],
            {name: [ice_predictors[y][name] for y in kept] for name in names},
        )

    return StandInChecks(
        terms={t: check_term(*pairs(t, both)) for t in OFFSET_TERMS},
        levels={t: check_level(*pairs(t, both)) for t in LEVEL_TERMS},
        ice={t: ice(t) for t in ICE_TERMS},
    )
