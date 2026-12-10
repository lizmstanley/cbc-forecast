from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta

import psycopg

from cbc_forecast.circle import AudubonResults, CircleSettings
from cbc_forecast.effort import (
    CAR_MILES,
    EFFORT_MEASURES,
    FEEDER_HOURS,
    FOOT_MILES,
    OWLING_HOURS,
    OWLING_MILES,
    PARTY_HOURS,
)

NORTH_SNOW = "north_snow_depth_in"
LAKES_FROZEN = "lakes_frozen_share"
DISCHARGE_PREFIX = "log10_discharge_cfs:"
RECENT_EFFORT_COUNTS = 5

# Each value is the day before the count, so it is known before count day. A tracked lake DNR
# has no ice-in for that winter is unknown and left out of the share. Discharge is on a log
# scale since it spans orders of magnitude.
PAST_VALUES = """
SELECT
    c.count_year,
    (
        SELECT avg(n.snow_depth_in)
        FROM public.north_snow_depth AS n
        WHERE n.station = ANY(%(north_stations)s::text[]) AND n.observed_on = c.count_date - 1
    ) AS north_snow,
    (
        SELECT avg(i.frozen::integer)
        FROM public.lake_ice_on(c.count_date - 1) AS i
        WHERE i.dnr_lake_id = ANY(%(lakes)s::text[])
    ) AS lakes_frozen,
    ARRAY(
        SELECT CASE WHEN d.value > 0 THEN log(d.value) END
        FROM unnest(%(sites)s::text[]) WITH ORDINALITY AS s (site_id, i)
        LEFT JOIN public.river_daily AS d
            ON d.site_id = s.site_id
            AND d.measure = 'discharge_cfs'
            AND d.observed_on = c.count_date - 1
        ORDER BY s.i
    ) AS discharge,
    c.party_hours,
    c.foot_miles,
    c.car_miles,
    c.feeder_hours,
    c.owling_hours,
    c.owling_miles
FROM public.cbc_count AS c
WHERE c.circle_id = %(circle_id)s AND c.count_date IS NOT NULL
"""

RECENT_EFFORT = """
SELECT e.name, avg(e.value)::float8
FROM (
    SELECT
        v.name,
        v.value,
        row_number() OVER (PARTITION BY v.name ORDER BY c.count_year DESC) AS recency
    FROM public.cbc_count AS c
    CROSS JOIN LATERAL (
        VALUES
            ('party_hours', c.party_hours),
            ('foot_miles', c.foot_miles),
            ('car_miles', c.car_miles),
            ('feeder_hours', c.feeder_hours),
            ('owling_hours', c.owling_hours),
            ('owling_miles', c.owling_miles)
    ) AS v (name, value)
    WHERE c.circle_id = %(circle_id)s AND c.count_year < %(count_year)s AND v.value IS NOT NULL
) AS e
WHERE e.recency <= %(counts)s
GROUP BY e.name
"""

# The latest reading on or before the day before the count, inside its 14-day window. Before
# the count, a tracked lake with no ice-in reported yet this winter is still open.
FORECAST_VALUES = """
SELECT
    (
        SELECT avg(latest.snow_depth_in)
        FROM (
            SELECT DISTINCT ON (n.station) n.snow_depth_in
            FROM public.north_snow_depth AS n
            WHERE n.station = ANY(%(north_stations)s::text[])
                AND n.snow_depth_in IS NOT NULL
                AND n.observed_on BETWEEN %(first_day)s AND %(day_before)s
            ORDER BY n.station, n.observed_on DESC
        ) AS latest
    ) AS north_snow,
    (
        SELECT avg(coalesce(i.frozen, false)::integer)
        FROM public.lake_ice_on(%(day_before)s) AS i
        WHERE i.dnr_lake_id = ANY(%(lakes)s::text[])
    ) AS lakes_frozen,
    ARRAY(
        SELECT (
            SELECT CASE WHEN d.value > 0 THEN log(d.value) END
            FROM public.river_daily AS d
            WHERE d.site_id = s.site_id
                AND d.measure = 'discharge_cfs'
                AND d.observed_on BETWEEN %(first_day)s AND %(day_before)s
            ORDER BY d.observed_on DESC
            LIMIT 1
        )
        FROM unnest(%(sites)s::text[]) WITH ORDINALITY AS s (site_id, i)
        ORDER BY s.i
    ) AS discharge
"""


@dataclass(frozen=True)
class Candidate:
    """A measure tested as an extra model input.

    @param name: the input's name in results and forecasts.
    @param label: the measure in words.
    @param groups: the species groups it is tested for; None for every group.
    """

    name: str
    label: str
    groups: frozenset[str] | None = None


FEEDER_GROUPS = frozenset({"ground feeders", "finches and irruptives", "woodpeckers"})
OWLS = frozenset({"owls"})
EFFORT = (
    Candidate(PARTY_HOURS, "party hours"),
    Candidate(FOOT_MILES, "miles on foot"),
    Candidate(CAR_MILES, "miles by car"),
    Candidate(FEEDER_HOURS, "feeder hours", FEEDER_GROUPS),
    Candidate(OWLING_HOURS, "owling hours", OWLS),
    Candidate(OWLING_MILES, "owling miles", OWLS),
)


def circle_candidates(circle: CircleSettings) -> tuple[Candidate, ...]:
    """The measures the circle's settings give it: snow up north, lake ice, each gauge's
    discharge, and, for a circle loaded from Audubon data, count-day effort."""
    north = (Candidate(NORTH_SNOW, "snow depth up north"),) if circle.north_snow is not None else ()
    lakes = (Candidate(LAKES_FROZEN, "share of lakes frozen"),) if circle.lake_ice else ()
    rivers = tuple(
        Candidate(f"{DISCHARGE_PREFIX}{gauge.site_id}", f"discharge, {gauge.name}")
        for gauge in circle.rivers or ()
    )
    effort = EFFORT if isinstance(circle.results, AudubonResults) else ()
    return (*north, *lakes, *rivers, *effort)


def display(name: str, value: float) -> str:
    """The value in its own units, as a forecast shows it."""
    if name == NORTH_SNOW:
        return f"{value:.1f} in"
    if name == LAKES_FROZEN:
        return f"{value:.0%}"
    if name in (PARTY_HOURS, FEEDER_HOURS, OWLING_HOURS):
        return f"{value:,.1f} hours"
    if name in (FOOT_MILES, CAR_MILES, OWLING_MILES):
        return f"{value:,.1f} miles"
    return f"{10**value:,.0f} ft³/s"


def load_past_values(
    conn: psycopg.Connection, circle_id: int, circle: CircleSettings
) -> dict[int, dict[str, float]]:
    """Each dated count's candidate values by count year; a value with no reading is absent."""
    rows = conn.execute(PAST_VALUES, _params(circle) | {"circle_id": circle_id})
    names = {c.name for c in circle_candidates(circle)}
    return {
        year: _values(circle, north, lakes, discharge)
        | {
            name: float(value)
            for name, value in zip(EFFORT_MEASURES, effort, strict=True)
            if name in names and value is not None
        }
        for year, north, lakes, discharge, *effort in rows
    }


def load_recent_effort(
    conn: psycopg.Connection, circle_id: int, count_year: int
) -> dict[str, float]:
    """Each effort measure's mean over the last `RECENT_EFFORT_COUNTS` counts before the year
    with a value; a measure no such count has is absent."""
    rows = conn.execute(
        RECENT_EFFORT,
        {"circle_id": circle_id, "count_year": count_year, "counts": RECENT_EFFORT_COUNTS},
    )
    return {name: value for name, value in rows}


def load_forecast_values(
    conn: psycopg.Connection, circle: CircleSettings, first_day: date, count_date: date
) -> dict[str, float]:
    """The latest value of each candidate before the count, from `first_day` on; a candidate
    with no reading in that time is absent."""
    row = conn.execute(
        FORECAST_VALUES,
        _params(circle) | {"first_day": first_day, "day_before": count_date - timedelta(days=1)},
    ).fetchone()
    if row is None:
        return {}
    return _values(circle, *row)


def _params(circle: CircleSettings) -> dict[str, object]:
    return {
        "north_stations": list(circle.north_snow.daily) if circle.north_snow else [],
        "lakes": [lake.dnr_lake_id for lake in circle.lake_ice.lakes] if circle.lake_ice else [],
        "sites": [gauge.site_id for gauge in circle.rivers or ()],
    }


def _values(
    circle: CircleSettings,
    north: float | None,
    lakes: float | None,
    discharge: list[float | None],
) -> dict[str, float]:
    by_name: Mapping[str, float | None] = {
        NORTH_SNOW: north,
        LAKES_FROZEN: None if lakes is None else float(lakes),
        **{
            f"{DISCHARGE_PREFIX}{gauge.site_id}": value
            for gauge, value in zip(circle.rivers or (), discharge, strict=True)
        },
    }
    names = {c.name for c in circle_candidates(circle)}
    return {
        name: float(value) for name, value in by_name.items() if name in names and value is not None
    }
