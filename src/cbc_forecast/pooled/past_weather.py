from collections import defaultdict
from dataclasses import replace
from datetime import date

import psycopg

from cbc_forecast.airport_weather.detail import KNOTS_TO_MPH
from cbc_forecast.circle import CircleSettings
from cbc_forecast.model.candidates import LAKES_FROZEN
from cbc_forecast.model.data import load_counts
from cbc_forecast.model.weather_detail import HOURLY_REPORTS
from cbc_forecast.pooled.stand_ins import (
    Hour,
    count_day_stand_ins,
    metar_conditions,
    metar_sky,
)

SNOW_DEPTHS = """
SELECT c.count_year, w.snow_depth_in
FROM public.cbc_count AS c
JOIN public.weather_daily AS w ON w.station = %(station)s AND w.observed_on = c.count_date
WHERE c.circle_id = %(circle_id)s AND w.snow_depth_in IS NOT NULL
"""


def load_past_stand_ins(
    conn: psycopg.Connection, circle_id: int, circle: CircleSettings
) -> dict[int, dict[str, float]]:
    """Each dated count's airport weather as `count_day_stand_ins` reads it, by count year: what
    a perfect forecast would have given. Each term comes from the first hourly station, in
    preference order, that has it; snow depth is the daily record's on count day.

    Hours stored before present weather was loaded carry no wind direction, so a count whose
    count hours have none gets no conditions rather than reading as clear.
    """
    stations = circle.airport.hourly
    rows = conn.execute(
        HOURLY_REPORTS,
        {
            "circle_id": circle_id,
            "stations": list(stations),
            "days_before": 0,
            "time_zone": circle.time_zone.key,
        },
    )
    reports: defaultdict[tuple[int, date], dict[str, list[tuple[Hour, bool]]]] = defaultdict(
        lambda: {station: [] for station in stations}
    )
    for year, count_date, station, at, temperature, wind, direction, _, codes, sky in rows:
        hour = Hour(
            at,
            temperature,
            None if wind is None else wind * KNOTS_TO_MPH,
            metar_conditions(codes),
            metar_sky(sky),
            direction,
        )
        reports[year, count_date][station].append((hour, direction is not None))
    depths: dict[int, float] = dict(
        conn.execute(SNOW_DEPTHS, {"circle_id": circle_id, "station": circle.airport.daily})
    )
    past: dict[int, dict[str, float]] = {}
    for (year, count_date), by_station in reports.items():
        values: dict[str, float] = {}
        for station in reversed(stations):
            hours = _with_known_conditions(by_station[station])
            values |= count_day_stand_ins(hours, count_date, circle.time_zone, None)
        depth = depths.get(year)
        past[year] = values | ({} if depth is None else {"snow_depth_in": float(depth)})
    return past


def load_lakes_frozen(
    conn: psycopg.Connection, circle_id: int, circle: CircleSettings
) -> dict[int, float]:
    """The share of the circle's tracked lakes DNR reports frozen the day before each count,
    by count year; empty when the circle tracks no lakes."""
    return {
        count.year: count.candidates[LAKES_FROZEN]
        for count in load_counts(conn, circle_id, circle)
        if LAKES_FROZEN in count.candidates
    }


def _with_known_conditions(reports: list[tuple[Hour, bool]]) -> list[Hour]:
    if any(has_direction for _, has_direction in reports):
        return [hour for hour, _ in reports]
    return [replace(hour, conditions=None) for hour, _ in reports]
