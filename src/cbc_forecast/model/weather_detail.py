from collections import defaultdict
from datetime import date

import psycopg

from cbc_forecast.airport_weather.detail import (
    DAYS_BEFORE,
    FOG_HOURS,
    FREEZING_RAIN_HOURS,
    KNOTS_TO_MPH,
    LOWEST_WIND_CHILL,
    NORTH_WIND_BEFORE,
    RAIN_HOURS,
    SNOW_HOURS,
    STRONGEST_WIND,
    Report,
    detail_values,
)
from cbc_forecast.circle import CircleSettings
from cbc_forecast.model.candidates import Candidate

WIND_ALONE = "wind_alone_mph"
WEATHER_DETAILS = (
    Candidate(WIND_ALONE, "mean wind, tested alone"),
    Candidate(SNOW_HOURS, "count hours with snow"),
    Candidate(RAIN_HOURS, "count hours with rain"),
    Candidate(FREEZING_RAIN_HOURS, "count hours with freezing rain"),
    Candidate(FOG_HOURS, "count hours with fog"),
    Candidate(STRONGEST_WIND, "strongest wind or gust"),
    Candidate(LOWEST_WIND_CHILL, "lowest wind chill"),
    Candidate(NORTH_WIND_BEFORE, f"wind from the north, {DAYS_BEFORE} days before"),
)

HOURLY_REPORTS = """
SELECT
    c.count_year,
    c.count_date,
    h.station,
    h.observed_at,
    h.temperature_f,
    h.wind_speed_kt,
    h.wind_direction_deg,
    h.gust_kt,
    h.present_weather,
    h.sky_cover
FROM public.cbc_count AS c
JOIN public.weather_hourly AS h
    ON h.station = ANY(%(stations)s::text[])
    AND h.observed_at >= (c.count_date - %(days_before)s)::timestamp AT TIME ZONE %(time_zone)s
    AND h.observed_at < (c.count_date + 1)::timestamp AT TIME ZONE %(time_zone)s
WHERE c.circle_id = %(circle_id)s AND c.count_date IS NOT NULL
ORDER BY c.count_year, h.observed_at
"""


def load_detail_values(
    conn: psycopg.Connection, circle_id: int, circle: CircleSettings
) -> dict[int, dict[str, float]]:
    """Each dated count's hourly weather details by count year, from the circle's hourly
    stations; a detail with too few reports is absent."""
    stations = circle.airport.hourly
    reports: defaultdict[tuple[int, date], dict[str, list[Report]]] = defaultdict(
        lambda: {station: [] for station in stations}
    )
    rows = conn.execute(
        HOURLY_REPORTS,
        {
            "circle_id": circle_id,
            "stations": list(stations),
            "days_before": DAYS_BEFORE,
            "time_zone": circle.time_zone.key,
        },
    )
    for year, count_date, station, at, temperature, wind, direction, gust, codes, _ in rows:
        reports[year, count_date][station].append(
            Report(at, temperature, _mph(wind), direction, _mph(gust), codes)
        )
    return {
        year: detail_values(list(by_station.values()), count_date, circle.time_zone)
        for (year, count_date), by_station in reports.items()
    }


def _mph(knots: float | None) -> float | None:
    return None if knots is None else knots * KNOTS_TO_MPH
