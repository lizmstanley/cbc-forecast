from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date

import psycopg

from cbc_forecast.airport_weather.iem import Window
from cbc_forecast.rivers.usgs import Gauge, Reading, daily_url, parse_daily


@dataclass(frozen=True)
class WindowReadings:
    window: Window
    readings: tuple[Reading, ...]


@dataclass(frozen=True)
class LatestDischarge:
    """A gauge's latest discharge in a count's window, and its discharge on each earlier count
    day of the circle that has one."""

    gauge: str
    observed_on: date
    discharge_cfs: float
    past_discharges: tuple[float, ...]


def latest_discharge(
    conn: psycopg.Connection,
    gauges: Sequence[Gauge],
    window: Window,
    past: Mapping[str, tuple[float, ...]],
) -> tuple[LatestDischarge, ...]:
    """One entry per gauge with a discharge in the count's window, in site order.

    @param past: each gauge's discharges on earlier count days, by site.
    """
    rows = conn.execute(
        "SELECT DISTINCT ON (d.site_id) d.site_id, g.name, d.observed_on, d.value"
        " FROM public.river_daily AS d JOIN public.river_gauge AS g ON g.site_id = d.site_id"
        " WHERE d.site_id = ANY(%(sites)s) AND d.measure = 'discharge_cfs'"
        " AND d.observed_on BETWEEN %(first)s AND %(target)s"
        " ORDER BY d.site_id, d.observed_on DESC",
        {
            "sites": [gauge.site_id for gauge in gauges],
            "first": window.first_day,
            "target": window.target,
        },
    ).fetchall()
    return tuple(
        LatestDischarge(name, observed_on, value, past.get(site_id, ()))
        for site_id, name, observed_on, value in rows
    )


def past_discharges(
    conn: psycopg.Connection, circle_id: int, gauges: Sequence[Gauge], count_year: int
) -> dict[str, tuple[float, ...]]:
    """Each gauge's discharge on the circle's count days before the year, in date order, by
    site."""
    rows = conn.execute(
        "SELECT s.site_id, ARRAY("
        "  SELECT p.value FROM public.cbc_count AS c"
        "  JOIN public.river_daily AS p ON p.site_id = s.site_id"
        "   AND p.observed_on = c.count_date AND p.measure = 'discharge_cfs'"
        "  WHERE c.circle_id = %(circle)s AND c.count_year < %(year)s"
        "  ORDER BY c.count_date)"
        " FROM unnest(%(sites)s::text[]) AS s (site_id)",
        {"sites": [gauge.site_id for gauge in gauges], "circle": circle_id, "year": count_year},
    ).fetchall()
    return {site_id: tuple(values) for site_id, values in rows}


def fetch_window(
    get_bytes: Callable[[str], bytes], gauges: Sequence[Gauge], window: Window
) -> WindowReadings:
    """Every gauge's daily means for the window, one request per gauge.

    @raises UsgsFormatError: a download does not parse.
    """
    readings = tuple(
        reading for gauge in gauges for reading in _gauge_readings(get_bytes, gauge.site_id, window)
    )
    return WindowReadings(window, readings)


def store_windows(
    conn: psycopg.Connection, gauges: Sequence[Gauge], windows: Sequence[WindowReadings]
) -> None:
    """Records the gauges, then replaces everything stored inside each window with these
    readings, in one transaction."""
    site_ids = [gauge.site_id for gauge in gauges]
    with conn.transaction(), conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO public.river_gauge (site_id, river, name) VALUES (%s, %s, %s)"
            " ON CONFLICT (site_id) DO UPDATE SET river = EXCLUDED.river, name = EXCLUDED.name",
            [(gauge.site_id, gauge.river, gauge.name) for gauge in gauges],
        )
        for loaded in windows:
            cur.execute(
                "DELETE FROM public.river_daily WHERE site_id = ANY(%s)"
                " AND observed_on BETWEEN %s AND %s",
                (site_ids, loaded.window.first_day, loaded.window.target),
            )
            cur.executemany(
                "INSERT INTO public.river_daily"
                " (site_id, observed_on, measure, value, is_approved, qualifiers)"
                " VALUES (%s, %s, %s, %s, %s, %s)",
                [
                    (
                        r.site_id,
                        r.observed_on,
                        r.measure,
                        r.value,
                        r.is_approved,
                        list(r.qualifiers),
                    )
                    for r in loaded.readings
                ],
            )


def _gauge_readings(
    get_bytes: Callable[[str], bytes], site_id: str, window: Window
) -> tuple[Reading, ...]:
    url = daily_url(site_id, window)
    return parse_daily(get_bytes(url), url, site_id, window)
