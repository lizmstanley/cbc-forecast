import json
from collections.abc import Iterator, Mapping
from datetime import date, timedelta

import psycopg
import pytest
from conftest import CENTRAL

from cbc_forecast.airport_weather.iem import Window
from cbc_forecast.db import database_url, migrate
from cbc_forecast.rivers.load import (
    LatestDischarge,
    fetch_window,
    latest_discharge,
    past_discharges,
    store_windows,
)
from cbc_forecast.rivers.usgs import Gauge, daily_url

CIRCLE_ID = 900
JORDAN = "USGS-05330000"
ST_PAUL = "USGS-05331000"
GAUGES = (
    Gauge(JORDAN, "Minnesota River", "Minnesota River near Jordan, MN"),
    Gauge(ST_PAUL, "Mississippi River", "Mississippi River at St. Paul, MN"),
)
COUNT_DATES = (date(2022, 12, 17), date(2023, 12, 16), date(2024, 12, 14))
VIEW_ROWS = (
    "SELECT count_year, site_id, river, discharge_cfs, discharge_rank, counts_with_discharge,"
    " water_temp_c, water_temp_rank, counts_with_water_temp"
    " FROM public.cbc_count_river WHERE circle_id = %s ORDER BY site_id, count_year"
)
STORED_ROWS = (
    "SELECT site_id, observed_on, measure, value, is_approved, qualifiers"
    " FROM public.river_daily ORDER BY site_id, observed_on, measure"
)


@pytest.fixture
def conn() -> Iterator[psycopg.Connection]:
    """A connection whose work is rolled back, so tests leave the database as they found it."""
    with psycopg.connect(database_url()) as connection, connection.transaction(force_rollback=True):
        migrate(connection)
        connection.execute("DELETE FROM public.river_daily")
        connection.execute("DELETE FROM public.cbc_count WHERE circle_id = %s", (CIRCLE_ID,))
        connection.execute(
            "INSERT INTO public.cbc_circle (circle_id, name) VALUES (%s, 'Example Lake')"
            " ON CONFLICT (circle_id) DO NOTHING",
            (CIRCLE_ID,),
        )
        with connection.cursor() as cur:
            cur.executemany(
                "INSERT INTO public.cbc_count (circle_id, count_number, count_year, count_date)"
                " VALUES (%s, %s, %s, %s)",
                [(CIRCLE_ID, 123 + i, day.year, day) for i, day in enumerate(COUNT_DATES)],
            )
        connection.execute(
            "INSERT INTO public.cbc_count (circle_id, count_number, count_year, count_date)"
            " VALUES (%s, 126, 2025, NULL)",
            (CIRCLE_ID,),
        )
        yield connection


def _feature(site_id: str, day: date, code: str, value: float) -> dict[str, object]:
    unit = "ft^3/s" if code == "00060" else "degC"
    properties = {
        "monitoring_location_id": site_id,
        "time": day.isoformat(),
        "parameter_code": code,
        "statistic_id": "00003",
        "value": str(value),
        "unit_of_measure": unit,
        "approval_status": "Approved",
        "qualifier": None,
    }
    return {"type": "Feature", "properties": properties, "geometry": None}


def _page(
    site_id: str, window: Window, count_day_discharge: float | None, count_day_temp: float | None
) -> bytes:
    """Made-up discharge of 5000 on each day before the count, plus the count day's readings."""
    features = [
        _feature(site_id, window.target - timedelta(days=offset), "00060", 5000.0)
        for offset in range(14, 0, -1)
    ]
    if count_day_discharge is not None:
        features.append(_feature(site_id, window.target, "00060", count_day_discharge))
    if count_day_temp is not None:
        features.append(_feature(site_id, window.target, "00010", count_day_temp))
    return json.dumps({"type": "FeatureCollection", "features": features}).encode()


COUNT_DAY = {
    # (Jordan discharge, Jordan temperature, St. Paul discharge, St. Paul temperature)
    COUNT_DATES[0]: (3000.0, None, 9000.0, 0.4),
    COUNT_DATES[1]: (1500.0, None, None, 0.0),
    COUNT_DATES[2]: (3000.0, None, 8000.0, None),
}


def _pages(target: date, readings: tuple[float | None, ...]) -> Mapping[str, bytes]:
    window = Window(target, CENTRAL)
    return {
        daily_url(JORDAN, window): _page(JORDAN, window, readings[0], readings[1]),
        daily_url(ST_PAUL, window): _page(ST_PAUL, window, readings[2], readings[3]),
    }


def _load(conn: psycopg.Connection, count_day: Mapping[date, tuple[float | None, ...]]) -> None:
    pages = {url: body for t, r in count_day.items() for url, body in _pages(t, r).items()}
    windows = [fetch_window(pages.__getitem__, GAUGES, Window(t, CENTRAL)) for t in count_day]
    store_windows(conn, GAUGES, windows)


def test_view_ranks_each_count_day_reading_against_the_counts_before_it(
    conn: psycopg.Connection,
) -> None:
    _load(conn, COUNT_DAY)

    rows = conn.execute(VIEW_ROWS, (CIRCLE_ID,)).fetchall()

    assert rows == [
        (2022, JORDAN, "Minnesota River", 3000.0, 1, 1, None, None, None),
        (2023, JORDAN, "Minnesota River", 1500.0, 1, 2, None, None, None),
        (2024, JORDAN, "Minnesota River", 3000.0, 2, 3, None, None, None),
        (2022, ST_PAUL, "Mississippi River", 9000.0, 1, 1, 0.4, 1, 1),
        (2023, ST_PAUL, "Mississippi River", None, None, None, 0.0, 1, 2),
        (2024, ST_PAUL, "Mississippi River", 8000.0, 1, 2, None, None, None),
    ]


def test_upcoming_date_ranks_against_every_earlier_count(conn: psycopg.Connection) -> None:
    _load(conn, {**COUNT_DAY, date(2026, 12, 19): (None, None, None, None)})

    rows = conn.execute(
        "SELECT site_id, discharge_cfs, discharge_rank, counts_with_discharge, water_temp_c"
        " FROM public.river_on(%s, %s) ORDER BY site_id",
        (CIRCLE_ID, date(2026, 12, 18)),
    ).fetchall()

    assert rows == [(JORDAN, 5000.0, 4, 4, None), (ST_PAUL, 5000.0, 1, 3, None)]


def test_count_with_no_count_day_reading_has_no_row(conn: psycopg.Connection) -> None:
    _load(conn, {COUNT_DATES[0]: (None, None, 9000.0, None)})

    rows = conn.execute(
        "SELECT site_id FROM public.cbc_count_river WHERE circle_id = %s", (CIRCLE_ID,)
    ).fetchall()

    assert rows == [(ST_PAUL,)]


def test_window_stores_the_14_days_before_the_target(conn: psycopg.Connection) -> None:
    upcoming = date(2026, 12, 19)
    _load(conn, {upcoming: (None, None, None, None)})

    days = conn.execute(
        "SELECT min(observed_on), max(observed_on), count(*) FROM public.river_daily"
    ).fetchone()

    assert days == (date(2026, 12, 5), date(2026, 12, 18), 2 * 14)


def test_reload_produces_identical_rows(conn: psycopg.Connection) -> None:
    _load(conn, COUNT_DAY)
    first = conn.execute(STORED_ROWS).fetchall()
    _load(conn, COUNT_DAY)
    second = conn.execute(STORED_ROWS).fetchall()

    assert second == first
    assert len(first) == 3 * 2 * 14 + 7


def test_reload_drops_readings_no_longer_reported(conn: psycopg.Connection) -> None:
    _load(conn, COUNT_DAY)
    _load(conn, {COUNT_DATES[0]: (None, None, None, None)})

    rows = conn.execute(
        "SELECT site_id, count_year FROM public.cbc_count_river WHERE circle_id = %s"
        " ORDER BY site_id, count_year",
        (CIRCLE_ID,),
    ).fetchall()

    assert rows == [(JORDAN, 2023), (JORDAN, 2024), (ST_PAUL, 2023), (ST_PAUL, 2024)]


def test_latest_discharge_is_the_last_day_loaded_with_each_earlier_count_day_before_it(
    conn: psycopg.Connection,
) -> None:
    upcoming = date(2026, 12, 19)
    _load(conn, {**COUNT_DAY, upcoming: (None, None, None, None)})
    # Decoys: water temperatures on the target day and a past count day, another circle's
    # count on a loaded day, and St. Paul with nothing in the window but a reading before it.
    conn.execute(
        "INSERT INTO public.river_daily"
        " (site_id, observed_on, measure, value, is_approved, qualifiers)"
        " VALUES (%s, '2026-12-19', 'water_temp_c', 0.5, false, '{}'),"
        " (%s, '2023-12-16', 'water_temp_c', 0.0, true, '{}')",
        (JORDAN, JORDAN),
    )
    conn.execute(
        "INSERT INTO public.cbc_circle (circle_id, name) VALUES (%s, 'Elsewhere')"
        " ON CONFLICT (circle_id) DO NOTHING",
        (CIRCLE_ID + 1,),
    )
    conn.execute(
        "INSERT INTO public.cbc_count (circle_id, count_number, count_year, count_date)"
        " VALUES (%s, 1, 2022, '2022-12-10')",
        (CIRCLE_ID + 1,),
    )
    conn.execute(
        "DELETE FROM public.river_daily WHERE site_id = %s AND observed_on >= '2026-12-05'",
        (ST_PAUL,),
    )
    conn.execute(
        "INSERT INTO public.river_daily"
        " (site_id, observed_on, measure, value, is_approved, qualifiers)"
        " VALUES (%s, '2026-12-04', 'discharge_cfs', 7000, false, '{}')",
        (ST_PAUL,),
    )

    past = past_discharges(conn, CIRCLE_ID, GAUGES, 2026)
    latest = latest_discharge(conn, GAUGES, Window(upcoming, CENTRAL), past)

    assert latest == (
        LatestDischarge(
            "Minnesota River near Jordan, MN", date(2026, 12, 18), 5000.0, (3000.0, 1500.0, 3000.0)
        ),
    )
    assert past_discharges(conn, CIRCLE_ID, GAUGES, 2024)[JORDAN] == (3000.0, 1500.0)
    assert latest_discharge(conn, GAUGES[1:], Window(upcoming, CENTRAL), past) == ()
    assert latest_discharge(conn, (), Window(upcoming, CENTRAL), past) == ()
