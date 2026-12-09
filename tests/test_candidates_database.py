from collections.abc import Iterator
from dataclasses import replace
from datetime import date

import psycopg
import pytest
from conftest import EXAMPLE_CIRCLE

from cbc_forecast.circle import LakeIceSettings, NorthSnowStations
from cbc_forecast.db import database_url, migrate
from cbc_forecast.lake_ice.load import TrackedLake
from cbc_forecast.model.candidates import (
    LAKES_FROZEN,
    NORTH_SNOW,
    circle_candidates,
    load_forecast_values,
    load_past_values,
)
from cbc_forecast.rivers.usgs import Gauge

CIRCLE_ID = 904
JORDAN = "log10_discharge_cfs:USGS-05330000"
ST_PAUL = "log10_discharge_cfs:USGS-05331000"
CIRCLE = replace(
    EXAMPLE_CIRCLE,
    north_snow=NorthSnowStations(daily=("MNTDLH", "MNTINL"), daily_network="MNCLIMATE"),
    lake_ice=LakeIceSettings(
        "mn_dnr", (TrackedLake("11111111", "North"), TrackedLake("22222222", "South"))
    ),
    rivers=(
        Gauge("USGS-05330000", "Minnesota River", "Minnesota River near Jordan, MN"),
        Gauge("USGS-05331000", "Mississippi River", "Mississippi River at St. Paul, MN"),
    ),
)


@pytest.fixture
def conn() -> Iterator[psycopg.Connection]:
    """Made-up readings for counts on Dec 17 2022, Dec 16 2023, and Dec 14 2024, rolled back
    after each test."""
    with psycopg.connect(database_url()) as connection, connection.transaction(force_rollback=True):
        migrate(connection)
        for table in ("north_snow_depth", "lake", "river_daily"):
            connection.execute(f"DELETE FROM public.{table}")  # noqa: S608
        connection.execute("DELETE FROM public.cbc_count WHERE circle_id = %s", (CIRCLE_ID,))
        connection.execute(
            "INSERT INTO public.cbc_circle (circle_id, name) VALUES (%s, 'Example Lake')"
            " ON CONFLICT (circle_id) DO NOTHING",
            (CIRCLE_ID,),
        )
        connection.execute(
            "INSERT INTO public.cbc_count (circle_id, count_number, count_year, count_date)"
            " VALUES (%(c)s, 123, 2022, '2022-12-17'), (%(c)s, 124, 2023, '2023-12-16'),"
            " (%(c)s, 125, 2024, '2024-12-14'), (%(c)s, 126, 2025, NULL)",
            {"c": CIRCLE_ID},
        )
        connection.execute(
            "INSERT INTO public.lake (dnr_lake_id, name, location) VALUES"
            " ('11111111', 'North', ST_SetSRID(ST_MakePoint(-93.2, 44.9), 4326)),"
            " ('22222222', 'South', ST_SetSRID(ST_MakePoint(-93.2, 44.7), 4326))"
        )
        connection.execute(
            "INSERT INTO public.river_gauge (site_id, river, name) VALUES"
            " ('USGS-05330000', 'Minnesota River', 'Jordan'),"
            " ('USGS-05331000', 'Mississippi River', 'St. Paul')"
            " ON CONFLICT (site_id) DO NOTHING"
        )
        yield connection


def _snow(conn: psycopg.Connection, rows: list[tuple[str, str, float | None]]) -> None:
    conn.cursor().executemany(
        "INSERT INTO public.north_snow_depth (station, observed_on, snow_depth_in)"
        " VALUES (%s, %s, %s)",
        rows,
    )


def _ice_in(conn: psycopg.Connection, rows: list[tuple[str, str]]) -> None:
    conn.cursor().executemany(
        "INSERT INTO public.lake_ice_report (dnr_lake_id, event, reported_on, source)"
        " VALUES (%s, 'ice_in', %s, 'made up')",
        rows,
    )


def _discharge(conn: psycopg.Connection, rows: list[tuple[str, str, float]]) -> None:
    conn.cursor().executemany(
        "INSERT INTO public.river_daily"
        " (site_id, observed_on, measure, value, is_approved, qualifiers)"
        " VALUES (%s, %s, 'discharge_cfs', %s, true, '{}')",
        rows,
    )


def test_past_values_are_from_the_day_before_each_count(conn: psycopg.Connection) -> None:
    _snow(
        conn,
        [
            ("MNTDLH", "2022-12-16", 4.0),
            ("MNTINL", "2022-12-16", 8.0),
            # On count day, so not known before it.
            ("MNTDLH", "2022-12-17", 30.0),
            ("MNTDLH", "2023-12-15", 10.0),
            ("MNTINL", "2023-12-15", None),
        ],
    )
    # 2022: North froze before the count and South after it. 2023: DNR has no ice-in for
    # South, so it's unknown and left out. 2024: no ice-in for either.
    _ice_in(
        conn,
        [("11111111", "2022-12-10"), ("22222222", "2022-12-20"), ("11111111", "2023-12-01")],
    )
    _discharge(
        conn,
        [
            ("USGS-05330000", "2022-12-16", 1000.0),
            ("USGS-05331000", "2022-12-16", 100.0),
            ("USGS-05330000", "2024-12-13", 0.0),
        ],
    )

    values = load_past_values(conn, CIRCLE_ID, CIRCLE)

    assert values == {
        2022: {
            NORTH_SNOW: pytest.approx(6.0),
            LAKES_FROZEN: pytest.approx(0.5),
            JORDAN: pytest.approx(3.0),
            ST_PAUL: pytest.approx(2.0),
        },
        2023: {NORTH_SNOW: pytest.approx(10.0), LAKES_FROZEN: pytest.approx(1.0)},
        2024: {},
    }


def test_forecast_values_are_the_latest_before_the_count_in_its_window(
    conn: psycopg.Connection,
) -> None:
    _snow(
        conn,
        [
            ("MNTDLH", "2026-12-15", 3.0),
            ("MNTDLH", "2026-12-17", 5.0),
            ("MNTDLH", "2026-12-18", None),
            ("MNTDLH", "2026-12-19", 99.0),
            # Before the window.
            ("MNTINL", "2026-12-01", 20.0),
        ],
    )
    # South has no ice-in yet this winter, so it's still open.
    _ice_in(conn, [("11111111", "2026-12-12")])
    _discharge(
        conn,
        [("USGS-05330000", "2026-12-17", 10000.0), ("USGS-05330000", "2026-12-19", 1.0)],
    )

    values = load_forecast_values(conn, CIRCLE, date(2026, 12, 5), date(2026, 12, 19))

    assert values == {
        NORTH_SNOW: pytest.approx(5.0),
        LAKES_FROZEN: pytest.approx(0.5),
        JORDAN: pytest.approx(4.0),
    }


def test_a_circle_has_the_candidates_its_settings_name() -> None:
    assert [c.name for c in circle_candidates(CIRCLE)] == [
        NORTH_SNOW,
        LAKES_FROZEN,
        JORDAN,
        ST_PAUL,
    ]
    assert circle_candidates(replace(CIRCLE, north_snow=None, lake_ice=None, rivers=None)) == ()
