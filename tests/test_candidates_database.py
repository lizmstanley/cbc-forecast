from collections.abc import Iterator
from dataclasses import replace
from datetime import date
from pathlib import Path

import psycopg
import pytest
from conftest import EXAMPLE_CIRCLE

from cbc_forecast.circle import AudubonResults, LakeIceSettings, NorthSnowStations
from cbc_forecast.db import database_url, migrate
from cbc_forecast.effort import EFFORT_MEASURES, FEEDER_HOURS, PARTY_HOURS
from cbc_forecast.lake_ice.load import TrackedLake
from cbc_forecast.model.candidates import (
    GAUGES_ICED,
    LAKES_FROZEN,
    NORTH_SNOW,
    REGIONAL_LAKES_FROZEN,
    circle_candidates,
    load_forecast_values,
    load_past_values,
    load_recent_effort,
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
AUDUBON_CIRCLE = replace(
    CIRCLE,
    results=AudubonResults(
        code="ZZEX", download=Path("download.zip"), files=(), supplements=(), accessed_on=None
    ),
)

# One regional lake, Far, and two upstream ice gauges, Mankato and Aitkin.
REGIONAL = replace(
    CIRCLE,
    lake_ice=LakeIceSettings(
        "mn_dnr",
        (TrackedLake("11111111", "North"), TrackedLake("22222222", "South")),
        (TrackedLake("33333333", "Far"),),
    ),
    ice_gauges=(
        Gauge("USGS-05325000", "Minnesota River", "Mankato"),
        Gauge("USGS-05227500", "Mississippi River", "Aitkin"),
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


def _regional(conn: psycopg.Connection) -> None:
    """Stores REGIONAL's regional lake and ice gauges."""
    conn.execute(
        "INSERT INTO public.lake (dnr_lake_id, name, location) VALUES"
        " ('33333333', 'Far', ST_SetSRID(ST_MakePoint(-94.8, 47.5), 4326))"
    )
    conn.execute(
        "INSERT INTO public.river_gauge (site_id, river, name) VALUES"
        " ('USGS-05325000', 'Minnesota River', 'Mankato'),"
        " ('USGS-05227500', 'Mississippi River', 'Aitkin')"
        " ON CONFLICT (site_id) DO NOTHING"
    )


def _gauge_days(conn: psycopg.Connection, rows: list[tuple[str, str, bool, list[str]]]) -> None:
    conn.cursor().executemany(
        "INSERT INTO public.river_daily"
        " (site_id, observed_on, measure, value, is_approved, qualifiers)"
        " VALUES (%s, %s, 'discharge_cfs', 1000, %s, %s)",
        rows,
    )


def test_regional_freeze_up_reads_only_what_ice_marks_can_say(conn: psycopg.Connection) -> None:
    _regional(conn)
    _ice_in(conn, [("11111111", "2022-12-20"), ("33333333", "2022-12-01")])
    _gauge_days(
        conn,
        [
            ("USGS-05325000", "2021-12-01", True, ["ESTIMATED"]),
            ("USGS-05325000", "2022-12-16", True, ["ESTIMATED"]),
            # Before Aitkin's first marked day, so an unmarked day says nothing.
            ("USGS-05227500", "2022-12-16", True, []),
            ("USGS-05227500", "2023-12-10", True, ["ESTIMATED"]),
            # Provisional, so not read.
            ("USGS-05325000", "2023-12-15", False, ["ESTIMATED"]),
            ("USGS-05227500", "2023-12-15", True, []),
        ],
    )

    values = load_past_values(conn, CIRCLE_ID, REGIONAL)

    assert values[2022][LAKES_FROZEN] == pytest.approx(0.0)
    assert values[2022][REGIONAL_LAKES_FROZEN] == pytest.approx(1.0)
    assert values[2022][GAUGES_ICED] == pytest.approx(1.0)
    assert values[2023][GAUGES_ICED] == pytest.approx(0.0)
    assert GAUGES_ICED not in values[2024]


def test_forecast_regional_freeze_up_reads_the_day_before_the_count(
    conn: psycopg.Connection,
) -> None:
    _regional(conn)
    _gauge_days(
        conn,
        [
            ("USGS-05325000", "2025-12-01", True, ["ESTIMATED"]),
            ("USGS-05325000", "2026-12-18", True, ["ESTIMATED"]),
            ("USGS-05227500", "2025-12-01", True, ["ESTIMATED"]),
            ("USGS-05227500", "2026-12-18", False, []),
        ],
    )

    values = load_forecast_values(conn, REGIONAL, date(2026, 12, 5), date(2026, 12, 19))

    # Far has no ice-in yet this winter, so it's still open.
    assert values[REGIONAL_LAKES_FROZEN] == pytest.approx(0.0)
    assert values[GAUGES_ICED] == pytest.approx(1.0)


def test_regional_candidates_are_tested_for_the_open_water_groups() -> None:
    regional = {c.name: c.groups for c in circle_candidates(REGIONAL)[-2:]}

    open_water = frozenset({"raptors", "waterfowl", "gulls"})
    assert regional == {REGIONAL_LAKES_FROZEN: open_water, GAUGES_ICED: open_water}


def test_a_circle_has_the_candidates_its_settings_name() -> None:
    assert [c.name for c in circle_candidates(CIRCLE)] == [
        NORTH_SNOW,
        LAKES_FROZEN,
        JORDAN,
        ST_PAUL,
    ]
    assert circle_candidates(replace(CIRCLE, north_snow=None, lake_ice=None, rivers=None)) == ()


def test_a_circle_from_audubon_data_also_tests_each_effort_measure_for_its_groups() -> None:
    effort = circle_candidates(AUDUBON_CIRCLE)[4:]

    assert [c.name for c in effort] == list(EFFORT_MEASURES)
    assert {c.name: c.groups for c in effort} == {
        "party_hours": None,
        "foot_miles": None,
        "car_miles": None,
        "feeder_hours": frozenset({"ground feeders", "finches and irruptives", "woodpeckers"}),
        "owling_hours": frozenset({"owls"}),
        "owling_miles": frozenset({"owls"}),
    }


def test_past_values_include_each_counts_known_effort(conn: psycopg.Connection) -> None:
    conn.execute(
        "UPDATE public.cbc_count SET party_hours = 80.5, foot_miles = 0, car_miles = 120,"
        " feeder_hours = 6, owling_hours = 2, owling_miles = 3"
        " WHERE circle_id = %s AND count_year = 2023",
        (CIRCLE_ID,),
    )
    conn.execute(
        "UPDATE public.cbc_count SET car_miles = 90 WHERE circle_id = %s AND count_year = 2022",
        (CIRCLE_ID,),
    )

    values = load_past_values(conn, CIRCLE_ID, AUDUBON_CIRCLE)

    # A 0 is a value; a null is left out.
    assert values[2023] == {
        PARTY_HOURS: 80.5,
        "foot_miles": 0.0,
        "car_miles": 120.0,
        FEEDER_HOURS: 6.0,
        "owling_hours": 2.0,
        "owling_miles": 3.0,
    }
    assert values[2022] == {"car_miles": 90.0}
    # An MOU circle has no effort measures, so its effort values are left out.
    assert load_past_values(conn, CIRCLE_ID, CIRCLE)[2023] == {}


def test_recent_effort_is_the_mean_of_the_last_5_counts_before_the_year_with_a_value(
    conn: psycopg.Connection,
) -> None:
    conn.execute(
        "INSERT INTO public.cbc_count (circle_id, count_number, count_year, count_date)"
        " SELECT %s, year - 1899, year, make_date(year, 12, 16) FROM generate_series(2018, 2021)"
        " AS year",
        (CIRCLE_ID,),
    )
    # 2023 has no party hours, and 2025 is the forecast year, so neither counts.
    conn.execute(
        "UPDATE public.cbc_count SET party_hours = count_year - 2000"
        " WHERE circle_id = %s AND count_year NOT IN (2023)",
        (CIRCLE_ID,),
    )
    conn.execute(
        "UPDATE public.cbc_count SET feeder_hours = 3 WHERE circle_id = %s AND count_year = 2024",
        (CIRCLE_ID,),
    )

    recent = load_recent_effort(conn, CIRCLE_ID, 2025)

    assert recent == {PARTY_HOURS: pytest.approx((24 + 22 + 21 + 20 + 19) / 5), FEEDER_HOURS: 3.0}
