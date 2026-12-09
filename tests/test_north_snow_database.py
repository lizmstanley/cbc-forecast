from collections.abc import Iterator
from datetime import date, timedelta

import psycopg
import pytest
from conftest import CENTRAL

from cbc_forecast.airport_weather.iem import Window, daily_url
from cbc_forecast.circle import NorthSnowStations
from cbc_forecast.db import database_url, migrate
from cbc_forecast.north_snow.load import fetch_window, store_windows

CIRCLE_ID = 900
OTHER_CIRCLE_ID = 901
STATIONS = NorthSnowStations(daily=("MNTDLH", "MN3303", "MNTINL"), daily_network="MNCLIMATE")
COUNT_DATES = (date(2022, 12, 17), date(2023, 12, 16), date(2024, 12, 14))
HEADER = "station,station_name,day,doy,snowd,precip"
VIEW_ROWS = (
    "SELECT count_year, station, snow_depth_in, depth_rank, counts_ranked"
    " FROM public.cbc_count_north_snow WHERE circle_id = %s ORDER BY count_year, station"
)
STORED_ROWS = (
    "SELECT station, observed_on, snow_depth_in FROM public.north_snow_depth"
    " ORDER BY station, observed_on"
)


@pytest.fixture
def conn() -> Iterator[psycopg.Connection]:
    """A connection whose work is rolled back, so tests leave the database as they found it."""
    with psycopg.connect(database_url()) as connection, connection.transaction(force_rollback=True):
        migrate(connection)
        connection.execute("DELETE FROM public.north_snow_depth")
        connection.execute(
            "DELETE FROM public.cbc_count WHERE circle_id = ANY(%s)",
            ([CIRCLE_ID, OTHER_CIRCLE_ID],),
        )
        connection.execute(
            "INSERT INTO public.cbc_circle (circle_id, name)"
            " VALUES (%s, 'Example Lake'), (%s, 'Other Lake') ON CONFLICT (circle_id) DO NOTHING",
            (CIRCLE_ID, OTHER_CIRCLE_ID),
        )
        connection.execute(
            "INSERT INTO public.cbc_count (circle_id, count_number, count_year, count_date)"
            " VALUES (%s, 123, 2022, %s), (%s, 124, 2023, %s), (%s, 125, 2024, %s),"
            " (%s, 126, 2025, NULL), (%s, 124, 2023, '2023-12-20')",
            (
                CIRCLE_ID,
                COUNT_DATES[0],
                CIRCLE_ID,
                COUNT_DATES[1],
                CIRCLE_ID,
                COUNT_DATES[2],
                CIRCLE_ID,
                OTHER_CIRCLE_ID,
            ),
        )
        yield connection


def _store_depths(conn: psycopg.Connection, depths: list[tuple[str, date, float | None]]) -> None:
    conn.cursor().executemany(
        "INSERT INTO public.north_snow_depth (station, observed_on, snow_depth_in)"
        " VALUES (%s, %s, %s)",
        depths,
    )


def _page(target: date, depth_by_station: dict[str, str]) -> bytes:
    rows = [
        f"{station},Example,{target - timedelta(days=offset):%Y/%m/%d},1,{depth},M"
        for station, depth in depth_by_station.items()
        for offset in range(14, -1, -1)
    ]
    return "\r\n".join(["# made up", HEADER, *rows]).encode()


def _load(conn: psycopg.Connection, target: date, depth_by_station: dict[str, str]) -> None:
    window = Window(target, CENTRAL)
    url = daily_url(STATIONS.daily, STATIONS.daily_network, window)
    pages = {url: _page(target, depth_by_station)}
    store_windows(conn, STATIONS, [fetch_window(pages.__getitem__, STATIONS, window)])


def test_view_ranks_each_count_against_the_counts_before_it(conn: psycopg.Connection) -> None:
    _store_depths(
        conn,
        [
            ("MNTDLH", COUNT_DATES[0], 10.0),
            ("MNTDLH", COUNT_DATES[1], 4.0),
            ("MNTDLH", COUNT_DATES[2], 10.0),
            ("MNTINL", COUNT_DATES[0], 0.0),
            ("MNTINL", COUNT_DATES[1], None),
            ("MNTINL", COUNT_DATES[2], 0.0001),
            # The other circle's count day is not one of this circle's counts.
            ("MNTDLH", date(2023, 12, 20), 30.0),
        ],
    )

    rows = conn.execute(VIEW_ROWS, (CIRCLE_ID,)).fetchall()

    assert rows == [
        (2022, "MNTDLH", 10.0, 1, 1),
        (2022, "MNTINL", 0.0, 1, 1),
        (2023, "MNTDLH", 4.0, 2, 2),
        (2023, "MNTINL", None, None, None),
        (2024, "MNTDLH", 10.0, 1, 3),
        (2024, "MNTINL", 0.0001, 1, 2),
    ]


def test_upcoming_date_ranks_against_every_earlier_count(conn: psycopg.Connection) -> None:
    upcoming = date(2026, 12, 19)
    _store_depths(
        conn,
        [
            ("MNTDLH", COUNT_DATES[0], 10.0),
            ("MNTDLH", COUNT_DATES[1], 4.0),
            ("MNTDLH", COUNT_DATES[2], 8.0),
            ("MNTDLH", upcoming, 6.0),
        ],
    )

    rows = conn.execute(
        "SELECT station, snow_depth_in, depth_rank, counts_ranked"
        " FROM public.north_snow_on(%s, %s)",
        (CIRCLE_ID, upcoming),
    ).fetchall()

    assert rows == [("MNTDLH", 6.0, 3, 4)]


def test_load_stores_every_station_for_the_window(conn: psycopg.Connection) -> None:
    _load(conn, COUNT_DATES[2], {"MNTDLH": "12.0", "MN3303": "8.0", "MNTINL": "M"})

    stored = conn.execute(STORED_ROWS).fetchall()

    assert len(stored) == 3 * 15
    assert stored[0] == ("MN3303", date(2024, 11, 30), 8.0)
    assert ("MNTINL", COUNT_DATES[2], None) in stored


def test_reload_replaces_the_window(conn: psycopg.Connection) -> None:
    _load(conn, COUNT_DATES[2], {"MNTDLH": "12.0", "MN3303": "8.0", "MNTINL": "6.0"})
    first = conn.execute(STORED_ROWS).fetchall()
    _load(conn, COUNT_DATES[2], {"MNTDLH": "12.0", "MN3303": "8.0", "MNTINL": "6.0"})
    second = conn.execute(STORED_ROWS).fetchall()
    _load(conn, COUNT_DATES[2], {"MNTDLH": "3.0"})
    third = conn.execute(STORED_ROWS).fetchall()

    assert second == first
    assert {row[0] for row in third} == {"MNTDLH"}
    assert {row[2] for row in third} == {3.0}
