from collections.abc import Iterator
from datetime import date

import psycopg
import pytest

from cbc_forecast.db import database_url, migrate
from cbc_forecast.lake_ice.dnr import IceReport
from cbc_forecast.lake_ice.load import (
    IceInRecord,
    LakeIce,
    TrackedLake,
    store_lake_ice,
    stored_ice_in_records,
)

CIRCLE_ID = 900
NEAR = TrackedLake("27999900", "Near")
FAR = TrackedLake("70999900", "Far")
NEAR_REPORTS = (
    IceReport("ice_in", date(2022, 12, 1), "MNPCA"),
    IceReport("ice_in", date(2022, 12, 5), "MNDNR-SCO"),
    IceReport("ice_out", date(2023, 4, 1), "MNPCA"),
    IceReport("ice_in", date(2023, 12, 20), "MNPCA"),
    # Froze, then opened again before the count.
    IceReport("ice_in", date(2024, 11, 20), "MNPCA"),
    IceReport("ice_out", date(2024, 11, 26), "MNPCA"),
)
COUNTS = {
    122: date(2022, 12, 17),
    123: date(2023, 12, 16),
    124: date(2024, 12, 14),
    125: date(2025, 12, 20),
}
LAKE_ROWS = (
    "SELECT count_number, name, is_inside_circle, ice_in, ice_out, frozen, past_winters,"
    " past_winters_frozen, typical_ice_in"
    " FROM public.cbc_count_lake_ice WHERE circle_id = %s ORDER BY count_number, name"
)


@pytest.fixture
def conn() -> Iterator[psycopg.Connection]:
    """A connection whose work is rolled back, so tests leave the database as they found it."""
    with psycopg.connect(database_url()) as connection, connection.transaction(force_rollback=True):
        migrate(connection)
        connection.execute("DELETE FROM public.lake")
        connection.execute("DELETE FROM public.cbc_count WHERE circle_id = %s", (CIRCLE_ID,))
        connection.execute(
            "INSERT INTO public.cbc_circle (circle_id, name) VALUES (%s, 'Example Lake')"
            " ON CONFLICT (circle_id) DO NOTHING",
            (CIRCLE_ID,),
        )
        # A circle about 11 km across around the near lake, so the far lake falls outside.
        connection.execute(
            "UPDATE public.cbc_circle SET center = ST_SetSRID(ST_MakePoint(-93.2, 44.9), 4326),"
            " boundary = ST_Buffer(ST_SetSRID(ST_MakePoint(-93.2, 44.9), 4326), 0.05)"
            " WHERE circle_id = %s",
            (CIRCLE_ID,),
        )
        connection.cursor().executemany(
            "INSERT INTO public.cbc_count (circle_id, count_number, count_year, count_date)"
            " VALUES (%s, %s, %s, %s)",
            [(CIRCLE_ID, n, d.year, d) for n, d in COUNTS.items()],
        )
        store_lake_ice(
            connection,
            [LakeIce(NEAR, 44.91, -93.21, NEAR_REPORTS), LakeIce(FAR, 44.7, -93.4, ())],
        )
        yield connection


def test_each_count_says_whether_each_lake_had_frozen_and_how_past_winters_compare(
    conn: psycopg.Connection,
) -> None:
    rows = conn.execute(LAKE_ROWS, (CIRCLE_ID,)).fetchall()

    assert rows == [
        (122, "Far", False, None, None, None, 0, 0, None),
        (122, "Near", True, date(2022, 12, 1), date(2023, 4, 1), True, 0, 0, None),
        (123, "Far", False, None, None, None, 0, 0, None),
        (123, "Near", True, date(2023, 12, 20), None, False, 1, 1, date(2023, 12, 1)),
        (124, "Far", False, None, None, None, 0, 0, None),
        (124, "Near", True, date(2024, 11, 20), date(2024, 11, 26), False, 2, 1, date(2024, 12, 1)),
        (125, "Far", False, None, None, None, 0, 0, None),
        # 2022 was frozen by December 20, 2023 froze that day, and 2024 had opened again.
        (125, "Near", True, None, None, None, 3, 2, date(2025, 12, 1)),
    ]


def test_totals_count_lakes_known_and_frozen_per_count(conn: psycopg.Connection) -> None:
    rows = conn.execute(
        "SELECT count_number, lakes, lakes_known, lakes_frozen"
        " FROM public.cbc_count_lake_ice_total WHERE circle_id = %s ORDER BY count_number",
        (CIRCLE_ID,),
    ).fetchall()

    assert rows == [(122, 2, 1, 1), (123, 2, 1, 0), (124, 2, 1, 0), (125, 2, 0, 0)]


def test_a_january_ice_in_and_the_spring_ice_out_belong_to_the_winter_before(
    conn: psycopg.Connection,
) -> None:
    store_lake_ice(
        conn,
        [
            LakeIce(
                NEAR,
                44.91,
                -93.21,
                (
                    IceReport("ice_in", date(2026, 1, 3), "MNPCA"),
                    IceReport("ice_out", date(2026, 4, 2), "MNPCA"),
                ),
            )
        ],
    )

    winters = conn.execute(
        "SELECT event, winter FROM public.lake_ice_report ORDER BY reported_on"
    ).fetchall()
    on_count_day = conn.execute(
        "SELECT ice_in, frozen FROM public.lake_ice_on('2026-01-05') WHERE name = 'Near'"
    ).fetchone()

    assert winters == [("ice_in", 2025), ("ice_out", 2025)]
    assert on_count_day == (date(2026, 1, 3), True)


def test_storing_again_replaces_the_lakes_and_their_reports(conn: psycopg.Connection) -> None:
    store_lake_ice(conn, [LakeIce(NEAR, 45.0, -93.0, NEAR_REPORTS[:2])])

    lakes = conn.execute(
        "SELECT dnr_lake_id, ST_X(location), ST_Y(location) FROM public.lake"
    ).fetchall()
    reports = conn.execute(
        "SELECT dnr_lake_id, event, reported_on, source FROM public.lake_ice_report"
        " ORDER BY reported_on"
    ).fetchall()

    assert lakes == [(NEAR.dnr_lake_id, -93.0, 45.0)]
    assert reports == [
        (NEAR.dnr_lake_id, "ice_in", date(2022, 12, 1), "MNPCA"),
        (NEAR.dnr_lake_id, "ice_in", date(2022, 12, 5), "MNDNR-SCO"),
    ]


def test_record_lengths_count_winters_with_an_ice_in(conn: psycopg.Connection) -> None:
    assert stored_ice_in_records(conn) == [IceInRecord("Near", 3, 2022, 2024)]


def test_a_winter_with_an_ice_out_but_no_ice_in_is_unknown(conn: psycopg.Connection) -> None:
    store_lake_ice(
        conn, [LakeIce(NEAR, 44.91, -93.21, (IceReport("ice_out", date(2025, 4, 1), "MNPCA"),))]
    )

    assert conn.execute(
        "SELECT ice_in, ice_out, frozen FROM public.lake_ice_on('2025-04-10')"
    ).fetchall() == [(None, date(2025, 4, 1), None)]
