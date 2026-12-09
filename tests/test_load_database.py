from collections.abc import Iterator
from dataclasses import replace

import psycopg
import pytest
from conftest import CIRCLE_ID, FixtureFetcher

from cbc_forecast.cbc_results.load import fetch_circle_results, store_circle
from cbc_forecast.cbc_results.names import load_current_names
from cbc_forecast.count_weather.codes import load_weather_codes
from cbc_forecast.db import database_url, migrate

COUNT_ROWS = (
    "SELECT count_number, count_year, count_date, participants"
    " FROM public.cbc_count WHERE circle_id = %s ORDER BY count_number"
)
SPECIES_ROWS = (
    "SELECT count_number, mou_bird_id, reported_name, scientific_name, species,"
    " number_seen, is_count_week"
    " FROM public.cbc_species_count WHERE circle_id = %s ORDER BY count_number, mou_bird_id"
)


@pytest.fixture
def conn() -> Iterator[psycopg.Connection]:
    """A connection whose work is rolled back, so tests leave the database as they found it."""
    with psycopg.connect(database_url()) as connection, connection.transaction(force_rollback=True):
        migrate(connection)
        yield connection


def _rows(conn: psycopg.Connection, query: str) -> list[tuple[object, ...]]:
    return conn.execute(query.encode(), (CIRCLE_ID,)).fetchall()


def test_reload_produces_identical_rows_without_duplicates(conn: psycopg.Connection) -> None:
    results = fetch_circle_results(
        FixtureFetcher(), CIRCLE_ID, load_current_names(), load_weather_codes()
    )

    store_circle(conn, results)
    first = (_rows(conn, COUNT_ROWS), _rows(conn, SPECIES_ROWS))
    store_circle(conn, results)
    second = (_rows(conn, COUNT_ROWS), _rows(conn, SPECIES_ROWS))

    assert second == first
    assert len(first[0]) == 3
    assert len(first[1]) == 8


def test_reload_drops_rows_no_longer_published(conn: psycopg.Connection) -> None:
    results = fetch_circle_results(
        FixtureFetcher(), CIRCLE_ID, load_current_names(), load_weather_codes()
    )
    latest = results.counts[-1]
    without_last_species = replace(
        results, counts=(*results.counts[:-1], replace(latest, species=latest.species[:-1]))
    )

    store_circle(conn, results)
    store_circle(conn, without_last_species)

    assert len(_rows(conn, SPECIES_ROWS)) == 7


def test_stored_rows_keep_count_week_and_mapped_names(conn: psycopg.Connection) -> None:
    store_circle(
        conn,
        fetch_circle_results(
            FixtureFetcher(), CIRCLE_ID, load_current_names(), load_weather_codes()
        ),
    )

    hoary = (124, 80070, "Redpoll (Hoary)", "Acanthis flammea hornemanni", "Redpoll", None, True)
    assert hoary in _rows(conn, SPECIES_ROWS)
    counts = _rows(conn, COUNT_ROWS)
    assert counts[0][2:] == (None, None)


def test_migrate_applies_each_migration_once(conn: psycopg.Connection) -> None:
    assert migrate(conn) == []
    row = conn.execute("SELECT max(version) FROM public.schema_migration").fetchone()
    assert row == (4,)
