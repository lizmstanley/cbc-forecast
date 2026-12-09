from collections.abc import Iterator
from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path

import psycopg
import pytest
from conftest import CIRCLE_ID, FixtureFetcher

from cbc_forecast.cbc_results.audubon import read_audubon_files
from cbc_forecast.cbc_results.load import (
    ResultsSource,
    SpeciesCount,
    fetch_circle_results,
    store_circle,
    stored_audubon_circle_id,
    stored_source,
)
from cbc_forecast.cbc_results.names import load_current_names
from cbc_forecast.cbc_results.pages import MouStatus
from cbc_forecast.count_weather.codes import load_weather_codes
from cbc_forecast.db import database_url, migrate
from cbc_forecast.forecast.data import (
    Circle,
    NoMouStatusesError,
    load_circle,
    load_mou_statuses,
)

COUNT_ROWS = (
    "SELECT count_number, count_year, count_date, participants"
    " FROM public.cbc_count WHERE circle_id = %s ORDER BY count_number"
)
AUDUBON_COUNT_ROWS = (
    "SELECT count_number, count_year, count_date, participants, party_hours"
    " FROM public.cbc_count WHERE circle_id = %s ORDER BY count_number"
)
COUNT_REPORT = Path(__file__).parent / "fixtures" / "audubon" / "count_report.csv"
SPECIES_ROWS = (
    "SELECT count_number, mou_bird_id, reported_name, scientific_name, species,"
    " number_seen, is_count_week"
    " FROM public.cbc_species_count WHERE circle_id = %s"
    " ORDER BY count_number, mou_bird_id, reported_name"
)


@pytest.fixture
def conn() -> Iterator[psycopg.Connection]:
    """A connection whose work is rolled back, so tests leave the database as they found it."""
    with psycopg.connect(database_url()) as connection, connection.transaction(force_rollback=True):
        migrate(connection)
        yield connection


def _rows(
    conn: psycopg.Connection, query: str, circle_id: int = CIRCLE_ID
) -> list[tuple[object, ...]]:
    return conn.execute(query.encode(), (circle_id,)).fetchall()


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


def test_latest_mou_status_is_the_last_count_before_the_year_rarest_name_first(
    conn: psycopg.Connection,
) -> None:
    results = fetch_circle_results(
        FixtureFetcher(), CIRCLE_ID, load_current_names(), load_weather_codes()
    )
    count_2024 = results.counts[1]
    hoary_2024 = SpeciesCount(
        "Redpoll (Hoary)",
        "Acanthis flammea hornemanni",
        "Redpoll",
        1,
        False,
        80070,
        MouStatus.FIRST,
    )
    with_hoary = replace(count_2024, species=(*count_2024.species, hoary_2024))
    store_circle(conn, replace(results, counts=(results.counts[0], with_hoary, results.counts[2])))

    circle = _circle(CIRCLE_ID, ResultsSource.MOU)
    # Redpoll is occasional in 2023, then rare and first under its two 2024 names. Gadwall and
    # Example Warbler are 2025 only, which a 2025 forecast does not see yet.
    assert load_mou_statuses(conn, circle, 2025) == {
        "Canada Goose": MouStatus.PLAIN,
        "Mallard": MouStatus.PLAIN,
        "Redpoll": MouStatus.FIRST,
    }
    # Gadwall was seen only in count week.
    assert load_mou_statuses(conn, circle, 2026) == {
        "Canada Goose": MouStatus.PLAIN,
        "Example Warbler": MouStatus.FIRST,
        "Gadwall": MouStatus.OCCASIONAL,
        "Mallard": MouStatus.PLAIN,
        "Redpoll": MouStatus.FIRST,
    }


def test_audubon_circle_has_no_mou_statuses(conn: psycopg.Connection) -> None:
    circle_id = store_circle(conn, read_audubon_files([COUNT_REPORT], load_current_names()))

    assert load_mou_statuses(conn, _circle(circle_id, ResultsSource.AUDUBON), 2026) == {}


def test_mou_circle_loaded_without_marks_says_to_load_again(conn: psycopg.Connection) -> None:
    store_circle(
        conn,
        fetch_circle_results(
            FixtureFetcher(), CIRCLE_ID, load_current_names(), load_weather_codes()
        ),
    )
    conn.execute(
        "UPDATE public.cbc_species_count SET mou_status = NULL WHERE circle_id = %s", (CIRCLE_ID,)
    )

    with pytest.raises(NoMouStatusesError, match="run load-cbc again"):
        load_mou_statuses(conn, _circle(CIRCLE_ID, ResultsSource.MOU), 2026)


def _circle(circle_id: int, source: ResultsSource) -> Circle:
    return Circle(circle_id, "Example Lake", 44.8, -93.2, source, (source,))


def test_migrate_applies_each_migration_once(conn: psycopg.Connection) -> None:
    assert migrate(conn) == []
    row = conn.execute("SELECT max(version) FROM public.schema_migration").fetchone()
    assert row == (13,)


def test_audubon_circle_keeps_its_id_and_rows_across_reloads(conn: psycopg.Connection) -> None:
    results = read_audubon_files([COUNT_REPORT], load_current_names())

    circle_id = store_circle(conn, results)
    first = (
        _rows(conn, AUDUBON_COUNT_ROWS, circle_id),
        _rows(conn, SPECIES_ROWS, circle_id),
    )
    reloaded_id = store_circle(conn, results)

    assert reloaded_id == circle_id
    assert circle_id >= 1_000_000
    assert stored_source(conn, circle_id) is ResultsSource.AUDUBON
    assert stored_source(conn, CIRCLE_ID) is None
    assert stored_audubon_circle_id(conn, "ZZEX") == circle_id
    assert stored_audubon_circle_id(conn, "ZZXX") is None
    assert conn.execute(
        "SELECT name, audubon_code FROM public.cbc_circle WHERE circle_id = %s", (circle_id,)
    ).fetchone() == ("Example Lake Area", "ZZEX")
    assert first == (
        _rows(conn, AUDUBON_COUNT_ROWS, circle_id),
        _rows(conn, SPECIES_ROWS, circle_id),
    )
    assert first[0] == [
        (124, 2023, date(2023, 12, 16), 31, Decimal("62.5")),
        (125, 2024, date(2024, 12, 14), None, None),
        (126, 2025, date(2026, 1, 2), 28, Decimal(70)),
    ]
    herring = (124, None, "Herring Gull", "Larus argentatus", "American Herring Gull", None, True)
    assert herring in first[1]
    assert len(first[1]) == 7


def test_mou_load_beside_an_audubon_circle_keeps_its_source(conn: psycopg.Connection) -> None:
    audubon_id = store_circle(conn, read_audubon_files([COUNT_REPORT], load_current_names()))
    mou_id = store_circle(
        conn,
        fetch_circle_results(
            FixtureFetcher(), CIRCLE_ID, load_current_names(), load_weather_codes()
        ),
    )

    assert mou_id == CIRCLE_ID
    assert stored_source(conn, mou_id) is ResultsSource.MOU
    assert stored_source(conn, audubon_id) is ResultsSource.AUDUBON


def test_forecast_circle_says_it_came_from_audubon(conn: psycopg.Connection) -> None:
    circle_id = store_circle(conn, read_audubon_files([COUNT_REPORT], load_current_names()))
    conn.execute(
        "UPDATE public.cbc_circle SET center = p, boundary = ST_Buffer(p, 0.1)"
        " FROM (SELECT ST_SetSRID(ST_MakePoint(-93.0, 45.0), 4326) AS p) AS c"
        " WHERE circle_id = %s",
        (circle_id,),
    )

    circle = load_circle(conn, circle_id)
    assert circle.results_source is ResultsSource.AUDUBON
    assert circle.count_sources == (ResultsSource.AUDUBON,)
