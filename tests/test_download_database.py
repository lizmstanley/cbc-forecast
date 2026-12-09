from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest

from cbc_forecast.cbc_results.download import read_download
from cbc_forecast.cbc_results.load import store_circle
from cbc_forecast.cbc_results.names import load_current_names
from cbc_forecast.count_weather.load import load_circle_weather
from cbc_forecast.db import database_url, migrate

DOWNLOAD = Path(__file__).parent / "fixtures" / "audubon_download"
STORED = {
    "circle": "SELECT name, source, audubon_code, ST_Y(audubon_center), ST_X(audubon_center)"
    " FROM public.cbc_circle WHERE circle_id = %s",
    "counts": "SELECT count_number, count_date, participants, party_hours"
    " FROM public.cbc_count WHERE circle_id = %s ORDER BY count_number",
    "species": "SELECT count_number, reported_name, scientific_name, species, number_seen,"
    " is_count_week FROM public.cbc_species_count WHERE circle_id = %s"
    " ORDER BY count_number, reported_name",
    "weather": "SELECT count_number, low_temp_f, wind_low_direction, snow_depth_in, lake_ice::text,"
    " cloud_am, cloud_pm, precipitation_am, precipitation_pm"
    " FROM public.cbc_count_weather WHERE circle_id = %s ORDER BY count_number",
}


@pytest.fixture
def conn() -> Iterator[psycopg.Connection]:
    """A connection whose work is rolled back, so tests leave the database as they found it."""
    with psycopg.connect(database_url()) as connection, connection.transaction(force_rollback=True):
        migrate(connection)
        yield connection


def _load(conn: psycopg.Connection) -> int:
    circle = read_download(DOWNLOAD, "ZZEX", load_current_names())
    circle_id = store_circle(conn, circle.results)
    load_circle_weather(conn, circle_id, circle.weather)
    return circle_id


def _stored(conn: psycopg.Connection, circle_id: int) -> dict[str, list[tuple[object, ...]]]:
    return {
        name: conn.execute(query.encode(), (circle_id,)).fetchall()
        for name, query in STORED.items()
    }


def test_a_second_load_of_the_same_download_changes_nothing(conn: psycopg.Connection) -> None:
    circle_id = _load(conn)
    first = _stored(conn, circle_id)

    assert _load(conn) == circle_id
    assert _stored(conn, circle_id) == first
    assert first["circle"] == [("Example Lake", "audubon", "ZZEX", 45.0002, -93.0002)]
    assert [row[0] for row in first["counts"]] == [124, 125]
    assert len(first["species"]) == 4
    # The Audubon-only cloud and precipitation values pass the table's checks.
    assert [row[0] for row in first["weather"]] == [124, 125]
    assert first["weather"][1][5:] == ("fog", "local_fog", "rain_and_snow", "heavy_rain")
    assert first["weather"][0][5:7] == ("partly_clear", "cloudy")
