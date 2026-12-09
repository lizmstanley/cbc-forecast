from collections.abc import Iterator

import psycopg
import pytest
from conftest import CIRCLE_ID, FixtureFetcher

from cbc_forecast.cbc_results.load import fetch_circle_results, store_circle
from cbc_forecast.cbc_results.names import load_current_names
from cbc_forecast.count_weather.codes import CodeField, load_weather_codes
from cbc_forecast.count_weather.load import CountsNotLoadedError, load_circle_weather
from cbc_forecast.count_weather.page import parse_weather_summary, weather_summary_url
from cbc_forecast.db import database_url, migrate

WEATHER_ROWS = (
    "SELECT count_number, low_temp_f, high_temp_f, wind_low_mph, wind_low_direction,"
    " wind_high_mph, wind_high_direction, snow_depth_in, lake_ice, stream_ice,"
    " cloud_am, cloud_pm, precipitation_am, precipitation_pm"
    " FROM public.cbc_count_weather WHERE circle_id = %s ORDER BY count_number"
)
COLUMNS_BY_FIELD = {
    CodeField.ICE: ("lake_ice", "stream_ice"),
    CodeField.CLOUD: ("cloud_am", "cloud_pm"),
    CodeField.PRECIPITATION: ("precipitation_am", "precipitation_pm"),
    CodeField.WIND_DIRECTION: ("wind_low_direction", "wind_high_direction"),
}


@pytest.fixture
def conn() -> Iterator[psycopg.Connection]:
    """A connection whose work is rolled back, so tests leave the database as they found it."""
    with psycopg.connect(database_url()) as connection, connection.transaction(force_rollback=True):
        migrate(connection)
        yield connection


def _load(conn: psycopg.Connection) -> list[tuple[object, ...]]:
    url = weather_summary_url(CIRCLE_ID)
    published = parse_weather_summary(FixtureFetcher().get_bytes(url), url, load_weather_codes())
    load_circle_weather(conn, CIRCLE_ID, published)
    return conn.execute(WEATHER_ROWS.encode(), (CIRCLE_ID,)).fetchall()


def test_reload_stores_the_same_rows(conn: psycopg.Connection) -> None:
    store_circle(
        conn,
        fetch_circle_results(
            FixtureFetcher(), CIRCLE_ID, load_current_names(), load_weather_codes()
        ),
    )

    first = _load(conn)
    second = _load(conn)

    assert second == first
    assert [row[0] for row in first] == [124, 125, 126]


def test_load_before_cbc_results_says_to_run_load_cbc(conn: psycopg.Connection) -> None:
    with pytest.raises(CountsNotLoadedError, match="run `cbc-forecast load-cbc` first"):
        _load(conn)


def test_every_mapped_value_fits_its_columns(conn: psycopg.Connection) -> None:
    store_circle(
        conn,
        fetch_circle_results(
            FixtureFetcher(), CIRCLE_ID, load_current_names(), load_weather_codes()
        ),
    )
    _load(conn)
    codes = load_weather_codes()

    for field, columns in COLUMNS_BY_FIELD.items():
        for value in {v for v in codes.by_field[field].values() if v is not None}:
            for column in columns:
                conn.execute(
                    psycopg.sql.SQL(
                        "UPDATE public.cbc_count_weather SET {} = %s WHERE circle_id = %s"
                    ).format(psycopg.sql.Identifier(column)),
                    (value, CIRCLE_ID),
                )
