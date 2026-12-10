import shutil
from collections.abc import Iterator
from dataclasses import replace
from datetime import date
from pathlib import Path

import psycopg
import pytest
from conftest import CIRCLE_ID, FixtureFetcher

from cbc_forecast.cbc_results.download import read_download
from cbc_forecast.cbc_results.load import ResultsSource, store_circle
from cbc_forecast.cbc_results.names import load_current_names
from cbc_forecast.cbc_results.supplement import fetch_mou_supplement, with_supplements
from cbc_forecast.count_weather.codes import load_weather_codes
from cbc_forecast.count_weather.load import load_circle_weather
from cbc_forecast.db import database_url, migrate
from cbc_forecast.forecast.data import NoAudubonDateError, load_circle
from cbc_forecast.model.data import load_found_species, load_numbers_seen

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


def test_a_two_species_name_and_its_current_name_load_as_one_species(
    conn: psycopg.Connection, tmp_path: Path
) -> None:
    folder = tmp_path / "download"
    shutil.copytree(DOWNLOAD, folder)
    species_report = folder / "20990101_Example_CBC_Circle_Species_Report.csv"
    with species_report.open("a", encoding="utf-8") as report:
        report.write(
            "8,ZZEX,Example Lake,45.000100000000003,-93.000100000000003,"
            "US-MN,US,124,12/16/2023 0:00:00,"
            "Wilson's Snipe,Gallinago delicata,1,4,\n"
            "9,ZZEX,Example Lake,45.000200000000000,-93.000200000000000,"
            "US-MN,US,125,12/14/2024 0:00:00,"
            "Wilson's/Common Snipe,Gallinago delicata/gallinago,2,2,\n"
        )
    circle_id = store_circle(conn, read_download(folder, "ZZEX", load_current_names()).results)

    found = load_found_species(conn, circle_id)
    assert found[2023] == {"Canada Goose", "Dark-eyed Junco", "Wilson's Snipe"}
    assert found[2024] == {"Canada Goose", "Wilson's Snipe"}
    assert load_numbers_seen(conn, circle_id)[2024]["Wilson's Snipe"] == 2


def test_each_stored_count_keeps_its_source_and_the_forecast_reads_them(
    conn: psycopg.Connection,
) -> None:
    names = load_current_names()
    circle = with_supplements(
        read_download(DOWNLOAD, "ZZEX", names),
        [fetch_mou_supplement(FixtureFetcher(), CIRCLE_ID, names, load_weather_codes())],
    )
    circle_id = store_circle(conn, circle.results)
    load_circle_weather(conn, circle_id, circle.weather)
    conn.execute(
        "UPDATE public.cbc_circle"
        " SET center = audubon_center, boundary = ST_Buffer(audubon_center, 0.1)"
        " WHERE circle_id = %s",
        (circle_id,),
    )

    stored = conn.execute(
        "SELECT c.count_number, c.source, count(s.*) FILTER (WHERE s.mou_status IS NOT NULL)"
        " FROM public.cbc_count AS c"
        " JOIN public.cbc_species_count AS s USING (circle_id, count_number)"
        " WHERE c.circle_id = %s GROUP BY c.count_number, c.source ORDER BY c.count_number",
        (circle_id,),
    ).fetchall()
    assert stored == [(124, "audubon", 0), (125, "audubon", 0), (126, "mou", 0)]
    weather = conn.execute(
        "SELECT count_number, low_temp_f FROM public.cbc_count_weather WHERE circle_id = %s"
        " ORDER BY count_number",
        (circle_id,),
    ).fetchall()
    # The MOU lists 2025 twice; the row dated on the count date wins.
    assert weather[2] == (126, 12)
    assert load_circle(conn, circle_id).count_sources == (ResultsSource.AUDUBON, ResultsSource.MOU)


def test_the_forecast_reads_the_audubon_date_and_refuses_a_circle_stored_without_it(
    conn: psycopg.Connection,
) -> None:
    results = replace(
        read_download(DOWNLOAD, "ZZEX", load_current_names()).results,
        accessed_on=date(2026, 2, 5),
    )
    circle_id = store_circle(conn, results)
    conn.execute(
        "UPDATE public.cbc_circle"
        " SET center = audubon_center, boundary = ST_Buffer(audubon_center, 0.1)"
        " WHERE circle_id = %s",
        (circle_id,),
    )

    assert load_circle(conn, circle_id).audubon_accessed_on == date(2026, 2, 5)

    conn.execute(
        "UPDATE public.cbc_circle SET audubon_accessed_on = NULL WHERE circle_id = %s",
        (circle_id,),
    )
    with pytest.raises(NoAudubonDateError, match="run load-cbc again"):
        load_circle(conn, circle_id)


def test_each_count_stores_its_effort_detail(conn: psycopg.Connection) -> None:
    circle_id = _load(conn)

    stored = conn.execute(
        "SELECT count_number, foot_miles, car_miles, feeder_hours, owling_hours, owling_miles"
        " FROM public.cbc_count WHERE circle_id = %s ORDER BY count_number",
        (circle_id,),
    ).fetchall()
    assert stored == [(124, 10, 100, 1, 0, 0), (125, None, None, 0, 0, 0)]
