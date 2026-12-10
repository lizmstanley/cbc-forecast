from collections.abc import Iterator
from datetime import UTC, date, datetime, time, timedelta

import psycopg
import pytest
from conftest import CENTRAL, EXAMPLE_CIRCLE

from cbc_forecast.airport_weather.detail import (
    KNOTS_TO_MPH,
    NORTH_WIND_BEFORE,
    SNOW_HOURS,
    STRONGEST_WIND,
)
from cbc_forecast.db import database_url, migrate
from cbc_forecast.model.weather_detail import load_detail_values
from cbc_forecast.pooled.past_weather import load_past_stand_ins

CIRCLE_ID = 905
COUNT_DATE = date(2024, 12, 14)


@pytest.fixture
def conn() -> Iterator[psycopg.Connection]:
    """A count on Dec 14 2024 and one with no date, rolled back after each test."""
    with psycopg.connect(database_url()) as connection, connection.transaction(force_rollback=True):
        migrate(connection)
        connection.execute("DELETE FROM public.weather_hourly")
        connection.execute("DELETE FROM public.cbc_count WHERE circle_id = %s", (CIRCLE_ID,))
        connection.execute(
            "INSERT INTO public.cbc_circle (circle_id, name) VALUES (%s, 'Example Lake')"
            " ON CONFLICT (circle_id) DO NOTHING",
            (CIRCLE_ID,),
        )
        connection.execute(
            "INSERT INTO public.cbc_count (circle_id, count_number, count_year, count_date)"
            " VALUES (%s, 125, 2024, %s), (%s, 126, 2025, NULL)",
            (CIRCLE_ID, COUNT_DATE, CIRCLE_ID),
        )
        yield connection


def _store(
    conn: psycopg.Connection,
    station: str,
    day: date,
    hours: range,
    *,
    direction: float = 0.0,
    gust_kt: float | None = None,
    codes: str | None = None,
    sky: str | None = None,
) -> None:
    """Made-up reports at :53 past each local hour, 10 kt wind."""
    conn.cursor().executemany(
        "INSERT INTO public.weather_hourly (station, observed_at, temperature_f, wind_speed_kt,"
        " wind_direction_deg, gust_kt, present_weather, sky_cover)"
        " VALUES (%s, %s, 20, 10, %s, %s, %s, %s)",
        [
            (
                station,
                datetime.combine(day, time(hour, 53), tzinfo=CENTRAL).astimezone(UTC),
                direction,
                gust_kt,
                codes,
                sky,
            )
            for hour in hours
        ],
    )


def test_details_come_from_reports_in_the_count_window_in_mph(
    conn: psycopg.Connection,
) -> None:
    for offset in (1, 2, 3):
        _store(conn, "MSP", COUNT_DATE - timedelta(days=offset), range(24))
    # Four days before is outside the window: a wind from the south there would pull the mean.
    _store(conn, "MSP", COUNT_DATE - timedelta(days=4), range(24), direction=180.0)
    _store(conn, "MSP", COUNT_DATE, range(7, 17), gust_kt=30.0, codes="-SN")

    values = load_detail_values(conn, CIRCLE_ID, EXAMPLE_CIRCLE)

    assert set(values) == {2024}
    assert values[2024][SNOW_HOURS] == 1.0
    assert values[2024][STRONGEST_WIND] == pytest.approx(30 * KNOTS_TO_MPH)
    assert values[2024][NORTH_WIND_BEFORE] == pytest.approx(10 * KNOTS_TO_MPH)


def test_a_detail_the_first_station_lacks_comes_from_the_next(conn: psycopg.Connection) -> None:
    _store(conn, "MSP", COUNT_DATE, range(7, 17), codes="FG")
    for offset in (1, 2, 3):
        _store(conn, "FCM", COUNT_DATE - timedelta(days=offset), range(24), direction=180.0)
    _store(conn, "FCM", COUNT_DATE, range(7, 17), codes="-SN")

    values = load_detail_values(conn, CIRCLE_ID, EXAMPLE_CIRCLE)[2024]

    assert values[SNOW_HOURS] == 0.0
    assert values[NORTH_WIND_BEFORE] == pytest.approx(-10 * KNOTS_TO_MPH)


def test_past_stand_ins_take_each_term_from_the_first_station_with_enough_count_hours(
    conn: psycopg.Connection,
) -> None:
    # MSP reported only three count hours, too few; FCM reported all of them.
    _store(conn, "MSP", COUNT_DATE, range(7, 10), codes="+SN", sky="OVC")
    _store(conn, "FCM", COUNT_DATE, range(7, 12), direction=90.0, codes="-SN", sky="FEW SCT")
    _store(conn, "FCM", COUNT_DATE, range(12, 17), direction=90.0, codes="-SN FG", sky="FEW")
    conn.execute(
        "UPDATE public.weather_hourly SET temperature_f = 5 WHERE station = 'FCM'"
        " AND observed_at = %s",
        (datetime.combine(COUNT_DATE, time(9, 53), tzinfo=CENTRAL).astimezone(UTC),),
    )
    conn.execute(
        "INSERT INTO public.weather_daily (station, observed_on, snow_depth_in)"
        " VALUES ('MNTMSP', %s, 4)",
        (COUNT_DATE,),
    )

    past = load_past_stand_ins(conn, CIRCLE_ID, EXAMPLE_CIRCLE)

    assert past == {
        2024: {
            "low_f": 5.0,
            "high_f": 20.0,
            "max_wind_mph": pytest.approx(10 * KNOTS_TO_MPH),
            "min_wind_mph": pytest.approx(10 * KNOTS_TO_MPH),
            "snow_falling": 1.0,
            "rain_falling": 0.0,
            "fog": 1.0,
            "cloud_cover": 1.5,
            "wind_from_north": pytest.approx(0.0),
            "wind_from_east": 1.0,
            "snow_depth_in": 4.0,
        }
    }


def test_past_reports_with_no_wind_direction_give_no_conditions(
    conn: psycopg.Connection,
) -> None:
    _store(conn, "MSP", COUNT_DATE, range(7, 17))
    conn.execute("UPDATE public.weather_hourly SET wind_direction_deg = NULL")

    past = load_past_stand_ins(conn, CIRCLE_ID, EXAMPLE_CIRCLE)

    assert set(past[2024]) == {"low_f", "high_f", "max_wind_mph", "min_wind_mph"}
