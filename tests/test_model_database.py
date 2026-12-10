from collections.abc import Iterator
from dataclasses import replace
from datetime import date

import psycopg
import pytest
from conftest import EXAMPLE_CIRCLE

from cbc_forecast.circle import LakeIceSettings
from cbc_forecast.db import database_url, migrate
from cbc_forecast.lake_ice.dnr import IceReport
from cbc_forecast.lake_ice.load import LakeIce, TrackedLake, store_lake_ice
from cbc_forecast.model.data import (
    FreezeByDnrIce,
    FreezeByIce,
    Inputs,
    load_counts,
    load_freeze_by_dnr_lake_ice,
    load_freeze_by_lake_ice,
)

CIRCLE_ID = 900
MSP_DATE = date(2022, 12, 17)
FCM_DATE = date(2023, 12, 16)
NO_WEATHER_DATE = date(2025, 12, 20)


def _hourly(
    conn: psycopg.Connection, station: str, day: date, temp_f: float, wind_kt: float
) -> None:
    """Made-up hourly reports for every hour of the day and the 14 days before it."""
    conn.execute(
        "INSERT INTO public.weather_hourly (station, observed_at, temperature_f, wind_speed_kt)"
        " SELECT %s, t, %s, %s FROM generate_series("
        "   (%s::date - 14)::timestamp AT TIME ZONE 'America/Chicago',"
        "   (%s::date + 1)::timestamp AT TIME ZONE 'America/Chicago' - interval '1 hour',"
        "   interval '1 hour') AS t",
        (station, temp_f, wind_kt, day, day),
    )


@pytest.fixture
def conn() -> Iterator[psycopg.Connection]:
    """A connection whose work is rolled back, so tests leave the database as they found it."""
    with psycopg.connect(database_url()) as connection, connection.transaction(force_rollback=True):
        migrate(connection)
        connection.execute("DELETE FROM public.weather_hourly")
        connection.execute("DELETE FROM public.weather_daily")
        connection.execute("DELETE FROM public.cbc_count WHERE circle_id = %s", (CIRCLE_ID,))
        connection.execute(
            "INSERT INTO public.cbc_circle (circle_id, name) VALUES (%s, 'Example Lake')"
            " ON CONFLICT (circle_id) DO NOTHING",
            (CIRCLE_ID,),
        )
        connection.execute(
            "INSERT INTO public.cbc_count"
            " (circle_id, count_number, count_year, count_date, participants) VALUES"
            " (%(c)s, 123, 2022, %(msp)s, 40), (%(c)s, 124, 2023, %(fcm)s, 50),"
            " (%(c)s, 125, 2024, '2024-12-14', NULL), (%(c)s, 126, 2025, %(none)s, 45)",
            {"c": CIRCLE_ID, "msp": MSP_DATE, "fcm": FCM_DATE, "none": NO_WEATHER_DATE},
        )
        connection.execute(
            "INSERT INTO public.cbc_species_count (circle_id, count_number, mou_bird_id,"
            " reported_name, scientific_name, species, number_seen, is_count_week) VALUES"
            " (%(c)s, 123, 1, 'Redpoll (Common)', 'Acanthis flammea', 'Redpoll', 4, false),"
            " (%(c)s, 123, 2, 'Redpoll (Hoary)', 'Acanthis hornemanni', 'Redpoll', 1, false),"
            " (%(c)s, 123, 3, 'Smew', 'Mergellus albellus', 'Smew', NULL, true),"
            " (%(c)s, 123, 4, 'Gadwall', 'Mareca strepera', 'Gadwall', 0, false),"
            " (%(c)s, 123, 5, 'gull sp.', 'Larinae sp.', 'gull sp.', 3, false),"
            " (%(c)s, 124, 6, 'Mallard', 'Anas platyrhynchos', 'Mallard', 12, false)",
            {"c": CIRCLE_ID},
        )
        connection.execute(
            "INSERT INTO public.cbc_count_weather (circle_id, count_number, lake_ice)"
            " VALUES (%(c)s, 123, 'frozen'), (%(c)s, 124, 'open'), (%(c)s, 126, 'frozen')",
            {"c": CIRCLE_ID},
        )
        _hourly(connection, "MSP", MSP_DATE, 20.0, 10.0)
        _hourly(connection, "FCM", MSP_DATE, 0.0, 0.0)
        _hourly(connection, "FCM", FCM_DATE, 30.0, 5.0)
        connection.execute(
            "INSERT INTO public.weather_daily (station, observed_on, snow_depth_in, precip_in)"
            " VALUES ('MNTMSP', %s, 3.0, 0.0), ('MNTMSP', %s, 0.0, 0.1)",
            (MSP_DATE, FCM_DATE),
        )
        yield connection


def test_load_counts_takes_msp_weather_then_fcm_and_count_day_species(
    conn: psycopg.Connection,
) -> None:
    msp, fcm, no_weather = load_counts(conn, CIRCLE_ID, EXAMPLE_CIRCLE)

    assert msp.inputs is not None
    assert fcm.inputs is not None
    assert msp.inputs.mean_wind_mph == pytest.approx(11.5078)
    assert replace(msp.inputs, mean_wind_mph=0.0) == Inputs(
        low_f=20.0,
        high_f=20.0,
        mean_wind_mph=0.0,
        precip_in=0.0,
        snow_depth_in=3.0,
        freezing_degree_days=168.0,
        participants=40,
        count_year=2022,
    )
    assert msp.found == frozenset({"Redpoll"})
    assert (fcm.inputs.low_f, fcm.inputs.freezing_degree_days, fcm.inputs.precip_in) == (
        30.0,
        28.0,
        0.1,
    )
    assert fcm.found == frozenset({"Mallard"})
    assert (no_weather.year, no_weather.inputs) == (2025, None)


def test_numbers_add_up_a_species_entered_twice_and_leave_out_count_week_and_spuhs(
    conn: psycopg.Connection,
) -> None:
    msp, fcm, no_weather = load_counts(conn, CIRCLE_ID, EXAMPLE_CIRCLE)

    assert msp.numbers == {"Redpoll": 5}
    assert fcm.numbers == {"Mallard": 12}
    assert no_weather.numbers == {}


def test_freeze_by_lake_ice_orders_levels_open_to_frozen(conn: psycopg.Connection) -> None:
    assert load_freeze_by_lake_ice(conn, CIRCLE_ID, EXAMPLE_CIRCLE) == [
        FreezeByIce("open", 1, 28.0),
        FreezeByIce("frozen", 1, 168.0),
    ]


def test_freeze_by_dnr_lake_ice_scores_each_local_lake_then_all_of_them(
    conn: psycopg.Connection,
) -> None:
    near, late, far = (
        TrackedLake("27999900", "Near"),
        TrackedLake("27999800", "Late"),
        TrackedLake("04999900", "Far"),
    )
    store_lake_ice(
        conn,
        [
            LakeIce(far, 47.5, -94.8, (IceReport("ice_in", date(2022, 11, 20), "MNPCA"),)),
            LakeIce(
                near,
                44.9,
                -93.2,
                (
                    IceReport("ice_in", date(2022, 12, 1), "MNPCA"),
                    IceReport("ice_in", date(2023, 12, 20), "MNPCA"),
                ),
            ),
            LakeIce(
                late,
                44.9,
                -93.3,
                (IceReport("ice_in", date(2022, 12, 30), "MNPCA"),),
            ),
        ],
    )

    circle = replace(EXAMPLE_CIRCLE, lake_ice=LakeIceSettings("mn_dnr", (near, late), (far,)))

    assert load_freeze_by_dnr_lake_ice(conn, CIRCLE_ID, circle) == [
        FreezeByDnrIce("Late", 1, 0, None, 168.0, None),
        FreezeByDnrIce("Near", 2, 1, 168.0, 28.0, 1.0),
        FreezeByDnrIce("all lakes", 3, 1, 168.0, 98.0, 0.75),
    ]


def test_load_counts_prefers_stations_in_the_circles_order(conn: psycopg.Connection) -> None:
    fcm_first = replace(
        EXAMPLE_CIRCLE, airport=replace(EXAMPLE_CIRCLE.airport, hourly=("FCM", "MSP"))
    )

    both, fcm_only, _ = load_counts(conn, CIRCLE_ID, fcm_first)

    assert both.inputs is not None
    assert fcm_only.inputs is not None
    assert (both.inputs.low_f, both.inputs.mean_wind_mph) == (0.0, 0.0)
    assert fcm_only.inputs.low_f == 30.0
