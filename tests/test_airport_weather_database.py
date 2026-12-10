from collections.abc import Iterator, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta

import psycopg
import pytest
from conftest import CENTRAL

from cbc_forecast.airport_weather.iem import Window, daily_url, hourly_url
from cbc_forecast.airport_weather.load import count_dates, fetch_window, store_windows
from cbc_forecast.circle import AirportStations
from cbc_forecast.db import database_url, migrate
from cbc_forecast.forecast.data import load_observed

CIRCLE_ID = 900
COUNT_DATE = date(2024, 12, 14)
HOURLY_HEADER = "station,valid,tmpf,sknt,drct,gust,wxcodes,skyc1,skyc2,skyc3,skyc4"
DAILY_HEADER = "station,station_name,day,doy,snowd,precip"
STATIONS = AirportStations(hourly=("MSP", "FCM"), daily="MNTMSP", daily_network="MNCLIMATE")
COUNT_ROWS = (
    "SELECT w.station, w.low_f, w.high_f, w.mean_wind_mph, w.freezing_degree_days,"
    " w.snow_depth_in, w.precip_in"
    " FROM public.cbc_count AS c"
    " CROSS JOIN LATERAL public.airport_weather_on(c.count_date, 'MNTMSP', %s) AS w"
    " WHERE c.circle_id = %s ORDER BY w.station"
)
STORED_ROWS = (
    "SELECT station, observed_at, temperature_f, wind_speed_kt FROM public.weather_hourly"
    " ORDER BY station, observed_at",
    "SELECT station, observed_on, snow_depth_in, precip_in FROM public.weather_daily"
    " ORDER BY station, observed_on",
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
            "INSERT INTO public.cbc_count (circle_id, count_number, count_year, count_date)"
            " VALUES (%s, 125, 2024, %s), (%s, 126, 2025, NULL)",
            (CIRCLE_ID, COUNT_DATE, CIRCLE_ID),
        )
        yield connection


def _hours(
    station: str, day: date, temperatures: Sequence[float], winds: Sequence[float | None]
) -> list[str]:
    """Made-up routine reports at :53 past each local hour, as IEM writes them in UTC."""
    rows = []
    for hour, (temperature, wind) in enumerate(zip(temperatures, winds, strict=True)):
        local = datetime.combine(day, time(hour, 53), tzinfo=CENTRAL)
        valid = local.astimezone(UTC).strftime("%Y-%m-%d %H:%M")
        rows.append(
            f"{station},{valid},{temperature},{'M' if wind is None else wind},M,M,M,M,M,M,M"
        )
    return rows


def _msp_hours(target: date) -> list[str]:
    """Freezing degree-days before the target: 7 days at 1, 6 at 12, 1 at 0; total 79."""
    rows = []
    for offset in range(14, 0, -1):
        day = target - timedelta(days=offset)
        if offset > 7:
            temperatures = [28.0, 34.0] * 12
        elif offset > 1:
            temperatures = [20.0] * 24
        else:
            temperatures = [40.0] * 24
        rows += _hours("MSP", day, temperatures, [10.0] * 24)
    return rows


def _iem_pages(target: date, *, count_day_observed: bool) -> dict[str, bytes]:
    window = Window(target, CENTRAL)
    msp = _msp_hours(target)
    fcm: list[str] = []
    if count_day_observed:
        msp += _hours("MSP", target, [float(t) for t in range(20, 44)], [10.0] * 24)
        # Reports only on the count day, with too few wind readings for a mean.
        fcm = _hours("FCM", target, [float(t) for t in range(10, 34)], [None] * 5 + [3.0] * 19)
    daily = [
        f"MNTMSP,Minneapolis-St Paul Area,{target - timedelta(days=1):%Y/%m/%d},1,M,0.0",
        f"MNTMSP,Minneapolis-St Paul Area,{target:%Y/%m/%d},2,4.0,0.0001",
    ][: 2 if count_day_observed else 1]
    return {
        hourly_url("MSP", window): "\n".join([HOURLY_HEADER, *msp]).encode(),
        hourly_url("FCM", window): "\n".join([HOURLY_HEADER, *fcm]).encode(),
        daily_url(("MNTMSP",), "MNCLIMATE", window): "\r\n".join(
            ["# made up", DAILY_HEADER, *daily]
        ).encode(),
    }


def _load(conn: psycopg.Connection, target: date, *, count_day_observed: bool = True) -> None:
    pages = _iem_pages(target, count_day_observed=count_day_observed)
    window = Window(target, CENTRAL)
    store_windows(conn, STATIONS, [fetch_window(pages.__getitem__, STATIONS, window)])


def test_count_day_weather_and_freezing_degree_days_per_station(
    conn: psycopg.Connection,
) -> None:
    _load(conn, COUNT_DATE)

    rows = conn.execute(COUNT_ROWS, ("America/Chicago", CIRCLE_ID)).fetchall()

    assert rows == [
        ("FCM", 10.0, 33.0, None, None, 4.0, 0.0001),
        ("MSP", 20.0, 43.0, pytest.approx(11.5078), 79.0, 4.0, 0.0001),
    ]


def test_upcoming_date_has_freezing_degree_days_before_its_day_is_observed(
    conn: psycopg.Connection,
) -> None:
    upcoming = date(2026, 12, 19)
    _load(conn, upcoming, count_day_observed=False)

    rows = conn.execute(
        "SELECT station, low_f, freezing_degree_days, snow_depth_in"
        " FROM public.airport_weather_on(%s, 'MNTMSP', 'America/Chicago') ORDER BY station",
        (upcoming,),
    ).fetchall()

    assert rows == [("MSP", None, 79.0, None)]


def test_day_with_too_few_readings_leaves_freezing_degree_days_null(
    conn: psycopg.Connection,
) -> None:
    _load(conn, COUNT_DATE)
    conn.execute(
        "DELETE FROM public.weather_hourly WHERE station = 'MSP'"
        " AND observed_at >= '2024-12-01 00:00-06' AND observed_at < '2024-12-01 05:00-06'"
    )

    rows = conn.execute(COUNT_ROWS, ("America/Chicago", CIRCLE_ID)).fetchall()

    assert rows[1][:5] == ("MSP", 20.0, 43.0, pytest.approx(11.5078), None)


def test_reload_produces_identical_rows(conn: psycopg.Connection) -> None:
    _load(conn, COUNT_DATE)
    first = [conn.execute(query).fetchall() for query in STORED_ROWS]
    _load(conn, COUNT_DATE)
    second = [conn.execute(query).fetchall() for query in STORED_ROWS]

    assert second == first
    assert [len(rows) for rows in first] == [14 * 24 + 24 + 24, 2]


def test_reload_drops_readings_no_longer_reported(conn: psycopg.Connection) -> None:
    _load(conn, COUNT_DATE)
    _load(conn, COUNT_DATE, count_day_observed=False)

    count = conn.execute("SELECT count(*) FROM public.weather_hourly").fetchone()

    assert count == (14 * 24,)


def test_count_days_are_local_days_in_the_given_time_zone(conn: psycopg.Connection) -> None:
    _load(conn, COUNT_DATE)

    rows = conn.execute(COUNT_ROWS, ("America/New_York", CIRCLE_ID)).fetchall()

    # An hour later than Central, the Eastern count day starts at 23:53 Central on the day before
    # (40 °F) and drops the last Central hour (43 °F).
    assert rows[1][:3] == ("MSP", 20.0, 42.0)


def test_reload_keeps_other_stations_readings(conn: psycopg.Connection) -> None:
    conn.execute(
        "INSERT INTO public.weather_hourly (station, observed_at, temperature_f)"
        " VALUES ('DLH', '2024-12-14 12:00-06', 5.0)"
    )
    conn.execute(
        "INSERT INTO public.weather_daily (station, observed_on, snow_depth_in)"
        " VALUES ('MN2248', '2024-12-14', 20.0)"
    )

    _load(conn, COUNT_DATE)

    kept = conn.execute(
        "SELECT (SELECT count(*) FROM public.weather_hourly WHERE station = 'DLH'),"
        " (SELECT count(*) FROM public.weather_daily WHERE station = 'MN2248')"
    ).fetchone()
    assert kept == (1, 1)


def test_count_dates_are_the_circles_dated_counts(conn: psycopg.Connection) -> None:
    conn.execute(
        "INSERT INTO public.cbc_circle (circle_id, name) VALUES (901, 'Other Lake')"
        " ON CONFLICT (circle_id) DO NOTHING"
    )
    conn.execute(
        "INSERT INTO public.cbc_count (circle_id, count_number, count_year, count_date)"
        " VALUES (901, 125, 2024, '2024-12-21')"
    )

    dates = count_dates(conn, CIRCLE_ID)

    assert COUNT_DATE in dates
    assert date(2024, 12, 21) not in dates
    assert None not in dates


def test_snow_depth_and_precipitation_come_from_the_given_daily_record(
    conn: psycopg.Connection,
) -> None:
    _load(conn, COUNT_DATE)
    conn.execute(
        "INSERT INTO public.weather_daily (station, observed_on, snow_depth_in, precip_in)"
        " VALUES ('MN2248', %s, 20.0, 0.5)",
        (COUNT_DATE,),
    )

    rows = conn.execute(
        "SELECT station, snow_depth_in, precip_in"
        " FROM public.airport_weather_on(%s, 'MN2248', 'America/Chicago') ORDER BY station",
        (COUNT_DATE,),
    ).fetchall()

    assert rows == [("FCM", 20.0, 0.5), ("MSP", 20.0, 0.5)]


def test_observed_hours_keep_the_first_listed_stations_reading(conn: psycopg.Connection) -> None:
    _load(conn, COUNT_DATE)
    conn.execute(
        "INSERT INTO public.weather_hourly (station, observed_at, temperature_f)"
        " VALUES ('FCM', '2024-12-13 12:53-06', -5.0)"
    )
    conn.execute(
        "INSERT INTO public.weather_daily (station, observed_on, snow_depth_in)"
        " VALUES ('MN2248', '2024-12-13', 20.0)"
    )
    msp_stations = replace(STATIONS, daily="MN2248")
    fcm_stations = AirportStations(hourly=("FCM", "MSP"), daily="MN2248", daily_network="MNCLIMATE")
    noon = datetime(2024, 12, 13, 18, tzinfo=UTC)

    msp_first = load_observed(conn, msp_stations, Window(COUNT_DATE, CENTRAL), COUNT_DATE)
    observed = load_observed(conn, fcm_stations, Window(COUNT_DATE, CENTRAL), COUNT_DATE)

    assert msp_first.temperature_f[noon] == 40.0
    assert (observed.temperature_f[noon], observed.snow_depth_in) == (-5.0, 20.0)


def test_on_count_day_observed_hours_include_it_and_snow_depth_is_from_the_day_before(
    conn: psycopg.Connection,
) -> None:
    _load(conn, COUNT_DATE)
    day_before = COUNT_DATE - timedelta(days=1)
    conn.execute(
        "UPDATE public.weather_daily SET snow_depth_in = 3.0"
        " WHERE station = 'MNTMSP' AND observed_on = %s",
        (day_before,),
    )
    # 12:53 AM Central on count day, reported at 20 °F and 10 kt.
    first_hour = datetime(2024, 12, 14, 6, tzinfo=UTC)

    observed = load_observed(conn, STATIONS, Window(COUNT_DATE, CENTRAL), COUNT_DATE)

    assert observed.temperature_f[first_hour] == 20.0
    assert observed.wind_mph[first_hour] == pytest.approx(11.5078)
    # Count day's own reading of 4.0 in is left out.
    assert (observed.snow_depth_on, observed.snow_depth_in) == (day_before, 3.0)


def test_a_count_ahead_takes_snow_depth_through_today(conn: psycopg.Connection) -> None:
    _load(conn, COUNT_DATE)
    target = COUNT_DATE + timedelta(days=3)

    observed = load_observed(conn, STATIONS, Window(target, CENTRAL), COUNT_DATE)

    assert (observed.snow_depth_on, observed.snow_depth_in) == (COUNT_DATE, 4.0)
