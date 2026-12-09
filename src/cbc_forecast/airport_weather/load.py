from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import psycopg

from cbc_forecast.airport_weather.iem import (
    DAILY_STATION,
    HOURLY_STATIONS,
    DailyObservation,
    HourlyObservation,
    Window,
    daily_url,
    hourly_url,
    parse_daily,
    parse_hourly,
)

# IEM's daily climate record fills in a day or two after the day ends.
SETTLED_AFTER = timedelta(days=3)


@dataclass(frozen=True)
class WindowWeather:
    window: Window
    hourly: tuple[HourlyObservation, ...]
    daily: tuple[DailyObservation, ...]


def is_settled(window: Window, now: datetime) -> bool:
    """Whether IEM's data for the window is final, so a saved copy can be reused."""
    return now >= window.ends_at + SETTLED_AFTER


def fetch_window(get_bytes: Callable[[str], bytes], window: Window) -> WindowWeather:
    """Hourly reports for each station and the daily climate record, one request each.

    @raises IemFormatError: a download does not parse.
    """
    hourly = tuple(
        observation
        for station in HOURLY_STATIONS
        for observation in _hourly(get_bytes, station, window)
    )
    stations = (DAILY_STATION,)
    url = daily_url(stations, window)
    return WindowWeather(window, hourly, parse_daily(get_bytes(url), url, stations, window))


def count_dates(conn: psycopg.Connection) -> list[date]:
    rows = conn.execute(
        "SELECT DISTINCT count_date FROM public.cbc_count"
        " WHERE count_date IS NOT NULL ORDER BY count_date"
    ).fetchall()
    return [row[0] for row in rows]


def store_windows(conn: psycopg.Connection, windows: Sequence[WindowWeather]) -> None:
    """Replaces everything stored inside each window with these readings, in one transaction."""
    with conn.transaction(), conn.cursor() as cur:
        for weather in windows:
            window = weather.window
            cur.execute(
                "DELETE FROM public.weather_hourly WHERE station = ANY(%s)"
                " AND observed_at >= %s AND observed_at < %s",
                (list(HOURLY_STATIONS), window.starts_at, window.ends_at),
            )
            cur.execute(
                "DELETE FROM public.weather_daily WHERE station = %s"
                " AND observed_on BETWEEN %s AND %s",
                (DAILY_STATION, window.first_day, window.target),
            )
            cur.executemany(
                "INSERT INTO public.weather_hourly"
                " (station, observed_at, temperature_f, wind_speed_kt)"
                " VALUES (%s, %s, %s, %s)",
                [
                    (o.station, o.observed_at, o.temperature_f, o.wind_speed_kt)
                    for o in weather.hourly
                ],
            )
            cur.executemany(
                "INSERT INTO public.weather_daily"
                " (station, observed_on, snow_depth_in, precip_in)"
                " VALUES (%s, %s, %s, %s)",
                [(o.station, o.observed_on, o.snow_depth_in, o.precip_in) for o in weather.daily],
            )


def _hourly(
    get_bytes: Callable[[str], bytes], station: str, window: Window
) -> tuple[HourlyObservation, ...]:
    url = hourly_url(station, window)
    return parse_hourly(get_bytes(url), url, station, window)
