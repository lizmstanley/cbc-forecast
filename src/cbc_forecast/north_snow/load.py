from collections.abc import Callable, Sequence
from dataclasses import dataclass

import psycopg

from cbc_forecast.airport_weather.iem import DailyObservation, Window, daily_url, parse_daily
from cbc_forecast.circle import NorthSnowStations


@dataclass(frozen=True)
class WindowSnow:
    window: Window
    depths: tuple[DailyObservation, ...]


def fetch_window(
    get_bytes: Callable[[str], bytes], stations: NorthSnowStations, window: Window
) -> WindowSnow:
    """Every station's daily record for the window, in one request.

    @raises IemFormatError: the download does not parse.
    """
    url = daily_url(stations.daily, stations.daily_network, window)
    return WindowSnow(window, parse_daily(get_bytes(url), url, stations.daily, window))


def store_windows(
    conn: psycopg.Connection, stations: NorthSnowStations, windows: Sequence[WindowSnow]
) -> None:
    """Replaces the stations' readings inside each window with these, in one transaction."""
    with conn.transaction(), conn.cursor() as cur:
        for snow in windows:
            window = snow.window
            cur.execute(
                "DELETE FROM public.north_snow_depth WHERE station = ANY(%s)"
                " AND observed_on BETWEEN %s AND %s",
                (list(stations.daily), window.first_day, window.target),
            )
            cur.executemany(
                "INSERT INTO public.north_snow_depth (station, observed_on, snow_depth_in)"
                " VALUES (%s, %s, %s)",
                [(o.station, o.observed_on, o.snow_depth_in) for o in snow.depths],
            )
