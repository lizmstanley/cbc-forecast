from collections.abc import Callable, Sequence
from dataclasses import dataclass

import psycopg

from cbc_forecast.airport_weather.iem import DailyObservation, Window, daily_url, parse_daily

# Duluth Area and International Falls Area threaded records, and the Grand Rapids Forest Lab
# co-op station: each has snow depth on nearly every count-season day since 1965. Brainerd's
# records miss it in most seasons since 1998.
STATIONS = ("MNTDLH", "MN3303", "MNTINL")


@dataclass(frozen=True)
class WindowSnow:
    window: Window
    depths: tuple[DailyObservation, ...]


def fetch_window(get_bytes: Callable[[str], bytes], window: Window) -> WindowSnow:
    """Every station's daily record for the window, in one request.

    @raises IemFormatError: the download does not parse.
    """
    url = daily_url(STATIONS, window)
    return WindowSnow(window, parse_daily(get_bytes(url), url, STATIONS, window))


def store_windows(conn: psycopg.Connection, windows: Sequence[WindowSnow]) -> None:
    """Replaces everything stored inside each window with these readings, in one transaction."""
    with conn.transaction(), conn.cursor() as cur:
        for snow in windows:
            window = snow.window
            cur.execute(
                "DELETE FROM public.north_snow_depth WHERE station = ANY(%s)"
                " AND observed_on BETWEEN %s AND %s",
                (list(STATIONS), window.first_day, window.target),
            )
            cur.executemany(
                "INSERT INTO public.north_snow_depth (station, observed_on, snow_depth_in)"
                " VALUES (%s, %s, %s)",
                [(o.station, o.observed_on, o.snow_depth_in) for o in snow.depths],
            )
