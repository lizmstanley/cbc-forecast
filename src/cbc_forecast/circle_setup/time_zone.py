import json
from urllib.parse import urlencode
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from cbc_forecast.forecast.open_meteo import OPEN_METEO_URL, OpenMeteoFormatError
from cbc_forecast.land_cover.load import LatLon


def time_zone_url(center: LatLon) -> str:
    query = urlencode(
        [
            ("latitude", f"{center.lat:.4f}"),
            ("longitude", f"{center.lon:.4f}"),
            ("timezone", "auto"),
            ("forecast_days", 1),
        ]
    )
    return f"{OPEN_METEO_URL}?{query}"


def parse_time_zone(body: bytes, url: str) -> ZoneInfo:
    """The IANA time zone Open-Meteo gives for the point.

    @raises OpenMeteoFormatError: no time zone, or one this system doesn't know.
    """
    try:
        name = json.loads(body)["timezone"]
        return ZoneInfo(name)
    except (ValueError, KeyError, TypeError, ZoneInfoNotFoundError) as err:
        raise OpenMeteoFormatError(url, f"no known time zone: {err}") from err
