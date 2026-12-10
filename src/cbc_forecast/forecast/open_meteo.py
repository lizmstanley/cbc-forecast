import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from urllib.parse import urlencode

from cbc_forecast.forecast.nws import HOUR, HourlyForecast
from cbc_forecast.pooled.stand_ins import HEAVY, LIGHT, NONE, Conditions

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
FORECAST_DAYS = 16
# A count-day run after midnight UTC still needs the hours from local midnight.
PAST_DAYS = 1
CREDIT = (
    "Longer-range forecast: weather data by Open-Meteo.com (https://open-meteo.com),"
    " CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)"
)


class OpenMeteoFormatError(ValueError):
    """An Open-Meteo response no longer has the structure the parser expects."""

    def __init__(self, url: str, detail: str) -> None:
        super().__init__(f"Open-Meteo response {url}: {detail}")
        self.url = url
        self.detail = detail


@dataclass(frozen=True)
class Variable:
    """One hourly variable: its key and the unit the request asks for.

    @param is_amount: the value is the sum over the hour before its time, so it is keyed by
        that hour's start; other values are instants at their time.
    """

    key: str
    unit: str
    is_amount: bool


TEMPERATURE = Variable("temperature_2m", "°F", is_amount=False)
WIND_SPEED = Variable("wind_speed_10m", "mp/h", is_amount=False)
PRECIPITATION = Variable("precipitation", "inch", is_amount=True)
SNOWFALL = Variable("snowfall", "inch", is_amount=True)
CLOUD_COVER = Variable("cloud_cover", "%", is_amount=False)
WIND_DIRECTION = Variable("wind_direction_10m", "°", is_amount=False)
WEATHER_CODE = "weather_code"
# WMO weather codes: fog, then drizzle, rain, and showers, then snow, each with its level.
FOG_CODES = frozenset({45, 48})
RAIN_CODES = {
    **{51: LIGHT, 53: HEAVY, 55: HEAVY, 56: LIGHT, 57: HEAVY},
    **{61: LIGHT, 63: HEAVY, 65: HEAVY, 66: LIGHT, 67: HEAVY},
    **{80: LIGHT, 81: HEAVY, 82: HEAVY, 95: HEAVY, 96: HEAVY, 99: HEAVY},
}
SNOW_CODES = {71: LIGHT, 73: HEAVY, 75: HEAVY, 77: LIGHT, 85: LIGHT, 86: HEAVY}


def fetch_hourly_forecast(
    get_bytes: Callable[[str], bytes], lat: float, lon: float
) -> HourlyForecast:
    """The hourly forecast for the point, from the day before today through 16 days, in one
    request.

    @raises OpenMeteoFormatError: the response does not parse.
    """
    url = forecast_url(lat, lon)
    return parse_forecast(get_bytes(url), url)


def forecast_url(lat: float, lon: float) -> str:
    query = {
        "latitude": f"{lat:.4f}",
        "longitude": f"{lon:.4f}",
        "hourly": ",".join(
            (
                *(
                    v.key
                    for v in (
                        TEMPERATURE,
                        WIND_SPEED,
                        PRECIPITATION,
                        SNOWFALL,
                        CLOUD_COVER,
                        WIND_DIRECTION,
                    )
                ),
                WEATHER_CODE,
            )
        ),
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "mph",
        "precipitation_unit": "inch",
        "timezone": "GMT",
        "forecast_days": FORECAST_DAYS,
        "past_days": PAST_DAYS,
    }
    return f"{OPEN_METEO_URL}?{urlencode(query)}"


def parse_forecast(body: bytes, url: str) -> HourlyForecast:
    """@raises OpenMeteoFormatError: a variable is missing, in another unit, or has an
    unreadable time, or the times are not UTC."""
    document = _document(body, url)
    if document.get("utc_offset_seconds") != 0:
        raise OpenMeteoFormatError(url, "times are not UTC")
    hourly = document.get("hourly")
    units = document.get("hourly_units")
    if not isinstance(hourly, dict) or not isinstance(units, dict):
        raise OpenMeteoFormatError(url, "no hourly values or units")
    times = [_hour(text, url) for text in _list(hourly, "time", url)]
    return HourlyForecast(
        temperature_f=_values(hourly, units, times, TEMPERATURE, url),
        wind_mph=_values(hourly, units, times, WIND_SPEED, url),
        precip_in=_values(hourly, units, times, PRECIPITATION, url),
        snowfall_in=_values(hourly, units, times, SNOWFALL, url),
        conditions=_conditions(hourly, times),
        sky_cover=_pooled_only(hourly, units, times, CLOUD_COVER, url),
        wind_direction_deg=_pooled_only(hourly, units, times, WIND_DIRECTION, url),
    )


def _pooled_only(
    hourly: Mapping[str, object],
    units: Mapping[str, object],
    times: list[datetime],
    variable: Variable,
    url: str,
) -> dict[datetime, float]:
    """A variable only the pooled forecast reads, so one that is missing or doesn't parse
    leaves its hours out instead of stopping the forecast."""
    try:
        return _values(hourly, units, times, variable, url)
    except OpenMeteoFormatError:
        return {}


def _conditions(hourly: Mapping[str, object], times: list[datetime]) -> dict[datetime, Conditions]:
    """Each hour's conditions from its weather code. Only the pooled forecast reads them, so
    missing or unreadable codes leave their hours out instead of stopping the forecast."""
    codes = hourly.get(WEATHER_CODE)
    if not isinstance(codes, list) or len(codes) != len(times):
        return {}
    return {
        time: Conditions(SNOW_CODES.get(code, NONE), RAIN_CODES.get(code, NONE), code in FOG_CODES)
        for time, code in zip(times, codes, strict=True)
        if isinstance(code, int) and not isinstance(code, bool)
    }


def _document(body: bytes, url: str) -> Mapping[str, object]:
    try:
        document = json.loads(body)
    except ValueError as err:
        raise OpenMeteoFormatError(url, "not JSON") from err
    if not isinstance(document, dict):
        raise OpenMeteoFormatError(url, "not a JSON object")
    return document


def _list(hourly: Mapping[str, object], key: str, url: str) -> list[object]:
    values = hourly.get(key)
    if not isinstance(values, list):
        raise OpenMeteoFormatError(url, f"no {key} values")
    return values


def _hour(text: object, url: str) -> datetime:
    try:
        moment = datetime.fromisoformat(str(text))
    except ValueError as err:
        raise OpenMeteoFormatError(url, f"unreadable time {text!r}") from err
    if moment.tzinfo is not None or moment.minute or moment.second:
        raise OpenMeteoFormatError(url, f"time {text!r} is not a whole UTC hour")
    return moment.replace(tzinfo=UTC)


def _values(
    hourly: Mapping[str, object],
    units: Mapping[str, object],
    times: list[datetime],
    variable: Variable,
    url: str,
) -> dict[datetime, float]:
    if units.get(variable.key) != variable.unit:
        raise OpenMeteoFormatError(
            url, f"{variable.key} in {units.get(variable.key)!r}, expected {variable.unit}"
        )
    values = _list(hourly, variable.key, url)
    if len(values) != len(times):
        raise OpenMeteoFormatError(
            url, f"{variable.key} has {len(values)} values for {len(times)} times"
        )
    shift = HOUR if variable.is_amount else timedelta(0)
    by_hour = {
        time - shift: _number(value, variable.key, url)
        for time, value in zip(times, values, strict=True)
        if value is not None
    }
    if not by_hour:
        raise OpenMeteoFormatError(url, f"no {variable.key} values")
    return by_hour


def _number(value: object, key: str, url: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise OpenMeteoFormatError(url, f"{key} value {value!r} is not a number")
    return float(value)
