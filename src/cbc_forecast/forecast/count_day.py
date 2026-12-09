import math
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from statistics import fmean
from zoneinfo import ZoneInfo

from cbc_forecast.airport_weather.iem import DAYS_BEFORE
from cbc_forecast.forecast.nws import (
    HOUR,
    HourlyForecast,
    HourlyValues,
    ends_at,
    hours_on,
    local_day,
    local_midnight,
)

# The same rule as airport_weather_on: a day with fewer hours gets no low, high, or mean.
MIN_HOURS = 20
FREEZING_F = 32.0
# NWS stations read daily snow depth at 12Z (6 AM Central in winter), so the count day's
# depth is the depth as counters head out.
SNOW_DEPTH_READ_AT = time(12, tzinfo=UTC)


class CountDateNotAheadError(ValueError):
    def __init__(self, count_date: date, today: date) -> None:
        super().__init__(f"forecast: {count_date} is not after today ({today})")
        self.count_date = count_date
        self.today = today


class TooFarAheadError(ValueError):
    """The NWS forecast does not reach the end of the count day yet."""

    def __init__(self, count_date: date, first_run_day: date) -> None:
        super().__init__(
            f"forecast: the NWS forecast does not reach {count_date} yet;"
            f" run on or after {first_run_day}"
        )
        self.count_date = count_date
        self.first_run_day = first_run_day


class MissingHoursError(ValueError):
    """A day has too few hourly temperatures, observed or forecast, to summarize."""

    def __init__(self, what: str, day: date, hours: int) -> None:
        super().__init__(f"forecast: {what} for {day} has {hours} hours, needs {MIN_HOURS}")
        self.what = what
        self.day = day
        self.hours = hours


class ForecastGapError(ValueError):
    """An amount summed over a span is missing an hour, so the sum would come out short."""

    def __init__(self, what: str, hour: datetime) -> None:
        super().__init__(f"forecast: {what} has no value for the hour starting {hour}")
        self.what = what
        self.hour = hour


@dataclass(frozen=True)
class Observed:
    """Airport readings before the count: hourly °F by UTC hour start, and the latest snow
    depth in the daily climate record."""

    temperature_f: HourlyValues
    snow_depth_in: float
    snow_depth_on: date


@dataclass(frozen=True)
class CountDayWeather:
    low_f: float
    high_f: float
    mean_wind_mph: float
    precip_in: float
    snow_depth_in: float
    freezing_degree_days: float
    forecast_snowfall_in: float
    forecast_freezing_days: int


def check_reaches(forecast: HourlyForecast, count_date: date, today: date, zone: ZoneInfo) -> None:
    """@raises CountDateNotAheadError: the count is today or past.
    @raises TooFarAheadError: a layer the count day needs ends too soon; names the first day
        a forecast of the same length reaches it.
    """
    if count_date <= today:
        raise CountDateNotAheadError(count_date, today)
    day_end = local_midnight(count_date + timedelta(days=1), zone)
    needed = [
        (forecast.temperature_f, day_end),
        (forecast.wind_mph, day_end),
        (forecast.precip_in, day_end),
        (forecast.snowfall_in, _snow_depth_time(count_date)),
    ]
    shortfall = max(need - ends_at(values) for values, need in needed)
    if shortfall > timedelta(0):
        days_short = math.ceil(shortfall / timedelta(days=1))
        raise TooFarAheadError(count_date, today + timedelta(days=days_short))


def count_day_weather(
    forecast: HourlyForecast, observed: Observed, count_date: date, zone: ZoneInfo
) -> CountDayWeather:
    """Model weather inputs for the count, defined as airport_weather_on defines them.

    Snow depth is the latest observed depth plus the snowfall forecast from that reading, or
    from the forecast's first hour if later, to the count morning, with no settling or melt.

    @raises MissingHoursError: the count day, or one of the 14 days before, has too few hours.
    @raises ForecastGapError: an hour of precipitation or snowfall to be summed is missing.
    """
    temperatures = _full_day(forecast.temperature_f, count_date, zone, "forecast temperature")
    winds = _full_day(forecast.wind_mph, count_date, zone, "forecast wind")
    precip = _sum_over(
        forecast.precip_in,
        local_midnight(count_date, zone),
        local_midnight(count_date + timedelta(days=1), zone),
        "forecast precipitation",
    )
    snowfall = _sum_over(
        forecast.snowfall_in,
        max(_snow_depth_time(observed.snow_depth_on), min(forecast.snowfall_in)),
        _snow_depth_time(count_date),
        "forecast snowfall",
    )
    freezing, forecast_days = freezing_degree_days(
        observed.temperature_f, forecast.temperature_f, count_date, zone
    )
    return CountDayWeather(
        low_f=min(temperatures),
        high_f=max(temperatures),
        mean_wind_mph=fmean(winds),
        precip_in=precip,
        snow_depth_in=observed.snow_depth_in + snowfall,
        freezing_degree_days=freezing,
        forecast_snowfall_in=snowfall,
        forecast_freezing_days=forecast_days,
    )


def freezing_degree_days(
    observed: HourlyValues, forecast: HourlyValues, count_date: date, zone: ZoneInfo
) -> tuple[float, int]:
    """Freezing degree-days over the 14 days before the count, each day's mean from observed
    hours and forecast hours where none was observed.

    @returns: the degree-days and how many days used a forecast hour.
    @raises MissingHoursError: a day has too few hours.
    """
    merged = {**forecast, **observed}
    forecast_days = {local_day(hour, zone) for hour in forecast.keys() - observed.keys()}
    days = [count_date - timedelta(days=n) for n in range(DAYS_BEFORE, 0, -1)]
    means = [fmean(_full_day(merged, day, zone, "temperature")) for day in days]
    return (
        sum(max(0.0, FREEZING_F - mean) for mean in means),
        sum(day in forecast_days for day in days),
    )


def count_year(count_date: date) -> int:
    """A count from mid-December to early January belongs to the year it starts in."""
    return count_date.year if count_date.month > 6 else count_date.year - 1


def _full_day(values: HourlyValues, day: date, zone: ZoneInfo, what: str) -> list[float]:
    hours = hours_on(values, day, zone)
    if len(hours) < MIN_HOURS:
        raise MissingHoursError(what, day, len(hours))
    return hours


def _sum_over(values: HourlyValues, start: datetime, end: datetime, what: str) -> float:
    """@raises ForecastGapError: an hour from `start` up to `end` has no value."""
    hours = [start + n * HOUR for n in range((end - start) // HOUR)]
    missing = next((hour for hour in hours if hour not in values), None)
    if missing is not None:
        raise ForecastGapError(what, missing)
    return sum(values[hour] for hour in hours)


def _snow_depth_time(day: date) -> datetime:
    return datetime.combine(day, SNOW_DEPTH_READ_AT)
