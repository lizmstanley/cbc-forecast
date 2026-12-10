import math
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from enum import StrEnum
from statistics import fmean
from zoneinfo import ZoneInfo

from cbc_forecast.airport_weather.detail import COUNT_HOURS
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
from cbc_forecast.pooled.stand_ins import Hour, count_day_stand_ins, percent_sky

# The same rule as airport_weather_on: a day with fewer hours gets no low, high, or mean.
MIN_HOURS = 20
FREEZING_F = 32.0
# Layers read only over the count hours: each comes whole from one forecast.
COUNT_HOUR_LAYERS = ("conditions", "sky_cover", "wind_direction_deg")
# NWS stations read daily snow depth at 12Z (6 AM Central in winter), so the count day's
# depth is the depth as counters head out.
SNOW_DEPTH_READ_AT = time(12, tzinfo=UTC)


class CountDatePastError(ValueError):
    def __init__(self, count_date: date, today: date) -> None:
        super().__init__(f"forecast: {count_date} is before today ({today})")
        self.count_date = count_date
        self.today = today


class TooFarAheadError(ValueError):
    """The weather forecast does not reach the end of the count day yet."""

    def __init__(self, count_date: date, first_run_day: date) -> None:
        super().__init__(
            f"forecast: the weather forecast does not reach {count_date} yet;"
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


class Provider(StrEnum):
    NWS = "NWS"
    OPEN_METEO = "Open-Meteo"


@dataclass(frozen=True)
class Observed:
    """Airport readings: hourly °F and mph by UTC hour start, from the 14 days before the count
    through any count-day hours already reported, and the latest snow depth in the daily
    climate record before count day."""

    temperature_f: HourlyValues
    wind_mph: HourlyValues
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
    observed_freezing_days: int
    forecast_from: Mapping[str, tuple[Provider, ...]]
    """Each weather input's forecast providers, by input name, NWS first."""
    observed_inputs: frozenset[str] = frozenset()
    """The count-day inputs that took observed hours of count day."""


def check_not_past(count_date: date, today: date) -> None:
    """@raises CountDatePastError: the count was before today."""
    if count_date < today:
        raise CountDatePastError(count_date, today)


def check_reaches(forecast: HourlyForecast, count_date: date, today: date, zone: ZoneInfo) -> None:
    """@raises CountDatePastError: the count was before today.
    @raises TooFarAheadError: a layer the count day needs ends too soon; names the first day
        a forecast of the same length reaches it.
    """
    check_not_past(count_date, today)
    shortfall = _shortfall(forecast, count_date, zone)
    if shortfall > timedelta(0):
        days_short = math.ceil(shortfall / timedelta(days=1))
        raise TooFarAheadError(count_date, today + timedelta(days=days_short))


def reaches(forecast: HourlyForecast, count_date: date, zone: ZoneInfo) -> bool:
    """Whether every layer runs to the end of what the count needs."""
    return _shortfall(forecast, count_date, zone) <= timedelta(0)


def falls_short(
    forecast: HourlyForecast, observed: Observed, count_date: date, zone: ZoneInfo
) -> bool:
    """Whether a layer misses an hour the count needs from the forecast."""
    return any(
        _first_missing(forecast_values, needed) is not None
        for forecast_values, needed in _needs(forecast, observed, count_date, zone).values()
    )


def extend(
    nws: HourlyForecast,
    long_range: HourlyForecast,
    observed: Observed,
    count_date: date,
    zone: ZoneInfo,
) -> HourlyForecast:
    """NWS hours, then long-range hours in each layer the NWS forecast misses an hour the count
    needs from the forecast: the count-day hours after the last observed one, and the snowfall
    hours to the count morning.

    A layer NWS misses a count-day hour of takes the whole count day from the long-range
    forecast, so no count-day value mixes two forecasts.
    """
    count_day_start = local_midnight(count_date, zone)
    snow_time = _snow_depth_time(count_date)
    needs = _needs(nws, observed, count_date, zone)
    temperature, temperature_from = _extend_layer(
        needs["temperature_f"], long_range.temperature_f, count_day_start
    )
    wind, wind_from = _extend_layer(needs["wind_mph"], long_range.wind_mph, count_day_start)
    precip, precip_from = _extend_layer(needs["precip_in"], long_range.precip_in, count_day_start)
    snowfall, snowfall_from = _extend_layer(needs["snowfall_in"], long_range.snowfall_in, snow_time)
    count_hours = _count_hours(count_date, zone)
    sources = {
        name: nws if all(hour in getattr(nws, name) for hour in count_hours) else long_range
        for name in COUNT_HOUR_LAYERS
    }
    starts = {
        "temperature_f": temperature_from,
        "wind_mph": wind_from,
        "precip_in": precip_from,
        "snowfall_in": snowfall_from,
    } | {name: count_hours[0] for name, source in sources.items() if source is long_range}
    return HourlyForecast(
        temperature_f=temperature,
        wind_mph=wind,
        precip_in=precip,
        snowfall_in=snowfall,
        conditions=sources["conditions"].conditions,
        sky_cover=sources["sky_cover"].sky_cover,
        wind_direction_deg=sources["wind_direction_deg"].wind_direction_deg,
        long_range_from={name: start for name, start in starts.items() if start is not None},
    )


def forecast_stand_ins(
    forecast: HourlyForecast,
    observed: Observed,
    weather: CountDayWeather,
    zone: ZoneInfo,
    count_date: date,
) -> dict[str, float]:
    """The count's weather as the pooled fit reads it, from `count_day_stand_ins`: observed
    count-day hours where there are any, forecast hours for the rest, and the forecast's
    conditions, sky cover, and wind direction. A term with too few hours is absent.

    An observed hour takes no forecast direction, so each hour's speed and direction
    come from one source.
    """
    temperatures = {**forecast.temperature_f, **observed.temperature_f}
    winds = {**forecast.wind_mph, **observed.wind_mph}
    skies = {hour: percent_sky(percent) for hour, percent in forecast.sky_cover.items()}
    every_hour = temperatures.keys() | winds.keys() | forecast.conditions.keys() | skies.keys()
    hours = [
        Hour(
            hour,
            temperatures.get(hour),
            winds.get(hour),
            forecast.conditions.get(hour),
            skies.get(hour),
            None if hour in observed.wind_mph else forecast.wind_direction_deg.get(hour),
        )
        for hour in sorted(every_hour)
        if local_day(hour, zone) == count_date
    ]
    return count_day_stand_ins(hours, count_date, zone, weather.snow_depth_in)


def conditions_from(forecast: HourlyForecast) -> tuple[Provider, ...]:
    """The forecasts the count's conditions, sky cover, and wind direction came from, NWS
    first."""
    is_long_range = [name in forecast.long_range_from for name in COUNT_HOUR_LAYERS]
    return tuple(
        provider
        for provider, is_used in (
            (Provider.NWS, not all(is_long_range)),
            (Provider.OPEN_METEO, any(is_long_range)),
        )
        if is_used
    )


def count_day_weather(
    forecast: HourlyForecast, observed: Observed, count_date: date, zone: ZoneInfo
) -> CountDayWeather:
    """Model weather inputs for the count, defined as airport_weather_on defines them.

    Count-day temperature and wind take observed hours where there are any, and forecast hours
    for the rest. Snow depth is the latest observed depth plus the snowfall forecast from that
    reading, or from the forecast's first hour if later, to the count morning, with no settling
    or melt.

    @raises MissingHoursError: the count day, or one of the 14 days before, has too few hours.
    @raises ForecastGapError: an hour of precipitation or snowfall to be summed is missing.
    """
    temperatures = _full_day(
        {**forecast.temperature_f, **observed.temperature_f}, count_date, zone, "temperature"
    )
    winds = _full_day({**forecast.wind_mph, **observed.wind_mph}, count_date, zone, "wind")
    precip = _sum_over(
        forecast.precip_in,
        local_midnight(count_date, zone),
        local_midnight(count_date + timedelta(days=1), zone),
        "forecast precipitation",
    )
    snowfall_start = max(_snow_depth_time(observed.snow_depth_on), min(forecast.snowfall_in))
    snowfall = _sum_over(
        forecast.snowfall_in, snowfall_start, _snow_depth_time(count_date), "forecast snowfall"
    )
    freezing, forecast_days = freezing_degree_days(
        observed.temperature_f, forecast.temperature_f, count_date, zone
    )
    first_day = count_date - timedelta(days=DAYS_BEFORE)
    observed_days = {
        local_day(hour, zone)
        for hour in observed.temperature_f
        if first_day <= local_day(hour, zone) < count_date
    }
    starts = forecast.long_range_from
    count_day_temperatures = _providers(
        _forecast_hours_on(forecast.temperature_f, observed.temperature_f, count_date, zone),
        starts.get("temperature_f"),
    )
    observed_temperature = _day_hours(observed.temperature_f, count_date, zone)
    observed_wind = _day_hours(observed.wind_mph, count_date, zone)
    return CountDayWeather(
        low_f=min(temperatures),
        high_f=max(temperatures),
        mean_wind_mph=fmean(winds),
        precip_in=precip,
        snow_depth_in=observed.snow_depth_in + snowfall,
        freezing_degree_days=freezing,
        forecast_snowfall_in=snowfall,
        forecast_freezing_days=forecast_days,
        observed_freezing_days=len(observed_days),
        forecast_from={
            "low_f": count_day_temperatures,
            "high_f": count_day_temperatures,
            "mean_wind_mph": _providers(
                _forecast_hours_on(forecast.wind_mph, observed.wind_mph, count_date, zone),
                starts.get("wind_mph"),
            ),
            "precip_in": _providers(
                _span(
                    local_midnight(count_date, zone),
                    local_midnight(count_date + timedelta(days=1), zone),
                ),
                starts.get("precip_in"),
            ),
            "snow_depth_in": _providers(
                _span(snowfall_start, _snow_depth_time(count_date)), starts.get("snowfall_in")
            ),
            "freezing_degree_days": _providers(
                [
                    hour
                    for hour in forecast.temperature_f.keys() - observed.temperature_f.keys()
                    if first_day <= local_day(hour, zone) < count_date
                ],
                starts.get("temperature_f"),
            ),
        },
        observed_inputs=frozenset(
            name
            for name, hours in (
                ("low_f", observed_temperature),
                ("high_f", observed_temperature),
                ("mean_wind_mph", observed_wind),
            )
            if hours
        ),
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


def daily_mean_temperatures(
    forecast: HourlyForecast, observed: Observed, days: Iterable[date], zone: ZoneInfo
) -> dict[date, float]:
    """Each day's mean of its high and low, from observed hours and forecast hours where none
    was observed; a day with fewer than `MIN_HOURS` hours is absent."""
    merged = {**forecast.temperature_f, **observed.temperature_f}
    means = {}
    for day in days:
        hours = hours_on(merged, day, zone)
        if len(hours) >= MIN_HOURS:
            means[day] = (min(hours) + max(hours)) / 2
    return means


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
    hours = _span(start, end)
    missing = next((hour for hour in hours if hour not in values), None)
    if missing is not None:
        raise ForecastGapError(what, missing)
    return sum(values[hour] for hour in hours)


def _span(start: datetime, end: datetime) -> list[datetime]:
    """The hour starts from `start` up to `end`."""
    return [start + n * HOUR for n in range((end - start) // HOUR)]


def _day_hours(values: HourlyValues, day: date, zone: ZoneInfo) -> list[datetime]:
    return [hour for hour in values if local_day(hour, zone) == day]


def _forecast_hours_on(
    forecast: HourlyValues, observed: HourlyValues, day: date, zone: ZoneInfo
) -> list[datetime]:
    """The day's hours taken from the forecast: those with no observed value."""
    return [hour for hour in _day_hours(forecast, day, zone) if hour not in observed]


def _providers(
    hours: Collection[datetime], long_range_from: datetime | None
) -> tuple[Provider, ...]:
    """The forecasts the hours came from: NWS before `long_range_from`, the long-range forecast
    from it on."""
    is_nws = [long_range_from is None or hour < long_range_from for hour in hours]
    used = {Provider.NWS: any(is_nws), Provider.OPEN_METEO: not all(is_nws)}
    return tuple(provider for provider, is_used in used.items() if is_used)


def _shortfall(forecast: HourlyForecast, count_date: date, zone: ZoneInfo) -> timedelta:
    day_end = local_midnight(count_date + timedelta(days=1), zone)
    needed = [
        (forecast.temperature_f, day_end),
        (forecast.wind_mph, day_end),
        (forecast.precip_in, day_end),
        (forecast.snowfall_in, _snow_depth_time(count_date)),
    ]
    return max(need - ends_at(values) for values, need in needed)


def _needs(
    forecast: HourlyForecast, observed: Observed, count_date: date, zone: ZoneInfo
) -> dict[str, tuple[HourlyValues, list[datetime]]]:
    """Each layer, by field name, with the hours the count needs from the forecast."""
    day_start = local_midnight(count_date, zone)
    day_end = local_midnight(count_date + timedelta(days=1), zone)
    snow_time = _snow_depth_time(count_date)
    return {
        "temperature_f": (
            forecast.temperature_f,
            _span(_observed_until(observed.temperature_f, day_start, day_end), day_end),
        ),
        "wind_mph": (
            forecast.wind_mph,
            _span(_observed_until(observed.wind_mph, day_start, day_end), day_end),
        ),
        "precip_in": (forecast.precip_in, _span(day_start, day_end)),
        "snowfall_in": (forecast.snowfall_in, _span(min(forecast.snowfall_in), snow_time)),
    }


def _observed_until(observed: HourlyValues, day_start: datetime, day_end: datetime) -> datetime:
    """The end of the day's last observed hour, or the day's start when none was observed."""
    return max((hour + HOUR for hour in observed if day_start <= hour < day_end), default=day_start)


def _first_missing(values: HourlyValues, needed: list[datetime]) -> datetime | None:
    return next((hour for hour in needed if hour not in values), None)


def _extend_layer(
    need: tuple[HourlyValues, list[datetime]], long_range: HourlyValues, latest_switch: datetime
) -> tuple[HourlyValues, datetime | None]:
    """The layer and the first hour taken from `long_range`, None when NWS has every needed
    hour. The switch comes at the first needed hour NWS misses or where NWS ends, or at
    `latest_switch` if that is earlier."""
    nws, needed = need
    missing = _first_missing(nws, needed)
    if missing is None:
        return nws, None
    switch = min(missing, ends_at(nws), latest_switch)
    return {
        **{hour: value for hour, value in nws.items() if hour < switch},
        **{hour: value for hour, value in long_range.items() if hour >= switch},
    }, switch


def _count_hours(day: date, zone: ZoneInfo) -> list[datetime]:
    start, end = (datetime.combine(day, t, tzinfo=zone).astimezone(UTC) for t in COUNT_HOURS)
    return _span(start, end)


def _snow_depth_time(day: date) -> datetime:
    return datetime.combine(day, SNOW_DEPTH_READ_AT)
