from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import pytest
from conftest import CENTRAL

from cbc_forecast.forecast.count_day import (
    CountDatePastError,
    ForecastGapError,
    MissingHoursError,
    Observed,
    Provider,
    TooFarAheadError,
    check_reaches,
    conditions_from,
    count_day_weather,
    count_year,
    extend,
    falls_short,
    forecast_stand_ins,
    freezing_degree_days,
)
from cbc_forecast.forecast.nws import HourlyForecast
from cbc_forecast.pooled.stand_ins import CLEAR, HEAVY, LIGHT, NONE, Conditions

HOUR = timedelta(hours=1)
COUNT_DATE = date(2026, 12, 19)
TODAY = date(2026, 12, 14)
# Midnight Central, which is 06Z in December.
COUNT_DAY_START = datetime(2026, 12, 19, 6, tzinfo=UTC)
# 7 AM Central, the first count hour.
COUNT_HOURS_START = datetime(2026, 12, 19, 13, tzinfo=UTC)
FORECAST_START = datetime(2026, 12, 14, 18, tzinfo=UTC)


def _hours(start: datetime, end: datetime, value: float) -> dict[datetime, float]:
    count = (end - start) // HOUR
    return {start + i * HOUR: value for i in range(count)}


def _forecast(end: datetime, temperature_f: float = 23.0) -> HourlyForecast:
    return HourlyForecast(
        temperature_f=_hours(FORECAST_START, end, temperature_f),
        wind_mph=_hours(FORECAST_START, end, 10.0),
        precip_in=_hours(FORECAST_START, end, 0.0),
        snowfall_in=_hours(FORECAST_START, end, 0.0),
    )


def test_a_forecast_through_the_end_of_the_count_day_reaches_it() -> None:
    check_reaches(_forecast(COUNT_DAY_START + 24 * HOUR), COUNT_DATE, TODAY, CENTRAL)


def test_a_forecast_short_of_the_count_day_names_the_first_day_it_will_reach() -> None:
    # Ends 7 hours short of the count day's end, so tomorrow's forecast reaches it.
    short = _forecast(COUNT_DAY_START + 17 * HOUR)

    with pytest.raises(TooFarAheadError, match="run on or after 2026-12-15") as caught:
        check_reaches(short, COUNT_DATE, TODAY, CENTRAL)

    assert caught.value.first_run_day == date(2026, 12, 15)


def test_a_count_five_days_past_the_forecast_waits_five_days() -> None:
    with pytest.raises(TooFarAheadError) as caught:
        check_reaches(_forecast(COUNT_DAY_START + 24 * HOUR), date(2026, 12, 24), TODAY, CENTRAL)

    assert caught.value.first_run_day == date(2026, 12, 19)


def test_snowfall_only_needs_to_reach_the_count_morning() -> None:
    forecast = _forecast(COUNT_DAY_START + 24 * HOUR)
    # 6 AM Central on count day.
    morning = COUNT_DAY_START + 6 * HOUR
    shorter = HourlyForecast(
        forecast.temperature_f,
        forecast.wind_mph,
        forecast.precip_in,
        _hours(FORECAST_START, morning, 0.0),
    )

    check_reaches(shorter, COUNT_DATE, TODAY, CENTRAL)
    with pytest.raises(TooFarAheadError):
        check_reaches(
            HourlyForecast(
                forecast.temperature_f,
                forecast.wind_mph,
                forecast.precip_in,
                _hours(FORECAST_START, morning - HOUR, 0.0),
            ),
            COUNT_DATE,
            TODAY,
            CENTRAL,
        )


def test_a_count_before_today_is_not_forecast() -> None:
    with pytest.raises(CountDatePastError, match="2026-12-13 is before today"):
        check_reaches(
            _forecast(COUNT_DAY_START + 24 * HOUR), TODAY - timedelta(days=1), TODAY, CENTRAL
        )


def test_a_count_today_is_forecast() -> None:
    check_reaches(_forecast(COUNT_DAY_START + 24 * HOUR), COUNT_DATE, COUNT_DATE, CENTRAL)


def test_freezing_days_mix_observed_hours_with_forecast_hours_where_none_were_observed() -> None:
    # Observed 20 °F from local midnight 14 days before through noon Central today; the
    # forecast, 23 °F, starts at noon Central today and overlaps one observed hour at 26 °F.
    observed = _hours(datetime(2026, 12, 5, 6, tzinfo=UTC), FORECAST_START, 20.0)
    observed[FORECAST_START] = 26.0
    forecast = _hours(FORECAST_START, COUNT_DAY_START, 23.0)

    degree_days, forecast_days = freezing_degree_days(observed, forecast, COUNT_DATE, CENTRAL)

    # 9 observed days at 12 each; today is 12 hours at 20, one at 26, and 11 at 23;
    # 4 forecast days at 9 each.
    today = 32 - (12 * 20 + 26 + 11 * 23) / 24
    assert degree_days == pytest.approx(9 * 12 + today + 4 * 9)
    assert forecast_days == 5


def test_a_warm_day_adds_no_freezing_degree_days() -> None:
    hours = _hours(datetime(2026, 12, 5, 6, tzinfo=UTC), COUNT_DAY_START, 40.0)

    assert freezing_degree_days(hours, {}, COUNT_DATE, CENTRAL) == (0.0, 0)


def test_a_day_before_the_count_with_too_few_hours_stops_the_forecast() -> None:
    hours = _hours(datetime(2026, 12, 5, 6, tzinfo=UTC), COUNT_DAY_START, 20.0)
    gap_start = datetime(2026, 12, 10, 6, tzinfo=UTC)
    for hour in _hours(gap_start, gap_start + 5 * HOUR, 0.0):
        del hours[hour]

    with pytest.raises(MissingHoursError) as caught:
        freezing_degree_days(hours, {}, COUNT_DATE, CENTRAL)

    assert (caught.value.day, caught.value.hours) == (date(2026, 12, 10), 19)


def test_count_day_weather_comes_from_the_count_day_hours() -> None:
    end = COUNT_DAY_START + 24 * HOUR
    temperatures = _hours(FORECAST_START, end, 23.0)
    temperatures.update(_hours(COUNT_DAY_START + 6 * HOUR, end, 32.0))
    precip = _hours(FORECAST_START, end, 0.0)
    precip.update(_hours(COUNT_DAY_START, end, 0.5 / 24))
    snowfall = _hours(FORECAST_START, end, 0.0)
    # 2 inches the day before, counted; 1 inch on the count day after 6 AM, not counted.
    snowfall.update(_hours(datetime(2026, 12, 18, 12, tzinfo=UTC), COUNT_DAY_START, 2 / 18))
    snowfall.update(_hours(COUNT_DAY_START + 6 * HOUR, COUNT_DAY_START + 12 * HOUR, 1 / 6))
    forecast = HourlyForecast(temperatures, _hours(FORECAST_START, end, 10.0), precip, snowfall)
    observed = Observed(
        _hours(datetime(2026, 12, 5, 6, tzinfo=UTC), FORECAST_START, 20.0),
        wind_mph={},
        snow_depth_in=3.0,
        snow_depth_on=date(2026, 12, 13),
    )

    weather = count_day_weather(forecast, observed, COUNT_DATE, CENTRAL)

    assert (weather.low_f, weather.high_f) == (23.0, 32.0)
    assert weather.mean_wind_mph == pytest.approx(10.0)
    assert weather.precip_in == pytest.approx(0.5)
    assert weather.forecast_snowfall_in == pytest.approx(2.0)
    assert weather.snow_depth_in == pytest.approx(5.0)
    assert weather.forecast_freezing_days == 5
    assert weather.forecast_from == {
        "low_f": (Provider.NWS,),
        "high_f": (Provider.NWS,),
        "mean_wind_mph": (Provider.NWS,),
        "precip_in": (Provider.NWS,),
        "snow_depth_in": (Provider.NWS,),
        "freezing_degree_days": (Provider.NWS,),
    }


def _long_range() -> HourlyForecast:
    """10 °F, 5 mph, a hundredth of an inch of rain and a tenth of an inch of snow each hour."""
    start = datetime(2026, 12, 14, tzinfo=UTC)
    end = datetime(2026, 12, 24, tzinfo=UTC)
    return HourlyForecast(
        temperature_f=_hours(start, end, 10.0),
        wind_mph=_hours(start, end, 5.0),
        precip_in=_hours(start, end, 0.01),
        snowfall_in=_hours(start, end, 0.1),
    )


def test_an_nws_forecast_that_reaches_the_count_needs_no_long_range_forecast() -> None:
    assert not falls_short(_forecast(COUNT_DAY_START + 24 * HOUR), _observed(), COUNT_DATE, CENTRAL)
    assert falls_short(_forecast(COUNT_DAY_START + 23 * HOUR), _observed(), COUNT_DATE, CENTRAL)


def test_only_the_layers_nws_ends_short_take_long_range_hours() -> None:
    full = _forecast(COUNT_DAY_START + 24 * HOUR)
    snow_ends = COUNT_DAY_START + 3 * HOUR
    nws = replace(full, snowfall_in=_hours(FORECAST_START, snow_ends, 0.0))

    extended = extend(nws, _long_range(), _observed(), COUNT_DATE, CENTRAL)

    # The NWS fixture has no weather, sky, or wind direction layer, so the count hours' conditions
    # and sky come from Open-Meteo.
    assert extended.long_range_from == {
        "snowfall_in": snow_ends,
        "conditions": COUNT_HOURS_START,
        "sky_cover": COUNT_HOURS_START,
        "wind_direction_deg": COUNT_HOURS_START,
    }
    assert extended.temperature_f == full.temperature_f
    assert extended.snowfall_in[snow_ends - HOUR] == 0.0
    assert extended.snowfall_in[snow_ends] == 0.1


def test_a_count_day_nws_ends_inside_comes_wholly_from_the_long_range_forecast() -> None:
    nws = _forecast(COUNT_DAY_START + 12 * HOUR)

    extended = extend(nws, _long_range(), _observed(), COUNT_DATE, CENTRAL)
    check_reaches(extended, COUNT_DATE, TODAY, CENTRAL)
    weather = count_day_weather(extended, _observed(), COUNT_DATE, CENTRAL)

    assert (weather.low_f, weather.high_f, weather.mean_wind_mph) == (10.0, 10.0, 5.0)
    assert weather.precip_in == pytest.approx(0.24)
    # NWS snowfall reaches the count morning, and the days before are NWS and observed.
    assert weather.snow_depth_in == pytest.approx(3.0)
    assert weather.freezing_degree_days == pytest.approx(9 * 12 + (32 - 21.5) + 4 * 9)
    assert weather.forecast_from == {
        "low_f": (Provider.OPEN_METEO,),
        "high_f": (Provider.OPEN_METEO,),
        "mean_wind_mph": (Provider.OPEN_METEO,),
        "precip_in": (Provider.OPEN_METEO,),
        "snow_depth_in": (Provider.NWS,),
        "freezing_degree_days": (Provider.NWS,),
    }


def test_days_past_the_nws_forecast_take_long_range_hours() -> None:
    nws = _forecast(COUNT_DAY_START - 48 * HOUR)

    extended = extend(nws, _long_range(), _observed(), COUNT_DATE, CENTRAL)
    weather = count_day_weather(extended, _observed(), COUNT_DATE, CENTRAL)

    # Observed 20 °F through noon Dec 14, NWS 23 °F to midnight Dec 17, then 10 °F.
    assert weather.freezing_degree_days == pytest.approx(9 * 12 + (32 - 21.5) + 2 * 9 + 2 * 22)
    assert (weather.forecast_freezing_days, weather.observed_freezing_days) == (5, 10)
    # A tenth of an inch an hour from midnight Dec 17 to 6 AM on count day.
    assert weather.forecast_snowfall_in == pytest.approx(5.4)
    assert weather.forecast_from["freezing_degree_days"] == (Provider.NWS, Provider.OPEN_METEO)
    assert weather.forecast_from["snow_depth_in"] == (Provider.NWS, Provider.OPEN_METEO)
    assert weather.forecast_from["low_f"] == (Provider.OPEN_METEO,)


def test_a_count_past_the_long_range_forecast_names_the_first_day_it_will_reach() -> None:
    extended = extend(
        _forecast(FORECAST_START + HOUR), _long_range(), _observed(), date(2026, 12, 24), CENTRAL
    )

    with pytest.raises(TooFarAheadError) as caught:
        check_reaches(extended, date(2026, 12, 24), TODAY, CENTRAL)

    # The long-range forecast ends at midnight UTC Dec 24, 30 hours before the count day ends.
    assert caught.value.first_run_day == date(2026, 12, 16)


def test_snowfall_before_the_observed_depth_was_read_is_not_added_again() -> None:
    end = COUNT_DAY_START + 24 * HOUR
    snowfall = _hours(FORECAST_START, end, 0.0)
    snowfall.update(_hours(FORECAST_START, FORECAST_START + 6 * HOUR, 1 / 6))
    forecast = HourlyForecast(
        _hours(FORECAST_START, end, 23.0),
        _hours(FORECAST_START, end, 10.0),
        _hours(FORECAST_START, end, 0.0),
        snowfall,
    )
    # Read at 6 AM Central on Dec 15, after the forecast's first six hours of snow.
    observed = Observed(
        _hours(datetime(2026, 12, 5, 6, tzinfo=UTC), FORECAST_START, 20.0),
        wind_mph={},
        snow_depth_in=4.0,
        snow_depth_on=date(2026, 12, 15),
    )

    assert count_day_weather(
        forecast, observed, COUNT_DATE, CENTRAL
    ).snow_depth_in == pytest.approx(4.0)


def _observed() -> Observed:
    return Observed(
        _hours(datetime(2026, 12, 5, 6, tzinfo=UTC), FORECAST_START, 20.0),
        wind_mph={},
        snow_depth_in=3.0,
        snow_depth_on=date(2026, 12, 13),
    )


def test_a_missing_precipitation_hour_on_count_day_stops_the_forecast() -> None:
    full = _forecast(COUNT_DAY_START + 24 * HOUR)
    gap = COUNT_DAY_START + 7 * HOUR
    forecast = replace(full, precip_in={h: v for h, v in full.precip_in.items() if h != gap})

    with pytest.raises(ForecastGapError, match="precipitation") as caught:
        count_day_weather(forecast, _observed(), COUNT_DATE, CENTRAL)

    assert caught.value.hour == gap


def test_a_missing_snowfall_hour_before_the_count_morning_stops_the_forecast() -> None:
    full = _forecast(COUNT_DAY_START + 24 * HOUR)
    gap = datetime(2026, 12, 17, 3, tzinfo=UTC)
    forecast = replace(full, snowfall_in={h: v for h, v in full.snowfall_in.items() if h != gap})

    with pytest.raises(ForecastGapError, match="snowfall") as caught:
        count_day_weather(forecast, _observed(), COUNT_DATE, CENTRAL)

    assert caught.value.hour == gap


@pytest.mark.parametrize(
    ("count_date", "year"),
    [(date(2026, 12, 19), 2026), (date(2027, 1, 2), 2026)],
    ids=["december", "january"],
)
def test_a_january_count_belongs_to_the_year_before(count_date: date, year: int) -> None:
    assert count_year(count_date) == year


# 5:30 AM Central on count day, when the site's daily run starts: IEM has reported the hours
# through 4 AM Central (10Z).
OBSERVED_UNTIL = COUNT_DAY_START + 5 * HOUR
COUNT_DAY_END = COUNT_DAY_START + 24 * HOUR


def _observed_on_count_day() -> Observed:
    """20 °F and 4 mph from 14 days before the count through 4 AM Central on count day, then
    -5 °F and 30 mph in the count day's first two hours."""
    start = datetime(2026, 12, 5, 6, tzinfo=UTC)
    temperatures = _hours(start, OBSERVED_UNTIL, 20.0)
    winds = _hours(start, OBSERVED_UNTIL, 4.0)
    temperatures.update(_hours(COUNT_DAY_START, COUNT_DAY_START + 2 * HOUR, -5.0))
    winds.update(_hours(COUNT_DAY_START, COUNT_DAY_START + 2 * HOUR, 30.0))
    return Observed(temperatures, winds, snow_depth_in=3.0, snow_depth_on=date(2026, 12, 18))


def _morning_forecast(start: datetime) -> HourlyForecast:
    """30 °F, 10 mph, a hundredth of an inch of rain an hour, and no snow, from `start`."""
    return HourlyForecast(
        temperature_f=_hours(start, COUNT_DAY_END + 48 * HOUR, 30.0),
        wind_mph=_hours(start, COUNT_DAY_END + 48 * HOUR, 10.0),
        precip_in=_hours(start, COUNT_DAY_END + 48 * HOUR, 0.01),
        snowfall_in=_hours(start, COUNT_DAY_END + 48 * HOUR, 0.0),
    )


def test_on_count_day_observed_hours_and_the_forecast_share_the_day() -> None:
    # NWS starts before count day, so the observed hours overlap it; they win where both exist.
    nws = _morning_forecast(COUNT_DAY_START - 6 * HOUR)
    observed = _observed_on_count_day()

    assert not falls_short(nws, observed, COUNT_DATE, CENTRAL)
    weather = count_day_weather(nws, observed, COUNT_DATE, CENTRAL)

    assert (weather.low_f, weather.high_f) == (-5.0, 30.0)
    assert weather.mean_wind_mph == pytest.approx((2 * 30 + 3 * 4 + 19 * 10) / 24)
    assert weather.precip_in == pytest.approx(0.24)
    assert weather.observed_inputs == {"low_f", "high_f", "mean_wind_mph"}
    assert weather.forecast_from["low_f"] == (Provider.NWS,)
    # The 14 days before are all observed.
    assert (weather.forecast_freezing_days, weather.observed_freezing_days) == (0, 14)
    assert weather.freezing_degree_days == pytest.approx(14 * 12)


def test_on_count_day_snow_depth_adds_snowfall_from_the_reading_before_count_day() -> None:
    nws = replace(
        _morning_forecast(COUNT_DAY_START - 6 * HOUR),
        snowfall_in=_hours(COUNT_DAY_START - 6 * HOUR, COUNT_DAY_END, 0.25),
    )

    weather = count_day_weather(nws, _observed_on_count_day(), COUNT_DATE, CENTRAL)

    # Read 12Z Dec 18; the forecast starts at midnight UTC, 12 hours before 12Z on count day.
    assert weather.forecast_snowfall_in == pytest.approx(3.0)
    assert weather.snow_depth_in == pytest.approx(6.0)


def test_an_nws_forecast_starting_after_count_day_began_takes_open_meteo_for_the_day() -> None:
    # NWS starts at 6 AM Central: no precipitation for the count day's first six hours, and
    # a gap between the last observed hour and its first hour.
    nws = _morning_forecast(COUNT_DAY_START + 6 * HOUR)
    observed = _observed_on_count_day()

    assert falls_short(nws, observed, COUNT_DATE, CENTRAL)
    extended = extend(nws, _long_range(), observed, COUNT_DATE, CENTRAL)
    weather = count_day_weather(extended, observed, COUNT_DATE, CENTRAL)

    assert extended.long_range_from == {
        "temperature_f": COUNT_DAY_START,
        "wind_mph": COUNT_DAY_START,
        "precip_in": COUNT_DAY_START,
        "conditions": COUNT_HOURS_START,
        "sky_cover": COUNT_HOURS_START,
        "wind_direction_deg": COUNT_HOURS_START,
    }
    assert (weather.low_f, weather.high_f) == (-5.0, 20.0)
    assert weather.precip_in == pytest.approx(0.24)
    assert weather.forecast_from["low_f"] == (Provider.OPEN_METEO,)
    assert weather.forecast_from["precip_in"] == (Provider.OPEN_METEO,)
    assert weather.observed_inputs == {"low_f", "high_f", "mean_wind_mph"}


def test_an_nws_forecast_covering_the_hours_after_the_observed_ones_needs_no_open_meteo() -> None:
    nws = _morning_forecast(COUNT_DAY_START - 6 * HOUR)
    late_temperature = replace(
        nws,
        temperature_f={h: v for h, v in nws.temperature_f.items() if h >= OBSERVED_UNTIL},
        wind_mph={h: v for h, v in nws.wind_mph.items() if h >= OBSERVED_UNTIL},
    )

    assert not falls_short(late_temperature, _observed_on_count_day(), COUNT_DATE, CENTRAL)


def test_the_pooled_fit_reads_the_count_hours_with_observed_hours_first() -> None:
    plain = _forecast(COUNT_DAY_END)
    count_hours = _hours(COUNT_HOURS_START, COUNT_HOURS_START + 10 * HOUR, 0.0)
    snowy = Conditions(LIGHT, NONE, is_foggy=False)
    forecast = replace(
        plain,
        temperature_f={
            **plain.temperature_f,
            COUNT_DAY_START: -40.0,
            COUNT_HOURS_START + 2 * HOUR: 15.0,
        },
        wind_mph={**plain.wind_mph, COUNT_HOURS_START + 3 * HOUR: 25.0},
        conditions={h: snowy if h == COUNT_HOURS_START else CLEAR for h in count_hours},
        sky_cover={h: 100.0 if h < COUNT_HOURS_START + 5 * HOUR else 0.0 for h in count_hours},
        wind_direction_deg=dict.fromkeys(count_hours, 270.0),
    )
    observed = _observed()
    observed = replace(observed, temperature_f={**observed.temperature_f, COUNT_HOURS_START: 35.0})
    weather = count_day_weather(forecast, observed, COUNT_DATE, CENTRAL)

    values = forecast_stand_ins(forecast, observed, weather, CENTRAL, COUNT_DATE)

    # The night's -40 °F is outside the count hours.
    assert values == {
        "low_f": 15.0,
        "high_f": 35.0,
        "max_wind_mph": 25.0,
        "min_wind_mph": min(forecast.wind_mph[h] for h in count_hours),
        "snow_falling": LIGHT,
        "rain_falling": NONE,
        "fog": 0.0,
        "cloud_cover": 1.0,
        "wind_from_north": pytest.approx(0.0),
        "wind_from_east": -1.0,
        "snow_depth_in": weather.snow_depth_in,
    }
    assert conditions_from(forecast) == (Provider.NWS,)


def test_an_observed_hour_takes_no_forecast_wind_direction() -> None:
    plain = _forecast(COUNT_DAY_END)
    count_hours = list(_hours(COUNT_HOURS_START, COUNT_HOURS_START + 10 * HOUR, 0.0))
    # A north wind forecast for the two observed hours, a west wind for the rest.
    forecast = replace(
        plain,
        wind_direction_deg={h: 0.0 if h in count_hours[:2] else 270.0 for h in count_hours},
    )
    observed = replace(_observed(), wind_mph=dict.fromkeys(count_hours[:2], 30.0))
    weather = count_day_weather(forecast, observed, COUNT_DATE, CENTRAL)

    values = forecast_stand_ins(forecast, observed, weather, CENTRAL, COUNT_DATE)

    assert values["wind_from_north"] == pytest.approx(0.0)
    assert values["wind_from_east"] == -1.0
    assert values["max_wind_mph"] == 30.0


def test_nws_conditions_covering_the_count_hours_are_kept_when_other_layers_extend() -> None:
    snowy = Conditions(HEAVY, NONE, is_foggy=False)
    count_hours = _hours(COUNT_HOURS_START, COUNT_HOURS_START + 10 * HOUR, 0.0)
    nws = replace(
        _forecast(COUNT_DAY_START + 23 * HOUR),
        conditions=dict.fromkeys(count_hours, snowy),
        sky_cover=dict.fromkeys(count_hours, 100.0),
        wind_direction_deg=dict.fromkeys(count_hours, 0.0),
    )
    long_range = replace(_long_range(), conditions=dict.fromkeys(count_hours, CLEAR))

    extended = extend(nws, long_range, _observed(), COUNT_DATE, CENTRAL)

    assert "conditions" not in extended.long_range_from
    assert "sky_cover" not in extended.long_range_from
    assert extended.conditions[COUNT_HOURS_START] == snowy
    assert extended.sky_cover == nws.sky_cover
    assert conditions_from(extended) == (Provider.NWS,)


def test_only_the_count_hour_layer_nws_misses_comes_from_the_long_range() -> None:
    count_hours = _hours(COUNT_HOURS_START, COUNT_HOURS_START + 10 * HOUR, 0.0)
    nws = replace(
        _forecast(COUNT_DAY_START + 23 * HOUR),
        conditions=dict.fromkeys(count_hours, CLEAR),
        sky_cover=dict.fromkeys(count_hours, 100.0),
        wind_direction_deg=dict.fromkeys(list(count_hours)[1:], 0.0),
    )
    long_range = replace(
        _long_range(),
        sky_cover=dict.fromkeys(count_hours, 0.0),
        wind_direction_deg=dict.fromkeys(count_hours, 180.0),
    )

    extended = extend(nws, long_range, _observed(), COUNT_DATE, CENTRAL)

    assert extended.long_range_from["wind_direction_deg"] == COUNT_HOURS_START
    assert "sky_cover" not in extended.long_range_from
    assert extended.sky_cover == nws.sky_cover
    assert extended.wind_direction_deg == long_range.wind_direction_deg
    assert conditions_from(extended) == (Provider.NWS, Provider.OPEN_METEO)
