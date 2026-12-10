import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime

import psycopg

from cbc_forecast.airport_weather.iem import Window
from cbc_forecast.circle import CircleSettings
from cbc_forecast.forecast import open_meteo
from cbc_forecast.forecast.build import (
    CountRecords,
    Participants,
    build_forecast,
    fit_models,
    store_models,
)
from cbc_forecast.forecast.count_day import (
    check_not_past,
    check_reaches,
    conditions_from,
    count_day_weather,
    count_year,
    extend,
    falls_short,
    forecast_stand_ins,
    reaches,
)
from cbc_forecast.forecast.data import (
    Circle,
    NoParticipantsError,
    inside_circle,
    last_count_year,
    load_circle,
    load_mou_statuses,
    load_observed,
    recent_participants,
)
from cbc_forecast.forecast.ebird import fetch_recent
from cbc_forecast.forecast.model_file import ForecastModel
from cbc_forecast.forecast.nws import fetch_hourly_forecast, local_day
from cbc_forecast.forecast.outlook import load_outlook
from cbc_forecast.forecast.report import Forecast, PooledInputs
from cbc_forecast.model.candidates import (
    circle_candidates,
    load_forecast_values,
    load_recent_effort,
)
from cbc_forecast.model.data import load_counts, load_found_species
from cbc_forecast.model.report import load_species_groups
from cbc_forecast.model.weather_detail import WEATHER_DETAILS
from cbc_forecast.rivers.load import latest_discharge, past_discharges

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Sources:
    """Where a forecast's outside data comes from.

    @param open_meteo: asked only when the NWS forecast ends before the count needs it.
    @param ebird: None when the forecaster has set no eBird key.
    @param refresh_airport_weather: stores observed airport weather for the count's window.
    @param refresh_rivers: stores river readings for the count's window.
    @param refresh_north_snow: stores snow depth up north for the count's window.
    @param refresh_lake_ice: stores the lakes' ice-in and ice-out dates.

    The three refreshes should not raise when their readings can't be fetched: a species whose
    added measure has no reading takes its chance without it.
    """

    nws: Callable[[str], bytes]
    open_meteo: Callable[[str], bytes]
    ebird: Callable[[str], bytes] | None
    refresh_airport_weather: Callable[[date], None]
    refresh_rivers: Callable[[date], None]
    refresh_north_snow: Callable[[date], None]
    refresh_lake_ice: Callable[[], None]


def run_forecast(
    conn: psycopg.Connection,
    circle_id: int,
    settings: CircleSettings,
    count_date: date,
    now: datetime,
    participants: int | None,
    sources: Sources,
) -> Forecast:
    """Fits the models to the circle's counts in the database, then forecasts as
    `run_model_forecast` does.

    @raises CenterNotLoadedError: the circle has no center.
    @raises NoAudubonDateError: an Audubon circle was loaded without its files' date.
    @raises NoMouStatusesError: an MOU circle was loaded without status marks.
    """
    circle = load_circle(conn, circle_id)
    groups = load_species_groups()

    def fit(year: int) -> ForecastModel:
        logger.info(
            "fitting and validating both model versions and testing weather, each candidate"
            " measure, and each weather detail by species group; this takes about an hour"
        )
        return fit_forecast_model(conn, circle_id, circle, settings, groups, year)

    return run_model_forecast(conn, circle, fit, settings, count_date, now, participants, sources)


def fit_forecast_model(
    conn: psycopg.Connection,
    circle_id: int,
    circle: Circle,
    settings: CircleSettings,
    groups: Mapping[str, str],
    count_year: int,
) -> ForecastModel:
    """Fits the models to the circle's counts and keeps what a forecast for the year needs.

    @raises NoMouStatusesError: an MOU circle was loaded without status marks.
    """
    counts = load_counts(conn, circle_id, settings)
    models = fit_models(counts, circle_candidates(settings), groups, WEATHER_DETAILS)
    records = load_count_records(conn, circle_id, circle, settings, count_year)
    return store_models(models, counts, groups, records, count_year)


def load_count_records(
    conn: psycopg.Connection,
    circle_id: int,
    circle: Circle,
    settings: CircleSettings,
    count_year: int,
) -> CountRecords:
    """@raises NoCountsLoadedError: the circle has no counts.
    @raises NoMouStatusesError: an MOU circle was loaded without status marks.
    """
    return CountRecords(
        last_count_year(conn, circle_id),
        load_found_species(conn, circle_id),
        recent_participants(conn, circle_id, count_year),
        past_discharges(conn, circle_id, settings.rivers or (), count_year),
        load_mou_statuses(conn, circle_id, circle.results_source, count_year),
        load_recent_effort(conn, circle_id, count_year),
    )


def run_model_forecast(
    conn: psycopg.Connection,
    circle: Circle,
    fit: Callable[[int], ForecastModel],
    settings: CircleSettings,
    count_date: date,
    now: datetime,
    participants: int | None,
    sources: Sources,
) -> Forecast:
    """A failed eBird request stops the run, so a bad key is noticed instead of quietly
    leaving the flags out. The database needs only the public readings the refreshes store.

    @param fit: the model for a count year; called once the weather is in hand.
    @param participants: None for the mean of the last 5 counts.
    @param settings: its `expected_effort` replaces the recent mean of each measure it gives.
    @raises CountDatePastError: the count was before today.
    @raises TooFarAheadError: the NWS forecast, extended by Open-Meteo's, does not reach the
        end of the count day.
    @raises MissingHoursError: a day has too few hourly temperatures, observed or forecast.
    @raises ForecastGapError: an hour of count-day precipitation or snowfall is missing.
    @raises NoSnowDepthError: the daily record has no snow depth yet.
    @raises ModelYearError: the model doesn't cover the count's year.
    @raises NoParticipantsError: no earlier count has participants, and none were given.
    """
    zone = settings.time_zone
    today = local_day(now, zone)
    year = count_year(count_date)
    hourly = fetch_hourly_forecast(sources.nws, circle.lat, circle.lon)
    check_not_past(count_date, today)
    long_range = None
    if not reaches(hourly, count_date, zone):
        long_range = open_meteo.fetch_hourly_forecast(sources.open_meteo, circle.lat, circle.lon)
        # Open-Meteo runs past the NWS forecast, so a date it can't reach stops before the
        # refreshes.
        check_reaches(long_range, count_date, today, zone)
    sources.refresh_airport_weather(count_date)
    sources.refresh_rivers(count_date)
    sources.refresh_north_snow(count_date)
    sources.refresh_lake_ice()
    window = Window(count_date, zone)
    observed = load_observed(conn, settings.airport, window, today)
    if falls_short(hourly, observed, count_date, zone):
        logger.info(
            "the NWS forecast misses hours %s needs; filling them from Open-Meteo's", count_date
        )
        if long_range is None:
            long_range = open_meteo.fetch_hourly_forecast(
                sources.open_meteo, circle.lat, circle.lon
            )
        hourly = extend(hourly, long_range, observed, count_date, zone)
    check_reaches(hourly, count_date, today, zone)
    weather = count_day_weather(hourly, observed, count_date, zone)
    sightings = (
        None
        if sources.ebird is None
        else inside_circle(conn, circle, fetch_recent(sources.ebird, circle.lat, circle.lon))
    )
    model = fit(year)
    model.check_covers(year)
    pooled = (
        None
        if model.pooled is None
        else PooledInputs(
            forecast_stand_ins(hourly, observed, weather, zone, count_date),
            conditions_from(hourly),
            model.pooled.chances.strength,
            model.pooled.numbers.strength,
        )
    )
    return build_forecast(
        model,
        load_species_groups(),
        circle,
        count_date,
        now,
        (count_date - today).days,
        weather,
        observed,
        _participants(participants, model, circle, year),
        sightings,
        load_outlook(year),
        latest_discharge(conn, settings.rivers or (), window, model.past_discharges),
        load_forecast_values(conn, settings, window.first_day, count_date)
        | {**model.recent_effort, **settings.expected_effort},
        pooled,
    )


def _participants(
    given: int | None, model: ForecastModel, circle: Circle, year: int
) -> Participants:
    """@raises NoParticipantsError: none were given, and no earlier count has participants."""
    if given is not None:
        return Participants(given, is_set_by_user=True)
    if model.counters.recent is None:
        raise NoParticipantsError(circle.name, year)
    return Participants(model.counters.recent, is_set_by_user=False)
