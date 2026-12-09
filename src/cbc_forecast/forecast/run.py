import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime

import psycopg

from cbc_forecast.airport_weather.iem import Window
from cbc_forecast.circle import CircleSettings
from cbc_forecast.forecast import open_meteo
from cbc_forecast.forecast.build import Participants, build_forecast, fit_models
from cbc_forecast.forecast.count_day import (
    check_not_past,
    check_reaches,
    count_day_weather,
    count_year,
    extend,
    falls_short,
    reaches,
)
from cbc_forecast.forecast.data import (
    inside_circle,
    load_circle,
    load_mou_statuses,
    load_observed,
    recent_participants,
)
from cbc_forecast.forecast.ebird import fetch_recent
from cbc_forecast.forecast.nws import fetch_hourly_forecast, local_day
from cbc_forecast.forecast.outlook import load_outlook
from cbc_forecast.forecast.report import Forecast
from cbc_forecast.model.candidates import circle_candidates, load_forecast_values
from cbc_forecast.model.data import load_counts, load_found_species
from cbc_forecast.model.report import load_species_groups
from cbc_forecast.rivers.load import latest_discharge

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
    """A failed eBird request stops the run, so a bad key is noticed instead of quietly
    leaving the flags out.

    @param participants: None for the mean of the last 5 counts.
    @raises CenterNotLoadedError: the circle has no center.
    @raises NoMouStatusesError: an MOU circle was loaded without status marks.
    @raises CountDatePastError: the count was before today.
    @raises TooFarAheadError: the NWS forecast, extended by Open-Meteo's, does not reach the
        end of the count day.
    @raises MissingHoursError: a day has too few hourly temperatures, observed or forecast.
    @raises ForecastGapError: an hour of count-day precipitation or snowfall is missing.
    @raises NoSnowDepthError: the daily record has no snow depth yet.
    @raises NoParticipantsError: no earlier count has participants, and none were given.
    """
    zone = settings.time_zone
    today = local_day(now, zone)
    year = count_year(count_date)
    circle = load_circle(conn, circle_id)
    mou_statuses = load_mou_statuses(conn, circle, year)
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
    turnout = (
        Participants(participants, is_set_by_user=True)
        if participants is not None
        else Participants(recent_participants(conn, circle_id, year), is_set_by_user=False)
    )
    sightings = (
        None
        if sources.ebird is None
        else inside_circle(conn, circle_id, fetch_recent(sources.ebird, circle.lat, circle.lon))
    )
    counts = load_counts(conn, circle_id, settings)
    groups = load_species_groups()
    logger.info(
        "fitting and validating both model versions and testing weather and each candidate"
        " measure by species group; this takes several minutes"
    )
    return build_forecast(
        fit_models(counts, circle_candidates(settings), groups),
        counts,
        load_found_species(conn, circle_id),
        groups,
        circle,
        count_date,
        now,
        (count_date - today).days,
        weather,
        observed,
        turnout,
        sightings,
        load_outlook(year),
        latest_discharge(conn, circle_id, settings.rivers or (), window),
        load_forecast_values(conn, settings, window.first_day, count_date),
        mou_statuses,
    )
