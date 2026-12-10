from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from statistics import fmean

import psycopg

from cbc_forecast.airport_weather.iem import Window
from cbc_forecast.cbc_results.load import ResultsSource
from cbc_forecast.cbc_results.pages import MouStatus
from cbc_forecast.circle import AirportStations
from cbc_forecast.forecast.count_day import Observed
from cbc_forecast.forecast.ebird import Sighting

PARTICIPANT_COUNTS = 5
# The model's mean wind converts the hourly reports' knots with this factor.
MPH_PER_KNOT = 1.15078

# Stations in the circle's order, so an hour two stations reported keeps the first one's
# reading, as the model's inputs do.
OBSERVED_TEMPERATURES = """
SELECT DISTINCT ON (hour) date_trunc('hour', observed_at) AS hour, temperature_f
FROM public.weather_hourly
WHERE station = ANY(%(stations)s::text[])
    AND temperature_f IS NOT NULL
    AND observed_at >= %(starts_at)s
    AND observed_at < %(ends_at)s
ORDER BY hour, array_position(%(stations)s::text[], station), observed_at DESC
"""

OBSERVED_WINDS = """
SELECT DISTINCT ON (hour) date_trunc('hour', observed_at) AS hour, wind_speed_kt
FROM public.weather_hourly
WHERE station = ANY(%(stations)s::text[])
    AND wind_speed_kt IS NOT NULL
    AND observed_at >= %(starts_at)s
    AND observed_at < %(ends_at)s
ORDER BY hour, array_position(%(stations)s::text[], station), observed_at DESC
"""

LATEST_SNOW_DEPTH = """
SELECT observed_on, snow_depth_in
FROM public.weather_daily
WHERE station = %(station)s AND observed_on <= %(through)s AND snow_depth_in IS NOT NULL
ORDER BY observed_on DESC
LIMIT 1
"""

LAST_COUNT_YEAR = """
SELECT max(count_year) FROM public.cbc_count WHERE circle_id = %(circle_id)s
"""

RECENT_PARTICIPANTS = """
SELECT participants
FROM public.cbc_count
WHERE circle_id = %(circle_id)s AND count_year < %(count_year)s AND participants IS NOT NULL
ORDER BY count_year DESC
LIMIT %(counts)s
"""

# A year that reports a species under two names takes the rarer mark.
LATEST_MOU_STATUSES = """
SELECT DISTINCT ON (s.species) s.species, s.mou_status
FROM public.cbc_species_count AS s
JOIN public.cbc_count AS c ON c.circle_id = s.circle_id AND c.count_number = s.count_number
WHERE s.circle_id = %(circle_id)s AND c.count_year < %(count_year)s AND s.mou_status IS NOT NULL
ORDER BY s.species, c.count_year DESC,
    array_position(ARRAY['first', 'rare', 'occasional', 'plain'], s.mou_status)
"""

INSIDE_CIRCLE = """
SELECT p.i
FROM unnest(%(lats)s::double precision[], %(lons)s::double precision[])
    WITH ORDINALITY AS p (lat, lon, i)
WHERE ST_Covers(%(boundary)s::geometry, ST_SetSRID(ST_MakePoint(p.lon, p.lat), 4326))
ORDER BY p.i
"""


class CenterNotLoadedError(LookupError):
    def __init__(self, circle_id: int) -> None:
        super().__init__(
            f"forecast: circle {circle_id} has no center; run load-cbc, then load-land-cover"
        )
        self.circle_id = circle_id


class NoCountsLoadedError(LookupError):
    def __init__(self, circle_id: int) -> None:
        super().__init__(f"forecast: circle {circle_id} has no counts; run load-cbc")
        self.circle_id = circle_id


class NoSnowDepthError(LookupError):
    def __init__(self, station: str, through: date) -> None:
        super().__init__(f"forecast: no {station} snow depth on or before {through}")
        self.station = station
        self.through = through


class NoParticipantsError(LookupError):
    def __init__(self, circle: str, count_year: int) -> None:
        super().__init__(
            f"forecast: {circle} has no participants before {count_year}; pass --participants"
        )
        self.circle = circle
        self.count_year = count_year


class NoMouStatusesError(LookupError):
    """An MOU circle's species rows carry no status marks, as rows loaded before marks were
    stored do."""

    def __init__(self, circle_id: int) -> None:
        super().__init__(
            f"forecast: circle {circle_id} has no MOU status marks; run load-cbc again"
        )
        self.circle_id = circle_id


class NoAudubonDateError(LookupError):
    """An Audubon circle has no date for its files, as circles loaded before the date was
    stored do."""

    def __init__(self, circle_id: int) -> None:
        super().__init__(
            f"forecast: circle {circle_id} has no date for its Audubon data; run load-cbc again"
        )
        self.circle_id = circle_id


@dataclass(frozen=True)
class Circle:
    """@param boundary: the circle's polygon, as PostGIS hex EWKB.
    @param count_sources: where the circle's counts come from: its results source, then any
        supplement source, in `ResultsSource` order.
    @param audubon_accessed_on: the date of the Audubon files the circle loaded from; None
        exactly when its results source is the MOU.
    """

    name: str
    lat: float
    lon: float
    boundary: str
    results_source: ResultsSource
    count_sources: tuple[ResultsSource, ...]
    audubon_accessed_on: date | None


def load_circle(conn: psycopg.Connection, circle_id: int) -> Circle:
    """@raises CenterNotLoadedError: the circle is missing or has no center.
    @raises NoAudubonDateError: an Audubon circle was loaded without its files' date.
    """
    row = conn.execute(
        "SELECT name, ST_Y(center), ST_X(center), ST_AsHexEWKB(boundary), source,"
        " ARRAY(SELECT DISTINCT source FROM public.cbc_count WHERE circle_id = %(id)s),"
        " audubon_accessed_on"
        " FROM public.cbc_circle WHERE circle_id = %(id)s AND center IS NOT NULL",
        {"id": circle_id},
    ).fetchone()
    if row is None:
        raise CenterNotLoadedError(circle_id)
    name, lat, lon, boundary, source, count_sources, accessed_on = row
    results_source = ResultsSource(source)
    if results_source is ResultsSource.AUDUBON and accessed_on is None:
        raise NoAudubonDateError(circle_id)
    supplements = {ResultsSource(s) for s in count_sources} - {results_source}
    return Circle(
        name,
        lat,
        lon,
        boundary,
        results_source,
        (results_source, *(s for s in ResultsSource if s in supplements)),
        accessed_on,
    )


def load_observed(
    conn: psycopg.Connection, stations: AirportStations, window: Window, today: date
) -> Observed:
    """Hourly temperature and wind over the window, count day included, and the latest snow
    depth on or before today and before count day.

    @raises NoSnowDepthError: the daily record has no snow depth in that span.
    """
    bounds = {
        "stations": list(stations.hourly),
        "starts_at": window.starts_at,
        "ends_at": window.ends_at,
    }
    temperatures = {hour: f for hour, f in conn.execute(OBSERVED_TEMPERATURES, bounds)}
    winds = {hour: knots * MPH_PER_KNOT for hour, knots in conn.execute(OBSERVED_WINDS, bounds)}
    through = min(today, window.target - timedelta(days=1))
    snow = conn.execute(
        LATEST_SNOW_DEPTH, {"station": stations.daily, "through": through}
    ).fetchone()
    if snow is None:
        raise NoSnowDepthError(stations.daily, through)
    return Observed(temperatures, winds, snow_depth_in=snow[1], snow_depth_on=snow[0])


def last_count_year(conn: psycopg.Connection, circle_id: int) -> int:
    """@raises NoCountsLoadedError: the circle has no counts."""
    row = conn.execute(LAST_COUNT_YEAR, {"circle_id": circle_id}).fetchone()
    if row is None or row[0] is None:
        raise NoCountsLoadedError(circle_id)
    return int(row[0])


def recent_participants(conn: psycopg.Connection, circle_id: int, count_year: int) -> int | None:
    """Mean participants over the last 5 counts before the year, rounded; None when no count
    before the year has participants."""
    rows = conn.execute(
        RECENT_PARTICIPANTS,
        {"circle_id": circle_id, "count_year": count_year, "counts": PARTICIPANT_COUNTS},
    ).fetchall()
    if not rows:
        return None
    return round(fmean(row[0] for row in rows))


def inside_circle(
    conn: psycopg.Connection, circle: Circle, sightings: Sequence[Sighting]
) -> list[Sighting]:
    """The sightings whose point lies inside the circle's boundary."""
    rows = conn.execute(
        INSIDE_CIRCLE,
        {
            "boundary": circle.boundary,
            "lats": [s.lat for s in sightings],
            "lons": [s.lon for s in sightings],
        },
    )
    return [sightings[i - 1] for (i,) in rows]


def load_mou_statuses(
    conn: psycopg.Connection, circle_id: int, results_source: ResultsSource, count_year: int
) -> dict[str, MouStatus]:
    """Each species' MOU mark on the latest count before the year that recorded it, by
    current name; empty for a circle loaded from Audubon files.

    @raises NoMouStatusesError: an MOU circle has no marks stored.
    """
    rows = conn.execute(LATEST_MOU_STATUSES, {"circle_id": circle_id, "count_year": count_year})
    statuses = {species: MouStatus(status) for species, status in rows}
    if results_source is ResultsSource.MOU and not statuses:
        raise NoMouStatusesError(circle_id)
    return statuses
