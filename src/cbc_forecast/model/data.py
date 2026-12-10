from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import astuple, dataclass, field, fields
from statistics import fmean

import psycopg
from sklearn.metrics import roc_auc_score

from cbc_forecast.circle import CircleSettings
from cbc_forecast.model.candidates import load_past_values
from cbc_forecast.model.weather_detail import WIND_ALONE, load_detail_values

# One row per count: each measure from the circle's first hourly station that has it. Snow
# depth and precipitation come from the daily record, the same for every station.
AIRPORT_WEATHER = """
WITH station_weather AS (
    SELECT c.count_number, array_position(%(stations)s::text[], w.station) AS preference, w.*
    FROM public.cbc_count AS c
    CROSS JOIN LATERAL public.airport_weather_on(
        c.count_date, %(daily_station)s, %(time_zone)s) AS w
    WHERE c.circle_id = %(circle_id)s AND w.station = ANY(%(stations)s::text[])
),
weather AS (
    SELECT
        count_number,
        (array_agg(low_f ORDER BY preference) FILTER (WHERE low_f IS NOT NULL))[1] AS low_f,
        (array_agg(high_f ORDER BY preference) FILTER (WHERE high_f IS NOT NULL))[1] AS high_f,
        (array_agg(mean_wind_mph ORDER BY preference)
            FILTER (WHERE mean_wind_mph IS NOT NULL))[1] AS mean_wind_mph,
        max(precip_in) AS precip_in,
        max(snow_depth_in) AS snow_depth_in,
        (array_agg(freezing_degree_days ORDER BY preference)
            FILTER (WHERE freezing_degree_days IS NOT NULL))[1] AS freezing_degree_days
    FROM station_weather
    GROUP BY count_number
)
"""

COUNT_INPUTS = (
    AIRPORT_WEATHER
    + """
SELECT
    c.count_year,
    w.low_f,
    w.high_f,
    w.mean_wind_mph,
    w.precip_in,
    w.snow_depth_in,
    w.freezing_degree_days,
    c.participants
FROM public.cbc_count AS c
LEFT JOIN weather AS w ON w.count_number = c.count_number
WHERE c.circle_id = %(circle_id)s AND c.count_date IS NOT NULL AND c.participants IS NOT NULL
ORDER BY c.count_year
"""
)

# An entry like "gull sp." is a bird not identified to species, so it adds no species.
FOUND_SPECIES = """
SELECT DISTINCT c.count_year, s.species
FROM public.cbc_count AS c
JOIN public.cbc_species_count AS s
    ON s.circle_id = c.circle_id AND s.count_number = c.count_number
WHERE c.circle_id = %(circle_id)s AND s.number_seen > 0 AND s.species NOT LIKE '%% sp.'
ORDER BY c.count_year, s.species
"""

# A species entered twice in one count, as under two names that map to one, adds up.
NUMBERS_SEEN = """
SELECT c.count_year, s.species, sum(s.number_seen)::bigint
FROM public.cbc_count AS c
JOIN public.cbc_species_count AS s
    ON s.circle_id = c.circle_id AND s.count_number = c.count_number
WHERE c.circle_id = %(circle_id)s AND s.number_seen > 0 AND s.species NOT LIKE '%% sp.'
GROUP BY c.count_year, s.species
"""

FREEZE_BY_LAKE_ICE = (
    AIRPORT_WEATHER
    + """
SELECT cw.lake_ice::text, count(*), avg(w.freezing_degree_days)
FROM public.cbc_count_weather AS cw
JOIN weather AS w ON w.count_number = cw.count_number
WHERE cw.circle_id = %(circle_id)s
    AND cw.lake_ice IS NOT NULL
    AND w.freezing_degree_days IS NOT NULL
GROUP BY cw.lake_ice
ORDER BY cw.lake_ice
"""
)

FREEZE_BY_DNR_LAKE_ICE = (
    AIRPORT_WEATHER
    + """
SELECT li.name, li.frozen, w.freezing_degree_days
FROM public.cbc_count_lake_ice AS li
JOIN weather AS w ON w.count_number = li.count_number
WHERE li.circle_id = %(circle_id)s
    AND li.dnr_lake_id = ANY(%(lakes)s::text[])
    AND li.frozen IS NOT NULL
    AND w.freezing_degree_days IS NOT NULL
ORDER BY li.name, li.count_number
"""
)
ALL_LAKES = "all lakes"


@dataclass(frozen=True)
class Inputs:
    """What is known before count day: forecastable weather, the freeze before, and effort."""

    low_f: float
    high_f: float
    mean_wind_mph: float
    precip_in: float
    snow_depth_in: float
    freezing_degree_days: float
    participants: int
    count_year: int

    def vector(self) -> tuple[float, ...]:
        return tuple(float(value) for value in astuple(self))


FEATURES = tuple(field.name for field in fields(Inputs))
WEATHER_TERMS = FEATURES[:6]


@dataclass(frozen=True)
class CountYear:
    """One count's species found on count day, and its inputs when its weather is complete.

    @param candidates: each candidate measure's and weather detail's value, by name; a measure
        with no reading is absent.
    @param numbers: the number seen on count day of each species found; any other is 0.
    """

    year: int
    found: frozenset[str]
    inputs: Inputs | None
    candidates: Mapping[str, float] = field(default_factory=dict)
    numbers: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class FreezeByIce:
    lake_ice: str
    counts: int
    mean_freezing_degree_days: float


@dataclass(frozen=True)
class FreezeByDnrIce:
    """How well freezing degree-days before a count separate frozen lakes from open ones.

    @param chance_frozen_had_more_freezing: the chance that a count with the lake frozen had
        more freezing degree-days than one with it open, ties counting half (ROC AUC); 0.5 is
        no better than a coin flip.
    """

    lake: str
    counts: int
    frozen_counts: int
    mean_freezing_degree_days_frozen: float | None
    mean_freezing_degree_days_open: float | None
    chance_frozen_had_more_freezing: float | None


def load_counts(
    conn: psycopg.Connection, circle_id: int, circle: CircleSettings
) -> tuple[CountYear, ...]:
    """Counts with a date and participants, in year order, with the species found on count day
    and their numbers, and each candidate's and weather detail's value."""
    found = load_found_species(conn, circle_id)
    numbers = load_numbers_seen(conn, circle_id)
    candidates = load_past_values(conn, circle_id, circle)
    details = load_detail_values(conn, circle_id, circle)
    counts = []
    for year, low, high, wind, precip, snow, freeze, participants in conn.execute(
        COUNT_INPUTS, _query_params(circle_id, circle)
    ):
        weather = (low, high, wind, precip, snow, freeze)
        inputs = None if None in weather else Inputs(*weather, participants, year)
        wind_alone = {} if wind is None else {WIND_ALONE: wind}
        counts.append(
            CountYear(
                year,
                found.get(year, frozenset()),
                inputs,
                candidates.get(year, {}) | details.get(year, {}) | wind_alone,
                numbers.get(year, {}),
            )
        )
    return tuple(counts)


def load_found_species(conn: psycopg.Connection, circle_id: int) -> dict[int, frozenset[str]]:
    """Species found on count day by count year, for every count, dated or not."""
    found: defaultdict[int, set[str]] = defaultdict(set)
    for year, species in conn.execute(FOUND_SPECIES, {"circle_id": circle_id}):
        found[year].add(species)
    return {year: frozenset(names) for year, names in found.items()}


def load_numbers_seen(conn: psycopg.Connection, circle_id: int) -> dict[int, dict[str, int]]:
    """The number seen on count day of each species found, by count year."""
    numbers: defaultdict[int, dict[str, int]] = defaultdict(dict)
    for year, species, number in conn.execute(NUMBERS_SEEN, {"circle_id": circle_id}):
        numbers[year][species] = number
    return dict(numbers)


def load_freeze_by_lake_ice(
    conn: psycopg.Connection, circle_id: int, circle: CircleSettings
) -> list[FreezeByIce]:
    """Mean freezing degree-days for each lake ice level counters recorded, open to frozen."""
    rows = conn.execute(FREEZE_BY_LAKE_ICE, _query_params(circle_id, circle))
    return [FreezeByIce(ice, n, float(mean)) for ice, n, mean in rows]


def load_freeze_by_dnr_lake_ice(
    conn: psycopg.Connection, circle_id: int, circle: CircleSettings
) -> list[FreezeByDnrIce]:
    """Per lake in or near the circle, then those lakes pooled, over counts where DNR says
    frozen or open."""
    lakes = [lake.dnr_lake_id for lake in circle.lake_ice.lakes] if circle.lake_ice else []
    by_lake: defaultdict[str, list[tuple[bool, float]]] = defaultdict(list)
    for lake, frozen, freezing in conn.execute(
        FREEZE_BY_DNR_LAKE_ICE, _query_params(circle_id, circle) | {"lakes": lakes}
    ):
        by_lake[lake].append((frozen, freezing))
    pooled = [pair for pairs in by_lake.values() for pair in pairs]
    return [freeze_by_dnr_ice(lake, pairs) for lake, pairs in by_lake.items()] + (
        [freeze_by_dnr_ice(ALL_LAKES, pooled)] if pooled else []
    )


def freeze_by_dnr_ice(lake: str, pairs: Sequence[tuple[bool, float]]) -> FreezeByDnrIce:
    frozen = [freezing for is_frozen, freezing in pairs if is_frozen]
    open_ = [freezing for is_frozen, freezing in pairs if not is_frozen]
    separation = (
        roc_auc_score([is_frozen for is_frozen, _ in pairs], [f for _, f in pairs])
        if frozen and open_
        else None
    )
    return FreezeByDnrIce(
        lake,
        len(pairs),
        len(frozen),
        fmean(frozen) if frozen else None,
        fmean(open_) if open_ else None,
        None if separation is None else float(separation),
    )


def _query_params(circle_id: int, circle: CircleSettings) -> dict[str, object]:
    return {
        "circle_id": circle_id,
        "stations": list(circle.airport.hourly),
        "daily_station": circle.airport.daily,
        "time_zone": circle.time_zone.key,
    }
