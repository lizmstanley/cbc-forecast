from collections import defaultdict
from dataclasses import astuple, dataclass, fields

import psycopg

# MSP is the long-running station near the circle; FCM fills a value only where MSP has none.
COUNT_INPUTS = """
WITH weather AS (
    SELECT
        count_number,
        coalesce(max(low_f) FILTER (WHERE station = 'MSP'),
                 max(low_f) FILTER (WHERE station = 'FCM')) AS low_f,
        coalesce(max(high_f) FILTER (WHERE station = 'MSP'),
                 max(high_f) FILTER (WHERE station = 'FCM')) AS high_f,
        coalesce(max(mean_wind_mph) FILTER (WHERE station = 'MSP'),
                 max(mean_wind_mph) FILTER (WHERE station = 'FCM')) AS mean_wind_mph,
        max(precip_in) AS precip_in,
        max(snow_depth_in) AS snow_depth_in,
        coalesce(max(freezing_degree_days) FILTER (WHERE station = 'MSP'),
                 max(freezing_degree_days) FILTER (WHERE station = 'FCM'))
            AS freezing_degree_days
    FROM public.cbc_count_airport_weather
    WHERE circle_id = %(circle_id)s AND station IN ('MSP', 'FCM')
    GROUP BY count_number
)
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

# An entry like "gull sp." is a bird not identified to species, so it adds no species.
FOUND_SPECIES = """
SELECT DISTINCT c.count_year, s.species
FROM public.cbc_count AS c
JOIN public.cbc_species_count AS s
    ON s.circle_id = c.circle_id AND s.count_number = c.count_number
WHERE c.circle_id = %(circle_id)s AND s.number_seen > 0 AND s.species NOT LIKE '%% sp.'
ORDER BY c.count_year, s.species
"""

FREEZE_BY_LAKE_ICE = """
WITH freezing AS (
    SELECT
        count_number,
        coalesce(max(freezing_degree_days) FILTER (WHERE station = 'MSP'),
                 max(freezing_degree_days) FILTER (WHERE station = 'FCM'))
            AS freezing_degree_days
    FROM public.cbc_count_airport_weather
    WHERE circle_id = %(circle_id)s AND station IN ('MSP', 'FCM')
    GROUP BY count_number
)
SELECT cw.lake_ice::text, count(*), avg(f.freezing_degree_days)
FROM public.cbc_count_weather AS cw
JOIN freezing AS f ON f.count_number = cw.count_number
WHERE cw.circle_id = %(circle_id)s
    AND cw.lake_ice IS NOT NULL
    AND f.freezing_degree_days IS NOT NULL
GROUP BY cw.lake_ice
ORDER BY cw.lake_ice
"""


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
    """One count's species found on count day, and its inputs when its weather is complete."""

    year: int
    found: frozenset[str]
    inputs: Inputs | None


@dataclass(frozen=True)
class FreezeByIce:
    lake_ice: str
    counts: int
    mean_freezing_degree_days: float


def load_counts(conn: psycopg.Connection, circle_id: int) -> tuple[CountYear, ...]:
    """Counts with a date and participants, in year order, with the species found on count day."""
    found = load_found_species(conn, circle_id)
    counts = []
    for year, low, high, wind, precip, snow, freeze, participants in conn.execute(
        COUNT_INPUTS, {"circle_id": circle_id}
    ):
        weather = (low, high, wind, precip, snow, freeze)
        inputs = None if None in weather else Inputs(*weather, participants, year)
        counts.append(CountYear(year, found.get(year, frozenset()), inputs))
    return tuple(counts)


def load_found_species(conn: psycopg.Connection, circle_id: int) -> dict[int, frozenset[str]]:
    """Species found on count day by count year, for every count, dated or not."""
    found: defaultdict[int, set[str]] = defaultdict(set)
    for year, species in conn.execute(FOUND_SPECIES, {"circle_id": circle_id}):
        found[year].add(species)
    return {year: frozenset(names) for year, names in found.items()}


def load_freeze_by_lake_ice(conn: psycopg.Connection, circle_id: int) -> list[FreezeByIce]:
    """Mean freezing degree-days for each lake ice level counters recorded, open to frozen."""
    rows = conn.execute(FREEZE_BY_LAKE_ICE, {"circle_id": circle_id})
    return [FreezeByIce(ice, n, float(mean)) for ice, n, mean in rows]
