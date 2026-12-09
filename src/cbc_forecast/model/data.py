from collections import defaultdict
from collections.abc import Sequence
from dataclasses import astuple, dataclass, fields
from statistics import fmean

import psycopg
from sklearn.metrics import roc_auc_score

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

FREEZING = """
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
"""

FREEZE_BY_LAKE_ICE = (
    FREEZING
    + """
SELECT cw.lake_ice::text, count(*), avg(f.freezing_degree_days)
FROM public.cbc_count_weather AS cw
JOIN freezing AS f ON f.count_number = cw.count_number
WHERE cw.circle_id = %(circle_id)s
    AND cw.lake_ice IS NOT NULL
    AND f.freezing_degree_days IS NOT NULL
GROUP BY cw.lake_ice
ORDER BY cw.lake_ice
"""
)

FREEZE_BY_DNR_LAKE_ICE = (
    FREEZING
    + """
SELECT li.name, li.frozen, f.freezing_degree_days
FROM public.cbc_count_lake_ice AS li
JOIN freezing AS f ON f.count_number = li.count_number
WHERE li.circle_id = %(circle_id)s
    AND li.frozen IS NOT NULL
    AND f.freezing_degree_days IS NOT NULL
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
    """One count's species found on count day, and its inputs when its weather is complete."""

    year: int
    found: frozenset[str]
    inputs: Inputs | None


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


def load_freeze_by_dnr_lake_ice(conn: psycopg.Connection, circle_id: int) -> list[FreezeByDnrIce]:
    """Per tracked lake, then all lakes pooled, over counts where DNR says frozen or open."""
    by_lake: defaultdict[str, list[tuple[bool, float]]] = defaultdict(list)
    for lake, frozen, freezing in conn.execute(FREEZE_BY_DNR_LAKE_ICE, {"circle_id": circle_id}):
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
