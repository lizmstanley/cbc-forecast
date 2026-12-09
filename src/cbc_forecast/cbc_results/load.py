import logging
from collections import defaultdict
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
from datetime import date

import psycopg

from cbc_forecast.cbc_results.chart import ChartFormatError, decode_participants, species_chart_url
from cbc_forecast.cbc_results.pages import (
    CountResults,
    CountYearLink,
    PageFormatError,
    ReportedSpecies,
    circle_url,
    count_results_url,
    parse_count_results,
    parse_count_year_links,
)
from cbc_forecast.count_weather.codes import WeatherCodes
from cbc_forecast.count_weather.page import (
    Measurements,
    parse_weather_summary,
    weather_summary_url,
)
from cbc_forecast.fetch import Fetcher

logger = logging.getLogger(__name__)

MIN_CHART_YEARS = 2
MIN_REPEATED_ENTRIES = 2


class ParticipantMismatchError(ValueError):
    """Two species charts give different participant counts for the same year."""

    def __init__(self, year: int, first: int, second: int, url: str) -> None:
        super().__init__(
            f"MOU charts: participants for {year} decode to {first} and {second} ({url})"
        )
        self.year = year
        self.first = first
        self.second = second
        self.url = url


@dataclass(frozen=True)
class SpeciesCount:
    reported: ReportedSpecies
    species: str


@dataclass(frozen=True)
class CountRecord:
    count_number: int
    count_year: int
    count_date: date | None
    participants: int | None
    species: tuple[SpeciesCount, ...]


@dataclass(frozen=True)
class CircleResults:
    circle_id: int
    name: str
    counts: tuple[CountRecord, ...]
    unmapped_names: frozenset[str]
    approximate_participants: frozenset[int]


@dataclass(frozen=True)
class Participants:
    by_year: Mapping[int, int | None]
    approximate_years: frozenset[int]


def fetch_circle_results(
    fetcher: Fetcher,
    circle_id: int,
    current_names: Mapping[str, str],
    weather_codes: WeatherCodes,
) -> CircleResults:
    """Every count year's published results for one circle, with species names mapped.

    @param current_names: reported common name to current name.
    @raises PageFormatError: a results or weather summary page does not parse, or gives a
        count another year than the circle page.
    @raises UnknownWeatherCodeError: a weather summary code is not in the mapping file.
    @raises ChartFormatError: a species chart does not decode.
    @raises ParticipantMismatchError: two charts disagree on a year's participants.
    """
    links = parse_count_year_links(fetcher.get_bytes(circle_url(circle_id)), circle_id)
    results = [(link, _fetch_count(fetcher, circle_id, link)) for link in links]
    participants = per_count_participants(
        participants_by_year(
            fetcher, circle_id, {link.year: count.species for link, count in results}
        ),
        _summary_entries_by_year(fetcher, circle_id, links, weather_codes),
    )
    counts = tuple(
        CountRecord(
            count_number=link.count_number,
            count_year=link.year,
            count_date=count.count_date,
            participants=participants.by_year[link.year],
            species=tuple(
                SpeciesCount(
                    reported, current_names.get(reported.common_name, reported.common_name)
                )
                for reported in count.species
            ),
        )
        for link, count in results
    )
    return CircleResults(
        circle_id=circle_id,
        name=results[-1][1].circle_name,
        counts=counts,
        unmapped_names=frozenset(
            reported.common_name
            for _, count in results
            for reported in count.species
            if reported.common_name not in current_names
        ),
        approximate_participants=participants.approximate_years,
    )


def participants_by_year(
    fetcher: Fetcher, circle_id: int, species_by_year: Mapping[int, Sequence[ReportedSpecies]]
) -> dict[int, int | None]:
    """Participants per count year, decoded from as few species charts as cover the years.

    A chart plots only the years its species was counted, so charts are read in order of
    years covered until every year has a value or no species covers the rest. The MOU
    draws no chart for a species counted in a single year.
    """
    years_by_bird: defaultdict[int, set[int]] = defaultdict(set)
    for year, species in species_by_year.items():
        for reported in species:
            if reported.number_seen:
                years_by_bird[reported.mou_bird_id].add(year)
    charted = [bid for bid, years in years_by_bird.items() if len(years) >= MIN_CHART_YEARS]
    decoded: dict[int, int] = {}
    for bird_id in sorted(charted, key=lambda bid: (-len(years_by_bird[bid]), bid)):
        missing = species_by_year.keys() - decoded.keys()
        if not missing:
            break
        if years_by_bird[bird_id] & missing:
            url = species_chart_url(circle_id, bird_id)
            decoded = _merged(decoded, _read_chart(fetcher, url, species_by_year.keys()), url)
    # A chart shows 0 participants for a year with no turnout recorded.
    return {year: decoded.get(year) or None for year in species_by_year}


def per_count_participants(
    charted: Mapping[int, int | None], entries_by_year: Mapping[int, Sequence[Measurements]]
) -> Participants:
    """Chart participants corrected for years the weather summary lists more than once.

    The chart adds one participant value per weather summary entry, so a year's value is
    divided by its number of real entries. All-zero placeholder entries add an amount no
    public page shows; such a year, one whose real entries differ, or one whose value does
    not divide evenly is approximate.

    @param entries_by_year: every weather summary entry, placeholders included.
    """
    by_year: dict[int, int | None] = {}
    approximate: set[int] = set()
    for year, value in charted.items():
        entries = entries_by_year.get(year, ())
        by_year[year] = value
        if value is None or len(entries) < MIN_REPEATED_ENTRIES:
            continue
        real = [entry for entry in entries if entry.recorded_count() > 0]
        divisor = max(len(real), 1)
        by_year[year] = round(value / divisor)
        if len(real) < len(entries) or len(set(real)) > 1 or value % divisor:
            approximate.add(year)
    return Participants(by_year, frozenset(approximate))


def store_circle(conn: psycopg.Connection, results: CircleResults) -> None:
    """Replaces everything stored for the circle with these results, in one transaction."""
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("DELETE FROM public.cbc_count WHERE circle_id = %s", (results.circle_id,))
        cur.execute(
            "INSERT INTO public.cbc_circle (circle_id, name) VALUES (%s, %s)"
            " ON CONFLICT (circle_id) DO UPDATE SET name = EXCLUDED.name",
            (results.circle_id, results.name),
        )
        cur.executemany(
            "INSERT INTO public.cbc_count"
            " (circle_id, count_number, count_year, count_date, participants)"
            " VALUES (%s, %s, %s, %s, %s)",
            [
                (results.circle_id, c.count_number, c.count_year, c.count_date, c.participants)
                for c in results.counts
            ],
        )
        cur.executemany(
            "INSERT INTO public.cbc_species_count"
            " (circle_id, count_number, mou_bird_id, reported_name, scientific_name, species,"
            "  number_seen, is_count_week)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
            [
                (
                    results.circle_id,
                    count.count_number,
                    s.reported.mou_bird_id,
                    s.reported.common_name,
                    s.reported.scientific_name,
                    s.species,
                    s.reported.number_seen,
                    s.reported.is_count_week,
                )
                for count in results.counts
                for s in count.species
            ],
        )


def _fetch_count(fetcher: Fetcher, circle_id: int, link: CountYearLink) -> CountResults:
    url = count_results_url(circle_id, link.count_number)
    count = parse_count_results(fetcher.get_bytes(url), url)
    if count.year != link.year:
        raise PageFormatError(url, f"shows year {count.year}, circle page links it as {link.year}")
    return count


def _summary_entries_by_year(
    fetcher: Fetcher, circle_id: int, links: Sequence[CountYearLink], codes: WeatherCodes
) -> dict[int, list[Measurements]]:
    url = weather_summary_url(circle_id)
    year_by_count = {link.count_number: link.year for link in links}
    entries: defaultdict[int, list[Measurements]] = defaultdict(list)
    for row in parse_weather_summary(fetcher.get_bytes(url), url, codes):
        year = year_by_count.get(row.count_number)
        if year is None:
            continue
        if row.year != year:
            raise PageFormatError(
                url, f"shows count {row.count_number} as {row.year}, circle page links it as {year}"
            )
        entries[year].append(row.measurements)
    return entries


def _read_chart(fetcher: Fetcher, url: str, years: Set[int]) -> dict[int, int]:
    logger.info("reading participants from %s", url)
    chart = decode_participants(fetcher.get_bytes(url), url)
    unknown_years = chart.keys() - years
    if unknown_years:
        raise ChartFormatError(
            url, f"plots years with no published results {sorted(unknown_years)}"
        )
    return chart


def _merged(decoded: Mapping[int, int], chart: Mapping[int, int], url: str) -> dict[int, int]:
    for year in decoded.keys() & chart.keys():
        if decoded[year] != chart[year]:
            raise ParticipantMismatchError(year, decoded[year], chart[year], url)
    return {**decoded, **chart}
