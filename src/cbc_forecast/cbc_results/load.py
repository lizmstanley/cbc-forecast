import logging
from collections import defaultdict
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import StrEnum

import psycopg
from psycopg.rows import TupleRow

from cbc_forecast.cbc_results.chart import ChartFormatError, decode_participants, species_chart_url
from cbc_forecast.cbc_results.pages import (
    CountResults,
    CountYearLink,
    MouStatus,
    PageFormatError,
    ReportedSpecies,
    TableSpecies,
    circle_url,
    count_results_url,
    parse_count_results,
    parse_count_year_links,
    parse_species_table,
    species_table_url,
)
from cbc_forecast.count_weather.codes import WeatherCodes
from cbc_forecast.count_weather.page import (
    Measurements,
    parse_weather_summary,
    weather_summary_url,
)
from cbc_forecast.fetch import Fetcher
from cbc_forecast.land_cover.load import LatLon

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


class SpeciesTableMismatchError(ValueError):
    """The all-years species table and a results page give a species different numbers.

    @param page_number: None when the results page does not list the species.
    @param table_number: None when the table has no number for the species that year.
    """

    def __init__(
        self, species: str, year: int, page_number: int | None, table_number: int | None, url: str
    ) -> None:
        super().__init__(
            f"MOU species table: {species} in {year} is {_shown(page_number)} on the results"
            f" page and {_shown(table_number)} in the table ({url})"
        )
        self.species = species
        self.year = year
        self.page_number = page_number
        self.table_number = table_number
        self.url = url


class ResultsSource(StrEnum):
    """Where a circle's or a count's results come from. `FILE` is the compiler's own report
    files, which only supply counts newer than an Audubon download."""

    MOU = "mou"
    AUDUBON = "audubon"
    FILE = "file"


@dataclass(frozen=True)
class MouCircle:
    circle_id: int


@dataclass(frozen=True)
class AudubonCircle:
    """A circle by its Audubon code; its id is assigned when first stored."""

    code: str


@dataclass(frozen=True)
class SpeciesCount:
    """@param mou_bird_id: None for a species from an Audubon file.
    @param mou_status: None for a species from an Audubon file.
    """

    reported_name: str
    scientific_name: str | None
    species: str
    number_seen: int | None
    is_count_week: bool
    mou_bird_id: int | None
    mou_status: MouStatus | None


@dataclass(frozen=True)
class EffortDetail:
    """How parties spent count day beyond party hours; each value is None when the source
    doesn't give it.

    @param owling_hours: hours spent looking or listening for owls, at night.
    """

    foot_miles: Decimal | None = None
    car_miles: Decimal | None = None
    feeder_hours: Decimal | None = None
    owling_hours: Decimal | None = None
    owling_miles: Decimal | None = None


@dataclass(frozen=True)
class CountRecord:
    source: ResultsSource
    count_number: int
    count_year: int
    count_date: date | None
    participants: int | None
    party_hours: Decimal | None
    species: tuple[SpeciesCount, ...]
    effort: EffortDetail = EffortDetail()


@dataclass(frozen=True)
class CircleResults:
    """@param center: None when the source gives no center.
    @param accessed_on: the date of the Audubon files the results came from; None for the MOU's
        published results.
    """

    circle: MouCircle | AudubonCircle
    name: str
    counts: tuple[CountRecord, ...]
    unmapped_names: frozenset[str]
    approximate_participants: frozenset[int]
    center: LatLon | None
    accessed_on: date | None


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
    @raises PageFormatError: a results, species table, or weather summary page does not parse,
        or gives a count another year than the circle page.
    @raises UnknownWeatherCodeError: a weather summary code is not in the mapping file.
    @raises ChartFormatError: a species chart does not decode.
    @raises ParticipantMismatchError: two charts disagree on a year's participants.
    @raises SpeciesTableMismatchError: the all-years species table disagrees with a results
        page.
    """
    links = parse_count_year_links(fetcher.get_bytes(circle_url(circle_id)), circle_id)
    results = [(link, _fetch_count(fetcher, circle_id, link)) for link in links]
    table_url = species_table_url(circle_id)
    table = parse_species_table(fetcher.get_bytes(table_url), table_url)
    _check_species_table(table, [count for _, count in results], table_url)
    # The check above leaves every reported species with a cell for its year.
    statuses = {
        (year, row.common_name): status
        for row in table
        for year, status in row.status_by_year.items()
    }
    participants = per_count_participants(
        participants_by_year(
            fetcher, circle_id, {link.year: count.species for link, count in results}
        ),
        _summary_entries_by_year(fetcher, circle_id, links, weather_codes),
    )
    counts = tuple(
        CountRecord(
            source=ResultsSource.MOU,
            count_number=link.count_number,
            count_year=link.year,
            count_date=count.count_date,
            participants=participants.by_year[link.year],
            party_hours=None,
            species=tuple(
                _species_count(reported, current_names, statuses[(link.year, reported.common_name)])
                for reported in count.species
            ),
        )
        for link, count in results
    )
    return CircleResults(
        circle=MouCircle(circle_id),
        name=results[-1][1].circle_name,
        counts=counts,
        unmapped_names=frozenset(
            reported.common_name
            for _, count in results
            for reported in count.species
            if reported.common_name not in current_names
        ),
        approximate_participants=participants.approximate_years,
        accessed_on=None,
        center=None,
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


def store_circle(conn: psycopg.Connection, results: CircleResults) -> int:
    """Replaces everything stored for the circle with these results, in one transaction.

    @returns: the circle's id, which an Audubon circle keeps across reloads.
    """
    with conn.transaction(), conn.cursor() as cur:
        circle_id = _circle_id(cur, results.circle)
        audubon_code = results.circle.code if isinstance(results.circle, AudubonCircle) else None
        source = ResultsSource.MOU if audubon_code is None else ResultsSource.AUDUBON
        cur.execute("DELETE FROM public.cbc_count WHERE circle_id = %s", (circle_id,))
        cur.execute(
            "INSERT INTO public.cbc_circle"
            " (circle_id, name, source, audubon_code, audubon_center, audubon_accessed_on)"
            " VALUES (%s, %s, %s, %s, ST_SetSRID(ST_MakePoint(%s, %s), 4326), %s)"
            " ON CONFLICT (circle_id) DO UPDATE SET name = EXCLUDED.name,"
            "  source = EXCLUDED.source, audubon_code = EXCLUDED.audubon_code,"
            "  audubon_center = EXCLUDED.audubon_center,"
            "  audubon_accessed_on = EXCLUDED.audubon_accessed_on",
            (
                circle_id,
                results.name,
                source.value,
                audubon_code,
                None if results.center is None else results.center.lon,
                None if results.center is None else results.center.lat,
                results.accessed_on,
            ),
        )
        cur.executemany(
            "INSERT INTO public.cbc_count"
            " (circle_id, source, count_number, count_year, count_date, participants,"
            "  party_hours, foot_miles, car_miles, feeder_hours, owling_hours, owling_miles)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            [
                (
                    circle_id,
                    c.source.value,
                    c.count_number,
                    c.count_year,
                    c.count_date,
                    c.participants,
                    c.party_hours,
                    c.effort.foot_miles,
                    c.effort.car_miles,
                    c.effort.feeder_hours,
                    c.effort.owling_hours,
                    c.effort.owling_miles,
                )
                for c in results.counts
            ],
        )
        cur.executemany(
            "INSERT INTO public.cbc_species_count"
            " (circle_id, count_number, mou_bird_id, reported_name, scientific_name, species,"
            "  number_seen, is_count_week, mou_status)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
            [
                (
                    circle_id,
                    count.count_number,
                    s.mou_bird_id,
                    s.reported_name,
                    s.scientific_name,
                    s.species,
                    s.number_seen,
                    s.is_count_week,
                    s.mou_status,
                )
                for count in results.counts
                for s in count.species
            ],
        )
    return circle_id


def stored_source(conn: psycopg.Connection, circle_id: int) -> ResultsSource | None:
    """Where the circle's stored results came from; None when the circle is not stored."""
    row = conn.execute(
        "SELECT source FROM public.cbc_circle WHERE circle_id = %s", (circle_id,)
    ).fetchone()
    return None if row is None else ResultsSource(row[0])


def stored_audubon_circle_id(conn: psycopg.Connection, code: str) -> int | None:
    """The id load-cbc gave the Audubon circle; None when it has not been loaded."""
    row = conn.execute(
        "SELECT circle_id FROM public.cbc_circle WHERE audubon_code = %s", (code,)
    ).fetchone()
    return None if row is None else int(row[0])


def _circle_id(cur: psycopg.Cursor[TupleRow], circle: MouCircle | AudubonCircle) -> int:
    if isinstance(circle, MouCircle):
        return circle.circle_id
    # coalesce evaluates nextval only when the code has no circle yet.
    [(circle_id,)] = cur.execute(
        "SELECT coalesce("
        " (SELECT circle_id FROM public.cbc_circle WHERE audubon_code = %s),"
        " nextval('public.audubon_circle_id'))",
        (circle.code,),
    ).fetchall()
    return int(circle_id)


def _species_count(
    reported: ReportedSpecies, current_names: Mapping[str, str], status: MouStatus
) -> SpeciesCount:
    return SpeciesCount(
        reported_name=reported.common_name,
        scientific_name=reported.scientific_name,
        species=current_names.get(reported.common_name, reported.common_name),
        number_seen=reported.number_seen,
        is_count_week=reported.is_count_week,
        mou_bird_id=reported.mou_bird_id,
        mou_status=status,
    )


def _fetch_count(fetcher: Fetcher, circle_id: int, link: CountYearLink) -> CountResults:
    url = count_results_url(circle_id, link.count_number)
    count = parse_count_results(fetcher.get_bytes(url), url)
    if count.year != link.year:
        raise PageFormatError(url, f"shows year {count.year}, circle page links it as {link.year}")
    return count


def _check_species_table(
    table: Sequence[TableSpecies], counts: Sequence[CountResults], url: str
) -> None:
    # The table shows 0 for a species found only in count week, like the results page does.
    page_numbers = {
        (reported.common_name, count.year): reported.number_seen or 0
        for count in counts
        for reported in count.species
    }
    table_numbers = {
        (species.common_name, year): number
        for species in table
        for year, number in species.number_by_year.items()
    }
    for name, year in sorted(
        page_numbers.keys() | table_numbers.keys(), key=lambda k: (k[1], k[0])
    ):
        page_number = page_numbers.get((name, year))
        table_number = table_numbers.get((name, year))
        if page_number != table_number:
            raise SpeciesTableMismatchError(name, year, page_number, table_number, url)


def _shown(number: int | None) -> str:
    return "missing" if number is None else str(number)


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
