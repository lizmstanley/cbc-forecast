import csv
import io
import logging
import zipfile
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence, Set
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import TextIO

from cbc_forecast.cbc_results.audubon import (
    COUNT_NUMBER_OFFSET,
    AudubonFileError,
    AudubonResultsError,
    EffortRow,
    ReportKind,
    Row,
    SpeciesRow,
    cbc_count_number,
    circle_results,
    column_key,
    effort_row,
    modified_on,
    species_row,
)
from cbc_forecast.cbc_results.load import CircleResults, EffortDetail, ResultsSource
from cbc_forecast.cbc_results.names import current_name
from cbc_forecast.count_weather.page import Measurements, PublishedWeather
from cbc_forecast.land_cover.load import LatLon

logger = logging.getLogger(__name__)


class Report(Enum):
    """Each report in the download, by the end of its file name."""

    SPECIES = "_CBC_Circle_Species_Report.csv"
    EFFORT_SUMMARY = "_CBC_Effort_Summary_Report.csv"
    EFFORT_TYPES = "_CBC_Effort_Many_Types_Report.csv"
    WEATHER = "_CBC_Weather_Report.csv"


# Matched after column_key(), so case and punctuation in the header don't matter.
REQUIRED_COLUMNS = {
    Report.SPECIES: (
        "ABBREV",
        "NAME",
        "LATITUDE",
        "LONGITUDE",
        "COUNT YR",
        "CNT DT",
        "COM NAME",
        "SCI NAME",
        "HOW MANY",
    ),
    Report.EFFORT_SUMMARY: ("ABBREV", "COUNT YR", "FIELD COUNTERS"),
    Report.EFFORT_TYPES: ("ABBREV", "COUNT YR", "HOURS"),
    Report.WEATHER: (
        "ABBREV",
        "COUNT YR",
        "MIN TEMP",
        "MAX TEMP",
        "MIN WIND",
        "MAX WIND",
        "WIND DIRECTION",
        "MAX SNOW",
        "STILL WATER",
        "MOVING WATER",
        "AM CLOUD",
        "PM CLOUD",
        "AM RAIN COND NAMES",
        "PM RAIN COND NAMES",
        "AM SNOW COND NAMES",
        "PM SNOW COND NAMES",
    ),
}
TRAVEL_COLUMNS = ("DESCRIPTION", "DISTANCE", "DISTANCE UNIT")
# Some counts give a unit named after the way parties traveled, such as "foot", which says
# nothing about how far they went.
MILES_PER_UNIT = {"miles": Decimal(1), "kilometers": Decimal("0.621371")}
# Each row's own id, which differs between otherwise identical duplicate rows.
ROW_ID = "OID"
UNRECORDED = {"": None, "unknown": None}
WIND_DIRECTIONS = {
    "north": "n",
    "northeast": "ne",
    "east": "e",
    "southeast": "se",
    "south": "s",
    "southwest": "sw",
    "west": "w",
    "northwest": "nw",
    "calm": "calm",
    "variable": "variable",
    **UNRECORDED,
}
WATER = {
    "open": "open",
    "partly open": "partly_open",
    "partly frozen": "partly_frozen",
    "frozen": "frozen",
    **UNRECORDED,
}
CLOUD = {
    "clear": "clear",
    "partly clear": "partly_clear",
    "partly cloudy": "partly_cloudy",
    "cloudy": "cloudy",
    "foggy": "fog",
    "local fog": "local_fog",
    **UNRECORDED,
}
# Lightest first, so the heaviest of several parties' reports is the max.
FALL_LEVELS = ("none", "light", "heavy")
UNKNOWN_LEVEL = "unknown"


class AudubonDownloadError(ValueError):
    """The download is not a zip or folder holding each report once."""

    def __init__(self, path: Path, detail: str) -> None:
        super().__init__(f"Audubon download {path}: {detail}")
        self.path = path
        self.detail = detail


@dataclass(frozen=True)
class CircleDownload:
    """One circle's results and count-day weather from the download."""

    results: CircleResults
    weather: tuple[PublishedWeather, ...]


@dataclass(frozen=True)
class CirclePlace:
    """What the download says about where a circle is."""

    code: str
    name: str
    center: LatLon


def read_download(
    download: Path, code: str, current_names: Mapping[str, str], accessed_on: date
) -> CircleDownload:
    """The circle's counts, effort, center, and count-day weather from Audubon's full download.

    Each report is streamed, keeping only the circle's rows. Effort and weather for a count
    that loads no species are logged and skipped.

    @param download: the zip as Audubon sends it, or its unzipped folder.
    @param current_names: reported common name to current name.
    @param accessed_on: the day the compiler received the download, for the citation.
    @raises AudubonDownloadError: the download is not a zip or folder with each report once.
    @raises AudubonFileError: a report lacks a column, or a value doesn't parse.
    @raises AudubonResultsError: the circle has no rows, or its rows disagree on a count.
    """
    species_rows = _species_rows(download, code)
    circle = _circle_download(
        download, code, current_names, species_rows, frozenset(Report), accessed_on
    )
    latest = max(count.count_number for count in circle.results.counts)
    return replace(circle, results=replace(circle.results, center=_center(species_rows, latest)))


def received_on(download: Path) -> date | None:
    """The day a zip was saved, from its own file date; None for an unzipped folder, whose
    reports keep the date Audubon wrote them.

    @raises OSError: the path cannot be read.
    """
    return None if download.is_dir() else modified_on(download)


def read_circle_place(download: Path, code: str) -> CirclePlace:
    """The circle's name and latest center, from the download's species report alone.

    @raises AudubonDownloadError: the download is not a zip or folder with one species report.
    @raises AudubonFileError: the report lacks a column, or a value doesn't parse.
    @raises AudubonResultsError: the circle has no rows, or its latest count's rows disagree.
    """
    rows = _species_rows(download, code)
    latest = max(r.count_number for r in rows)
    return CirclePlace(
        code=code,
        name=next(r.circle_name for r in rows if r.count_number == latest),
        center=_center(rows, latest),
    )


def read_report_files(path: Path, code: str, current_names: Mapping[str, str]) -> CircleDownload:
    """The circle's counts from a zip or folder the compiler made in the download's layout.

    Only the species report is required; effort and weather load from their reports when the
    folder has them. Each count's source is `ResultsSource.FILE`. The center is left out, since
    the download gives it.

    @raises AudubonDownloadError: the path is not a zip or folder, it has no species report,
        or it has a report more than once.
    @raises AudubonFileError: a report lacks a column, or a value doesn't parse.
    @raises AudubonResultsError: the circle has no rows, or its rows disagree on a count.
    """
    present = frozenset(
        report
        for report in Report
        if any(PurePosixPath(name).name.endswith(report.value) for name in _entry_names(path))
    )
    circle = _circle_download(path, code, current_names, _species_rows(path, code), present, None)
    counts = tuple(replace(c, source=ResultsSource.FILE) for c in circle.results.counts)
    return replace(circle, results=replace(circle.results, counts=counts))


@dataclass(frozen=True)
class CountDayWeather:
    """Count-day weather as a circle's counters recorded it; None where unrecorded.

    @param still_water: lakes and ponds, as `WATER` names it.
    @param moving_water: rivers and streams, as `WATER` names it.
    @param snow_falling: the heaviest snow any party reported, from `FALL_LEVELS`.
    @param rain_falling: the heaviest rain any party reported, from `FALL_LEVELS`.
    @param fog: whether either half day was foggy.
    @param min_wind_mph: the weakest wind.
    @param wind_direction: the day's one wind direction, as `WIND_DIRECTIONS` names it.
    @param cloud: the morning's and the afternoon's cloud, as `CLOUD` names it.
    """

    low_f: int | None
    high_f: int | None
    max_wind_mph: int | None
    snow_depth_in: Decimal | None
    still_water: str | None
    moving_water: str | None
    snow_falling: str | None
    rain_falling: str | None
    fog: bool | None
    min_wind_mph: int | None = None
    wind_direction: str | None = None
    cloud: tuple[str | None, str | None] = (None, None)


@dataclass(frozen=True)
class RegionCount:
    """One count's species numbers seen on count day, effort, and weather.

    @param numbers: each species seen on count day, by current name, with its number.
    @param count_date: None when the species rows give none, disagree, or give one outside the
        count's season.
    @param foot_hours: party hours on foot; 0 when parties traveled but not on foot.
    @param car_hours: party hours by car; 0 when parties traveled but not by car.
    """

    count_number: int
    numbers: Mapping[str, int]
    participants: int | None = None
    weather: CountDayWeather | None = None
    foot_hours: Decimal | None = None
    car_hours: Decimal | None = None
    feeder_hours: Decimal | None = None
    owling_hours: Decimal | None = None
    count_date: date | None = None

    @property
    def year(self) -> int:
        return COUNT_NUMBER_OFFSET + self.count_number


@dataclass(frozen=True)
class RegionCircle:
    """@param region: the circle's subnational code, such as US-MN.
    @param center: the latest count's center; None when its rows give none clearly.
    """

    code: str
    region: str
    counts: tuple[RegionCount, ...]
    center: LatLon | None = None


@dataclass(frozen=True)
class Cutoff:
    """@param left_out: the region's circles whose center is not north of the cutoff, or whose
    latest count gives no clear center."""

    north_of: float
    left_out: frozenset[str]


@dataclass(frozen=True)
class RegionRead:
    """@param circles: ordered by code, each circle's counts by year.
    @param cutoffs: by region given a cutoff, what it left out.
    """

    circles: tuple[RegionCircle, ...]
    cutoffs: Mapping[str, Cutoff]


def read_region(
    download: Path,
    regions: Set[str],
    current_names: Mapping[str, str],
    north_of: Mapping[str, float] | None = None,
) -> RegionRead:
    """Every circle in the regions, with each count's species numbers, effort, and count-day
    weather from Audubon's full download.

    A region in `north_of` keeps only the circles whose latest count's center lies north of
    its latitude.

    Each report is streamed once. A circle with a species row that doesn't parse is left out,
    and so is a count that lists one name twice with different numbers, since neither can be
    trusted. An effort value that doesn't parse, or that a count's rows disagree on, is left
    unknown; so is a count's whole weather when a weather row doesn't parse or its rows
    disagree. All are logged.

    @param regions: subnational codes, as the species report's `subnational_code` gives them.
    @param current_names: reported common name to current name.
    @param north_of: by region, the latitude its circles must lie north of.
    @raises AudubonDownloadError: the download is not a zip or folder with each report once.
    @raises AudubonFileError: a report lacks a column.
    """
    north_of = north_of or {}
    numbers, latest, dates = _region_numbers(download, regions, current_names)
    region_of = {code: _region_of(rows) for code, rows in latest.items()}
    cutoffs = {
        region: Cutoff(latitude, _not_north_of(latest, region, latitude))
        for region, latitude in north_of.items()
    }
    codes = set(numbers).difference(*(c.left_out for c in cutoffs.values()))
    weather = _region_weather(download, codes)
    summary = _by_circle_count(_rows_where(download, Report.EFFORT_SUMMARY, "ABBREV", codes))
    travel = _by_circle_count(_rows_where(download, Report.EFFORT_TYPES, "ABBREV", codes))
    circles = tuple(
        RegionCircle(
            code,
            region_of[code],
            tuple(
                _region_count(
                    number,
                    found,
                    dates.get((code, number)),
                    weather.get((code, number)),
                    summary.get((code, number), []),
                    travel.get((code, number)),
                )
                for number, found in sorted(numbers[code].items())
            ),
            _clear_center(latest[code]),
        )
        for code in sorted(codes)
    )
    return RegionRead(circles, cutoffs)


def _not_north_of(
    latest: Mapping[str, Sequence[SpeciesRow]], region: str, latitude: float
) -> frozenset[str]:
    """The circles whose latest count lies in the region, south of or on the latitude or
    with no clear center."""
    in_region = {code: rows for code, rows in latest.items() if _region_of(rows) == region}
    left_out: set[str] = set()
    for code, rows in in_region.items():
        center = _clear_center(rows)
        if center is None:
            logger.warning("leaving out circle %s, whose center is unclear", code)
            left_out.add(code)
            continue
        if center.lat <= latitude:
            left_out.add(code)
    return frozenset(left_out)


def _clear_center(latest: Sequence[SpeciesRow]) -> LatLon | None:
    try:
        return _center(latest, latest[0].count_number)
    except (AudubonFileError, AudubonResultsError) as err:
        logger.debug("circle %s center unclear: %s", latest[0].code, err)
        return None


def _region_numbers(
    download: Path,
    regions: Set[str],
    current_names: Mapping[str, str],
) -> tuple[
    dict[str, dict[int, dict[str, int]]],
    dict[str, list[SpeciesRow]],
    dict[tuple[str, int], date],
]:
    """Each circle's species numbers seen on count day by count, its latest count's species
    rows, and each count's date where its rows agree on one in the count's season."""
    numbers: defaultdict[str, defaultdict[int, Counter[str]]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    unparsed: set[str] = set()
    repeated: set[tuple[str, int]] = set()
    reported: dict[tuple[str, int, str], int] = {}
    latest: dict[str, list[SpeciesRow]] = {}
    dates: defaultdict[tuple[str, int], set[date | None]] = defaultdict(set)
    for row in _rows_where(download, Report.SPECIES, "SUBNATIONAL CODE", regions):
        code = row.cells["ABBREV"]
        try:
            parsed = species_row(ReportKind.SPECIES, row)
        except AudubonFileError as err:
            if code not in unparsed:
                logger.warning("leaving out circle %s: %s", code, err)
            unparsed.add(code)
            continue
        _keep_latest(latest, parsed)
        dates[code, parsed.count_number].add(parsed.count_date)
        species = current_name(parsed.reported_name, current_names) or parsed.reported_name
        # Audubon reports 0 for count week only, and an entry like "gull sp." adds no species.
        if not parsed.number or species.endswith(" sp."):
            continue
        key = (code, parsed.count_number, parsed.reported_name)
        if key in reported:
            # A repeat of the same row adds nothing. One with another number can't be summed,
            # and leaving out only that species would read as not found, so the count goes.
            if reported[key] != parsed.number:
                repeated.add((code, parsed.count_number))
            continue
        reported[key] = parsed.number
        numbers[code][parsed.count_number][species] += parsed.number
    if repeated:
        logger.warning(
            "leaving out %d counts in %d circles that list a name twice with different numbers",
            len(repeated),
            len({code for code, _ in repeated}),
        )
    kept = {
        code: {
            number: dict(found)
            for number, found in counts.items()
            if (code, number) not in repeated
        }
        for code, counts in numbers.items()
        if code not in unparsed
    }
    return (
        kept,
        {code: rows for code, rows in latest.items() if code in kept},
        {
            key: day
            for key, days in dates.items()
            if len(days) == 1
            and (day := next(iter(days))) is not None
            and day.year - COUNT_NUMBER_OFFSET - key[1] in (0, 1)
        },
    )


def _region_of(latest: Sequence[SpeciesRow]) -> str:
    """A circle's region on its latest count, since a circle can change subnational code."""
    return latest[0].row.cells["SUBNATIONAL CODE"]


def _keep_latest(latest: dict[str, list[SpeciesRow]], parsed: SpeciesRow) -> None:
    rows = latest.get(parsed.code)
    if rows is None or parsed.count_number > rows[0].count_number:
        latest[parsed.code] = [parsed]
    elif parsed.count_number == rows[0].count_number:
        rows.append(parsed)


def _region_weather(download: Path, codes: Set[str]) -> dict[tuple[str, int], CountDayWeather]:
    by_count: dict[tuple[str, int], CountDayWeather | None] = {}
    for row in _distinct(_rows_where(download, Report.WEATHER, "ABBREV", codes)):
        try:
            key = (row.cells["ABBREV"], cbc_count_number(row, "COUNT YR"))
            weather = _count_day_weather(row)
        except AudubonFileError as err:
            logger.warning("leaving a count's weather unknown: %s", err)
            continue
        differs = key in by_count and by_count[key] != weather
        if differs:
            logger.warning("circle %s count %d weather rows differ; leaving it unknown", *key)
        by_count[key] = None if differs else weather
    return {key: weather for key, weather in by_count.items() if weather is not None}


def _count_day_weather(row: Row) -> CountDayWeather:
    halves = ("AM", "PM")
    am, pm = (_coded(row, f"{half} CLOUD", CLOUD) for half in halves)
    return CountDayWeather(
        low_f=_whole(_number(row, "MIN TEMP")),
        high_f=_whole(_number(row, "MAX TEMP")),
        max_wind_mph=_wind(row, "MAX WIND"),
        snow_depth_in=_snow(row, "MAX SNOW"),
        still_water=_coded(row, "STILL WATER", WATER),
        moving_water=_coded(row, "MOVING WATER", WATER),
        snow_falling=_heaviest(_fall_level(row, f"{half} SNOW COND NAMES") for half in halves),
        rain_falling=_heaviest(_fall_level(row, f"{half} RAIN COND NAMES") for half in halves),
        fog=None if am is None and pm is None else "fog" in (am, pm) or "local_fog" in (am, pm),
        min_wind_mph=_wind(row, "MIN WIND"),
        wind_direction=_coded(row, "WIND DIRECTION", WIND_DIRECTIONS),
        cloud=(am, pm),
    )


def _heaviest(levels: Iterable[str | None]) -> str | None:
    known = [level for level in levels if level is not None]
    return max(known, key=FALL_LEVELS.index) if known else None


def _by_circle_count(rows: Iterable[Row]) -> dict[tuple[str, int], list[Row]]:
    by_count: defaultdict[tuple[str, int], list[Row]] = defaultdict(list)
    for row in _distinct(rows):
        try:
            by_count[(row.cells["ABBREV"], cbc_count_number(row, "COUNT YR"))].append(row)
        except AudubonFileError as err:
            logger.warning("skipping an effort row: %s", err)
    return dict(by_count)


def _region_count(
    count_number: int,
    found: Mapping[str, int],
    count_date: date | None,
    weather: CountDayWeather | None,
    summary: Sequence[Row],
    travel: Sequence[Row] | None,
) -> RegionCount:
    def known(read: Callable[[], Decimal | None]) -> Decimal | None:
        try:
            return read()
        except AudubonFileError as err:
            logger.warning("leaving a count %d effort value unknown: %s", count_number, err)
            return None

    counters = known(lambda: _summary_value(count_number, summary, "FIELD COUNTERS"))
    return RegionCount(
        count_number,
        found,
        participants=int(counters) if counters else None,
        weather=weather,
        foot_hours=known(lambda: _travel_hours(travel, "foot")),
        car_hours=known(lambda: _travel_hours(travel, "car")),
        feeder_hours=known(lambda: _summary_value(count_number, summary, "FEEDER HRS")),
        owling_hours=known(lambda: _summary_value(count_number, summary, "NOCTURNAL HRS")),
        count_date=count_date,
    )


def _travel_hours(rows: Sequence[Row] | None, mode: str) -> Decimal | None:
    """The mode's party hours over the count's transportation rows: 0 when parties traveled but
    not this way, and None when no row names a way of travel or a row's hours are unknown or
    negative."""
    named = [row for row in rows or () if row.cells.get("DESCRIPTION")]
    if not named:
        return None
    hours = [_number(row, "HOURS") for row in named if row.cells["DESCRIPTION"].lower() == mode]
    if any(h is None or h < 0 for h in hours):
        return None
    return sum((h for h in hours if h is not None), Decimal(0))


def _species_rows(download: Path, code: str) -> list[SpeciesRow]:
    rows = [
        species_row(ReportKind.SPECIES, row) for row in _circle_rows(download, Report.SPECIES, code)
    ]
    if not rows:
        raise AudubonResultsError(f"{download} has no species rows for circle {code}")
    return rows


def _circle_download(
    download: Path,
    code: str,
    current_names: Mapping[str, str],
    species_rows: Sequence[SpeciesRow],
    reports: Set[Report],
    accessed_on: date | None,
) -> CircleDownload:
    """@param reports: the effort and weather reports to read; the rest are left unread.
    @param accessed_on: the day the compiler received the download; None for the compiler's own
        report files.
    """
    # A count whose species rows all lack a number found nothing, so it doesn't load.
    loaded = {r.count_number for r in species_rows if r.number is not None}
    summary = _distinct(_present_rows(download, Report.EFFORT_SUMMARY, code, loaded, reports))
    travel = _distinct(_present_rows(download, Report.EFFORT_TYPES, code, loaded, reports))
    results = circle_results(species_rows, _efforts(summary, travel), current_names, accessed_on)
    details = _effort_details(summary, travel)
    counts = tuple(
        replace(c, effort=details.get(c.count_number, EffortDetail())) for c in results.counts
    )
    return CircleDownload(
        results=replace(results, counts=counts),
        weather=tuple(_weather(download, code, loaded)) if Report.WEATHER in reports else (),
    )


def _circle_rows(download: Path, report: Report, code: str) -> Iterator[Row]:
    """The report's rows for the circle, with every column but the row id."""
    return _rows_where(download, report, "ABBREV", {code})


def _rows_where(download: Path, report: Report, column: str, values: Set[str]) -> Iterator[Row]:
    """The report's rows whose column holds one of the values, with every column but the row
    id."""
    with _open_report(download, report) as (path, text):
        reader = csv.reader(text)
        header = [column_key(cell) for cell in next(reader, [])]
        missing = [name for name in (*REQUIRED_COLUMNS[report], column) if name not in header]
        if missing:
            raise AudubonFileError(path, f"header lacks columns {missing}", 1)
        repeated = sorted({name for name in header if header.count(name) > 1})
        if repeated:
            raise AudubonFileError(path, f"header repeats columns {repeated}", 1)
        selected = header.index(column)
        kept = [(i, name) for i, name in enumerate(header) if name != ROW_ID]
        for cells in reader:
            if len(cells) > selected and cells[selected].strip() in values:
                yield Row(
                    path,
                    reader.line_num,
                    {name: cells[i].strip() if i < len(cells) else "" for i, name in kept},
                )


def _loaded_rows(download: Path, report: Report, code: str, loaded: Set[int]) -> list[Row]:
    """The circle's rows for loaded counts; the rest are logged and skipped unparsed, so a
    count that doesn't load can't stop the load."""
    rows = [
        (cbc_count_number(row, "COUNT YR"), row) for row in _circle_rows(download, report, code)
    ]
    skipped = sorted({number for number, _ in rows} - loaded)
    if skipped:
        logger.warning(
            "skipped %s rows for counts %s, which load no species", report.name.lower(), skipped
        )
    return [row for number, row in rows if number in loaded]


def _present_rows(
    download: Path, report: Report, code: str, loaded: Set[int], reports: Set[Report]
) -> list[Row]:
    """`_loaded_rows`, or none when the report is not among `reports`."""
    return _loaded_rows(download, report, code, loaded) if report in reports else []


@contextmanager
def _open_report(download: Path, report: Report) -> Iterator[tuple[Path, TextIO]]:
    if download.is_dir():
        name = _only_match(download, report, [entry.name for entry in download.iterdir()])
        with (download / name).open(encoding="utf-8-sig", newline="") as text:
            yield download / name, text
        return
    if not zipfile.is_zipfile(download):
        raise AudubonDownloadError(download, "is not a zip file or a folder")
    try:
        with zipfile.ZipFile(download) as archive:
            name = _only_match(download, report, archive.namelist())
            with (
                archive.open(name) as raw,
                io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as text,
            ):
                yield download / name, text
    except zipfile.BadZipFile as err:
        raise AudubonDownloadError(download, f"is a damaged zip file: {err}") from err


def _entry_names(download: Path) -> list[str]:
    if download.is_dir():
        return [entry.name for entry in download.iterdir()]
    if not zipfile.is_zipfile(download):
        raise AudubonDownloadError(download, "is not a zip file or a folder")
    try:
        with zipfile.ZipFile(download) as archive:
            return archive.namelist()
    except zipfile.BadZipFile as err:
        raise AudubonDownloadError(download, f"is a damaged zip file: {err}") from err


def _only_match(download: Path, report: Report, names: Iterable[str]) -> str:
    matches = sorted(name for name in names if PurePosixPath(name).name.endswith(report.value))
    if len(matches) != 1:
        raise AudubonDownloadError(
            download, f"needs exactly one file named *{report.value}, found {matches}"
        )
    return matches[0]


def _efforts(summary: Sequence[Row], travel: Sequence[Row]) -> list[EffortRow]:
    """One effort row per transportation row, each with its count's field counters, plus a
    row with no hours for a count with no transportation rows.

    The summary report gives counters and the many-types report gives hours, so each side is
    read with the other's column blank.
    """
    counters: dict[int, EffortRow] = {}
    for row in summary:
        effort = effort_row(_with_blank(row, "HOURS"))
        known = counters.setdefault(effort.count_number, effort)
        if known.participants != effort.participants:
            raise AudubonResultsError(
                f"count {effort.count_number} effort summary rows give different field"
                f" counters: {known.participants} and {effort.participants}"
            )
    hours = [effort_row(_with_blank(row, "FIELD COUNTERS")) for row in travel]
    with_hours = {r.count_number for r in hours}
    return [
        replace(r, participants=counters[r.count_number].participants)
        if r.count_number in counters
        else r
        for r in hours
    ] + [effort for number, effort in counters.items() if number not in with_hours]


def _effort_details(summary: Sequence[Row], travel: Sequence[Row]) -> dict[int, EffortDetail]:
    """Each count's miles on foot and by car from its transportation rows, and its feeder and
    owling effort from its summary rows."""
    travel_by_count = _by_count(travel)
    summary_by_count = _by_count(summary)

    def summary_value(number: int, column: str) -> Decimal | None:
        return _summary_value(number, summary_by_count.get(number, []), column)

    return {
        number: EffortDetail(
            foot_miles=_travel_miles(travel_by_count.get(number), "foot"),
            car_miles=_travel_miles(travel_by_count.get(number), "car"),
            feeder_hours=summary_value(number, "FEEDER HRS"),
            owling_hours=summary_value(number, "NOCTURNAL HRS"),
            owling_miles=summary_value(number, "NOCTURNAL DISTANCE"),
        )
        for number in travel_by_count.keys() | summary_by_count.keys()
    }


def _by_count(rows: Iterable[Row]) -> dict[int, list[Row]]:
    by_count: dict[int, list[Row]] = {}
    for row in rows:
        by_count.setdefault(cbc_count_number(row, "COUNT YR"), []).append(row)
    return by_count


def _travel_miles(rows: Sequence[Row] | None, mode: str) -> Decimal | None:
    """The mode's miles over the count's transportation rows: 0 when parties traveled but not
    this way, and None when the count has no row naming a way of travel or a row's distance is
    unknown or negative.
    """
    if rows is None or any(column not in rows[0].cells for column in TRAVEL_COLUMNS):
        return None
    # A row naming no way of travel is a placeholder, not travel.
    named = [row for row in rows if row.cells["DESCRIPTION"]]
    if not named:
        return None
    miles = Decimal(0)
    for row in named:
        if row.cells["DESCRIPTION"].lower() != mode:
            continue
        distance = _number(row, "DISTANCE")
        per_unit = MILES_PER_UNIT.get(row.cells["DISTANCE UNIT"].lower())
        if distance is None or per_unit is None or distance < 0:
            return None
        miles += distance * per_unit
    return miles.quantize(Decimal("0.01"))


def _summary_value(count_number: int, rows: Sequence[Row], column: str) -> Decimal | None:
    """The column's value the count's summary rows agree on; None when they differ, give none,
    give a negative value, or lack the column.

    These values are only tested as inputs, so a negative or conflicting one leaves the value
    unknown instead of stopping the circle's load.
    """
    if not rows or column not in rows[0].cells:
        return None
    values = {_number(row, column) for row in rows}
    if len(values) > 1 or any(v is not None and v < 0 for v in values):
        logger.warning(
            "count %d effort summary rows give %s %s; leaving it unknown",
            count_number,
            column.lower(),
            sorted(str(v) for v in values),
        )
        return None
    return values.pop()


def _with_blank(row: Row, column: str) -> Row:
    return Row(row.path, row.number, {**row.cells, column: ""})


def _distinct(rows: Iterable[Row]) -> list[Row]:
    unique: dict[tuple[tuple[str, str], ...], Row] = {}
    for row in rows:
        unique.setdefault(tuple(row.cells.items()), row)
    return list(unique.values())


def _weather(download: Path, code: str, loaded: Set[int]) -> list[PublishedWeather]:
    by_count: dict[int, PublishedWeather] = {}
    for row in _loaded_rows(download, Report.WEATHER, code, loaded):
        weather = _published_weather(row)
        known = by_count.setdefault(weather.count_number, weather)
        if known != weather:
            raise AudubonResultsError(f"count {weather.count_number} weather rows differ")
    return list(by_count.values())


def _published_weather(row: Row) -> PublishedWeather:
    count_number = cbc_count_number(row, "COUNT YR")
    # The report gives one wind direction for the day; the table has one per wind reading.
    direction = _coded(row, "WIND DIRECTION", WIND_DIRECTIONS)
    return PublishedWeather(
        count_number=count_number,
        year=COUNT_NUMBER_OFFSET + count_number,
        weather_date=None,
        measurements=Measurements(
            low_temp_f=_whole(_number(row, "MIN TEMP")),
            high_temp_f=_whole(_number(row, "MAX TEMP")),
            wind_low_mph=_wind(row, "MIN WIND"),
            wind_low_direction=direction,
            wind_high_mph=_wind(row, "MAX WIND"),
            wind_high_direction=direction,
            snow_depth_in=_snow(row, "MAX SNOW"),
            lake_ice=_coded(row, "STILL WATER", WATER),
            stream_ice=_coded(row, "MOVING WATER", WATER),
            cloud_am=_coded(row, "AM CLOUD", CLOUD),
            cloud_pm=_coded(row, "PM CLOUD", CLOUD),
            precipitation_am=_precipitation(row, "AM"),
            precipitation_pm=_precipitation(row, "PM"),
        ),
    )


def _number(row: Row, column: str) -> Decimal | None:
    text = row.cells[column]
    if not text:
        return None
    try:
        value = Decimal(text)
    except InvalidOperation as err:
        raise row.error(f"{column} must be a number, got {text!r}") from err
    if not value.is_finite():
        raise row.error(f"{column} must be a number, got {text!r}")
    return value


def _whole(value: Decimal | None) -> int | None:
    return None if value is None else int(value.to_integral_value(rounding=ROUND_HALF_UP))


def _wind(row: Row, column: str) -> int | None:
    """None for a negative speed, which no reading can give."""
    value = _number(row, column)
    return None if value is None or value < 0 else _whole(value)


def _snow(row: Row, column: str) -> Decimal | None:
    value = _number(row, column)
    if value is not None and value < 0:
        raise row.error(f"{column} must be 0 or more, got {row.cells[column]!r}")
    return None if value is None else value.quantize(Decimal("0.01"))


def _coded(row: Row, column: str, codes: Mapping[str, str | None]) -> str | None:
    text = row.cells[column]
    if text.lower() not in codes:
        raise row.error(f"{column} has a value the loader doesn't know: {text!r}")
    return codes[text.lower()]


def _precipitation(row: Row, half: str) -> str | None:
    """The half day's precipitation from its rain and snow conditions; None when unknown."""
    rain = _fall_level(row, f"{half} RAIN COND NAMES")
    snow = _fall_level(row, f"{half} SNOW COND NAMES")
    falling = [
        (kind, level)
        for kind, level in (("rain", rain), ("snow", snow))
        if level is not None and level != "none"
    ]
    if len(falling) > 1:
        return "rain_and_snow"
    if falling:
        kind, level = falling[0]
        return f"{level}_{kind}"
    return "none" if rain == snow == "none" else None


def _fall_level(row: Row, column: str) -> str | None:
    """The heaviest level any party reported; None when no party knew.

    A cell lists every party's report, such as "Heavy,Light,None".
    """
    reports = [part.strip().lower() for part in row.cells[column].split(",") if part.strip()]
    unknown = [r for r in reports if r not in FALL_LEVELS and r != UNKNOWN_LEVEL]
    if unknown:
        raise row.error(f"{column} has a value the loader doesn't know: {row.cells[column]!r}")
    known = [r for r in reports if r in FALL_LEVELS]
    return max(known, key=FALL_LEVELS.index) if known else None


def _center(species_rows: Sequence[SpeciesRow], latest: int) -> LatLon:
    """The latest count's center, since a circle's recorded center can shift over the years."""
    rows = [r.row for r in species_rows if r.count_number == latest]
    places = {(row.cells["LATITUDE"], row.cells["LONGITUDE"]) for row in rows}
    if len(places) > 1:
        raise AudubonResultsError(f"count {latest} rows give different centers {sorted(places)}")
    return LatLon(
        lat=_coordinate(rows[0], "LATITUDE", 90), lon=_coordinate(rows[0], "LONGITUDE", 180)
    )


def _coordinate(row: Row, column: str, limit: int) -> float:
    value = _number(row, column)
    if value is None or not -limit <= value <= limit:
        raise row.error(f"{column} must be from -{limit} to {limit}, got {row.cells[column]!r}")
    return float(value)
