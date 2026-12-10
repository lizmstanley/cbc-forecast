import csv
import io
import re
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from enum import Enum
from pathlib import Path

from cbc_forecast.cbc_results.load import (
    AudubonCircle,
    CircleResults,
    CountRecord,
    ResultsSource,
    SpeciesCount,
)
from cbc_forecast.cbc_results.names import current_name

# Count 1 was the 1900-1901 season, so count N starts in December of 1899 + N.
COUNT_NUMBER_OFFSET = 1899
YEAR_PATTERN = re.compile(r"(?P<year>[0-9]{4})\s*\[(?P<count>[0-9]+)\]")
US_DATE_PATTERN = re.compile(r"(?P<month>[0-9]{1,2})/(?P<day>[0-9]{1,2})/(?P<year>[0-9]{4})")
SPECIES_PATTERN = re.compile(r"(?P<name>.+?)\s*\[(?P<scientific>[^\]]+)\]")


class ReportKind(Enum):
    COUNT = "count report"
    SPECIES = "raw data species report"
    EFFORT = "raw data effort report"


# Matched after column_key(), so case and punctuation in the file's header don't matter.
REQUIRED_COLUMNS = {
    ReportKind.COUNT: (
        "COUNT NAME",
        "COUNT CODE",
        "YEAR",
        "COUNT DATE",
        "NUM PARTICIPANTS",
        "NUM HOURS",
        "SPECIES",
        "NUMBER",
    ),
    ReportKind.SPECIES: ("ABBREV", "NAME", "COUNT YR", "CNT DT", "COM NAME", "HOW MANY"),
    ReportKind.EFFORT: ("ABBREV", "COUNT YR", "FIELD COUNTERS", "HOURS"),
}


class AudubonFileError(ValueError):
    """One Audubon file is not shaped like a report the loader reads."""

    def __init__(self, path: Path, detail: str, row: int | None = None) -> None:
        where = str(path) if row is None else f"{path}, row {row}"
        super().__init__(f"Audubon file {where}: {detail}")
        self.path = path
        self.detail = detail
        self.row = row


class AudubonResultsError(ValueError):
    """The Audubon data disagrees with itself or doesn't make one circle's results."""

    def __init__(self, detail: str) -> None:
        super().__init__(f"Audubon data: {detail}")
        self.detail = detail


@dataclass(frozen=True)
class Row:
    path: Path
    number: int
    cells: Mapping[str, str]

    def error(self, detail: str) -> AudubonFileError:
        return AudubonFileError(self.path, detail, self.number)


@dataclass(frozen=True)
class Table:
    path: Path
    kind: ReportKind
    rows: tuple[Row, ...]


@dataclass(frozen=True)
class Effort:
    participants: int | None
    party_hours: Decimal | None


@dataclass(frozen=True)
class SpeciesRow:
    """One species row of a count report or raw species report.

    @param number: None when the row reports no number, so the species was not found.
    @param effort: the count's effort, which only a count report repeats on each row.
    """

    row: Row
    code: str
    circle_name: str
    count_number: int
    count_date: date | None
    reported_name: str
    scientific_name: str | None
    number: int | None
    effort: Effort | None


@dataclass(frozen=True)
class EffortRow:
    row: Row
    code: str
    count_number: int
    participants: int | None
    hours: Decimal | None


def read_audubon_files(paths: Sequence[Path], current_names: Mapping[str, str]) -> CircleResults:
    """One circle's results from the count report, or the raw data species report with its
    optional effort report.

    @param current_names: reported common name to current name.
    @raises AudubonFileError: a file is not a report the loader reads, or a value doesn't parse.
    @raises AudubonResultsError: the files mix report kinds, circles, or disagree on a count.
    """
    if len({path.resolve() for path in paths}) < len(paths):
        raise AudubonResultsError("a file is passed more than once")
    tables = [read_table(path) for path in paths]
    kinds = {table.kind for table in tables}
    if ReportKind.COUNT in kinds and len(kinds) > 1:
        raise AudubonResultsError("load a count report or raw data reports, not both")
    if kinds == {ReportKind.EFFORT}:
        raise AudubonResultsError("an effort report needs the raw data species report too")
    species_rows = [
        species_row(table.kind, row)
        for table in tables
        if table.kind is not ReportKind.EFFORT
        for row in table.rows
    ]
    effort_rows = [
        effort_row(row) for table in tables if table.kind is ReportKind.EFFORT for row in table.rows
    ]
    accessed_on = max(modified_on(path) for path in paths)
    return circle_results(species_rows, effort_rows, current_names, accessed_on)


def circle_results(
    species_rows: Sequence[SpeciesRow],
    effort_rows: Sequence[EffortRow],
    current_names: Mapping[str, str],
    accessed_on: date | None,
) -> CircleResults:
    """One circle's results from its parsed rows; the center is left for the caller.

    @param current_names: reported common name to current name.
    @param accessed_on: the date of the Audubon files the rows came from; None for the
        compiler's own report files.
    @raises AudubonResultsError: the rows hold more than one circle or disagree on a count.
    """
    code = _circle_code(species_rows, effort_rows)
    counts = _counts(species_rows, effort_rows, current_names)
    if not counts:
        raise AudubonResultsError("no species row reports a number")
    latest = max(r.count_number for r in species_rows if r.number is not None)
    return CircleResults(
        circle=AudubonCircle(code),
        name=next(r.circle_name for r in species_rows if r.count_number == latest),
        counts=counts,
        unmapped_names=frozenset(
            s.reported_name
            for c in counts
            for s in c.species
            if current_name(s.reported_name, current_names) is None
        ),
        approximate_participants=frozenset(),
        center=None,
        accessed_on=accessed_on,
    )


def modified_on(path: Path) -> date:
    """The local day the file was last changed, in the local time a zip entry's date is in."""
    return datetime.fromtimestamp(path.stat().st_mtime, UTC).astimezone().date()


def read_table(path: Path) -> Table:
    """The file's rows below its header row, keeping only the columns its kind needs.

    Lines above the header, such as a title, are skipped, and so are blank rows.
    """
    lines = list(csv.reader(io.StringIO(_decode(path))))
    for index, header in enumerate(lines):
        columns = [column_key(cell) for cell in header]
        kind = next((k for k, need in REQUIRED_COLUMNS.items() if set(need) <= set(columns)), None)
        if kind is None:
            continue
        positions = {name: columns.index(name) for name in REQUIRED_COLUMNS[kind]}
        repeated = [name for name in positions if columns.count(name) > 1]
        if repeated:
            raise AudubonFileError(path, f"header repeats columns {repeated}", index + 1)
        return Table(path, kind, tuple(_rows(path, lines, index + 1, positions)))
    needs = "; ".join(f"{k.value}: {', '.join(need)}" for k, need in REQUIRED_COLUMNS.items())
    raise AudubonFileError(path, f"no header row with the columns of a report ({needs})")


def _decode(path: Path) -> str:
    data = path.read_bytes()
    # Files saved from Excel on Windows are often Windows-1252, not UTF-8.
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise AudubonFileError(path, "not UTF-8 or Windows-1252 text")


def column_key(cell: str) -> str:
    return re.sub(r"[^A-Z0-9]+", " ", cell.upper()).strip()


def _rows(
    path: Path, lines: Sequence[Sequence[str]], start: int, positions: Mapping[str, int]
) -> Iterator[Row]:
    for index in range(start, len(lines)):
        cells = lines[index]
        if not any(cell.strip() for cell in cells):
            continue
        yield Row(
            path,
            index + 1,
            {name: cells[i].strip() if i < len(cells) else "" for name, i in positions.items()},
        )


def species_row(kind: ReportKind, row: Row) -> SpeciesRow:
    """@raises AudubonFileError: a required cell is blank or a value doesn't parse."""
    cells = row.cells
    if kind is ReportKind.SPECIES:
        return SpeciesRow(
            row=row,
            code=_required(row, "ABBREV"),
            circle_name=_required(row, "NAME"),
            count_number=cbc_count_number(row, "COUNT YR"),
            count_date=_count_date(row, "CNT DT"),
            reported_name=_required(row, "COM NAME"),
            # Only the full download's species report gives a scientific name.
            scientific_name=cells.get("SCI NAME") or None,
            number=_whole_number(row, "HOW MANY"),
            effort=None,
        )
    species = SPECIES_PATTERN.fullmatch(_required(row, "SPECIES"))
    return SpeciesRow(
        row=row,
        code=_required(row, "COUNT CODE"),
        circle_name=_required(row, "COUNT NAME"),
        count_number=_count_year_cell(row),
        count_date=_count_date(row, "COUNT DATE"),
        reported_name=cells["SPECIES"] if species is None else species["name"],
        scientific_name=None if species is None else species["scientific"],
        number=_whole_number(row, "NUMBER"),
        effort=Effort(
            participants=_whole_number(row, "NUM PARTICIPANTS") or None,
            party_hours=_hours(row, "NUM HOURS"),
        ),
    )


def effort_row(row: Row) -> EffortRow:
    """@raises AudubonFileError: a required cell is blank or a value doesn't parse."""
    return EffortRow(
        row=row,
        code=_required(row, "ABBREV"),
        count_number=cbc_count_number(row, "COUNT YR"),
        participants=_whole_number(row, "FIELD COUNTERS") or None,
        hours=_hours(row, "HOURS"),
    )


def _circle_code(species_rows: Sequence[SpeciesRow], effort_rows: Sequence[EffortRow]) -> str:
    codes = {r.code for r in species_rows} | {r.code for r in effort_rows}
    if len(codes) != 1:
        raise AudubonResultsError(f"rows for circles {sorted(codes)}; keep only your circle's rows")
    return codes.pop()


def _counts(
    species_rows: Sequence[SpeciesRow],
    effort_rows: Sequence[EffortRow],
    current_names: Mapping[str, str],
) -> tuple[CountRecord, ...]:
    rows_by_count: defaultdict[int, list[SpeciesRow]] = defaultdict(list)
    for row in species_rows:
        rows_by_count[row.count_number].append(row)
    efforts = _effort_report_by_count(effort_rows)
    unmatched = sorted(efforts.keys() - rows_by_count.keys())
    if unmatched:
        raise AudubonResultsError(f"effort for counts {unmatched} has no species rows")
    counts = (
        _count(number, rows, efforts.get(number), current_names)
        for number, rows in sorted(rows_by_count.items())
    )
    # A count whose rows all lack a number found nothing to load.
    return tuple(count for count in counts if count.species)


def _count(
    count_number: int,
    rows: Sequence[SpeciesRow],
    effort_report: Effort | None,
    current_names: Mapping[str, str],
) -> CountRecord:
    count_year = COUNT_NUMBER_OFFSET + count_number
    count_date = _agreed(count_number, "dates", {r.count_date for r in rows})
    if count_date is not None and count_date.year not in (count_year, count_year + 1):
        raise AudubonResultsError(
            f"count {count_number} ({count_year}) is dated {count_date.isoformat()}"
        )
    effort = effort_report or _agreed(count_number, "efforts", {r.effort for r in rows})
    found = [r for r in rows if r.number is not None]
    names = Counter(r.reported_name for r in found)
    repeated = sorted(name for name, times in names.items() if times > 1)
    if repeated:
        raise AudubonResultsError(f"count {count_number} lists {repeated} more than once")
    return CountRecord(
        source=ResultsSource.AUDUBON,
        count_number=count_number,
        count_year=count_year,
        count_date=count_date,
        participants=None if effort is None else effort.participants,
        party_hours=None if effort is None else effort.party_hours,
        species=tuple(_species_count(r, current_names) for r in found),
    )


def _effort_report_by_count(rows: Sequence[EffortRow]) -> dict[int, Effort]:
    """Each count's effort: participants repeat on each transportation row, and the rows'
    hours add up to party hours."""
    rows_by_count: defaultdict[int, list[EffortRow]] = defaultdict(list)
    for row in rows:
        rows_by_count[row.count_number].append(row)
    return {
        number: _reported_effort(number, count_rows) for number, count_rows in rows_by_count.items()
    }


def _reported_effort(count_number: int, rows: Sequence[EffortRow]) -> Effort:
    # Hours add up, so the same count from two files would double them.
    paths = sorted({str(r.row.path) for r in rows})
    if len(paths) > 1:
        raise AudubonResultsError(f"count {count_number} has effort in more than one file {paths}")
    hours = [r.hours for r in rows if r.hours is not None]
    return Effort(
        participants=_agreed(count_number, "field counters", {r.participants for r in rows}),
        party_hours=sum(hours, Decimal(0)) if hours else None,
    )


def _agreed[T](count_number: int, what: str, values: set[T]) -> T:
    if len(values) != 1:
        shown = sorted(str(value) for value in values)
        raise AudubonResultsError(f"count {count_number} rows give different {what}: {shown}")
    return next(iter(values))


def _species_count(row: SpeciesRow, current_names: Mapping[str, str]) -> SpeciesCount:
    # Audubon reports 0 for a species seen in count week but not on count day.
    is_count_week = row.number == 0
    return SpeciesCount(
        reported_name=row.reported_name,
        scientific_name=row.scientific_name,
        species=current_name(row.reported_name, current_names) or row.reported_name,
        number_seen=None if is_count_week else row.number,
        is_count_week=is_count_week,
        mou_bird_id=None,
        mou_status=None,
    )


def _required(row: Row, column: str) -> str:
    value = row.cells[column]
    if not value:
        raise row.error(f"{column} is blank")
    return value


def cbc_count_number(row: Row, column: str) -> int:
    number = _whole_number(row, column)
    if not number:
        raise row.error(f"{column} must be a CBC count number, got {row.cells[column]!r}")
    return number


def _count_year_cell(row: Row) -> int:
    text = row.cells["YEAR"]
    match = YEAR_PATTERN.fullmatch(text)
    if match is None:
        raise row.error(f"YEAR must look like '2023 [124]', got {text!r}")
    count_number = int(match["count"])
    if int(match["year"]) != COUNT_NUMBER_OFFSET + count_number:
        raise row.error(f"YEAR {text!r} pairs a year with another count number")
    return count_number


def _count_date(row: Row, column: str) -> date | None:
    text = row.cells[column]
    if not text:
        return None
    # The raw data report adds the start time, which the count date doesn't need.
    day = re.split(r"[ T]", text, maxsplit=1)[0]
    us_date = US_DATE_PATTERN.fullmatch(day)
    try:
        if us_date is not None:
            return date(int(us_date["year"]), int(us_date["month"]), int(us_date["day"]))
        return date.fromisoformat(day)
    except ValueError as err:
        raise row.error(f"{column} must be a date, got {text!r}") from err


def _whole_number(row: Row, column: str) -> int | None:
    value = _decimal(row, column)
    if value is not None and value != value.to_integral_value():
        raise row.error(f"{column} must be a whole number, got {row.cells[column]!r}")
    return None if value is None else int(value)


def _hours(row: Row, column: str) -> Decimal | None:
    """None for blank or 0, the way a count with no hours recorded shows."""
    return _decimal(row, column) or None


def _decimal(row: Row, column: str) -> Decimal | None:
    text = row.cells[column].replace(",", "")
    if not text:
        return None
    try:
        value = Decimal(text)
    except InvalidOperation as err:
        raise row.error(f"{column} must be a number, got {row.cells[column]!r}") from err
    if not value.is_finite() or value < 0:
        raise row.error(f"{column} must be a number 0 or more, got {row.cells[column]!r}")
    return value
