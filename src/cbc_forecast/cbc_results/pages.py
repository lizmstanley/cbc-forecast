import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from urllib.parse import parse_qs, urlsplit

from bs4 import BeautifulSoup, Tag

MOU_CBC_URL = "https://moumn.org/CBC/"
UNKNOWN_DATE = "0000-00-00"
HEADER_PATTERN = re.compile(r"(?P<year>\d{4}) Christmas Bird Count - (?P<circle>.+)")
BIRD_ID_PATTERN = re.compile(r"birds\.php\?bid=(?P<bid>[0-9]+)$")
NUMBER_PATTERN = re.compile(r"[0-9]{1,3}(,[0-9]{3})*|[0-9]+")
YEAR_PATTERN = re.compile(r"[0-9]{4}")
COUNT_CELL = "count"


class MouStatus(StrEnum):
    """How the MOU's species table marks a species in a count year, as its legend names them."""

    PLAIN = "plain"
    OCCASIONAL = "occasional"
    RARE = "rare"
    FIRST = "first"


STATUS_CLASSES = {
    frozenset(): MouStatus.PLAIN,
    frozenset({"occ"}): MouStatus.OCCASIONAL,
    frozenset({"rare"}): MouStatus.RARE,
    frozenset({"first"}): MouStatus.FIRST,
}


class PageFormatError(ValueError):
    """A MOU page no longer has the structure the parser expects."""

    def __init__(self, url: str, detail: str) -> None:
        super().__init__(f"MOU page {url}: {detail}")
        self.url = url
        self.detail = detail


@dataclass(frozen=True)
class CountYearLink:
    count_number: int
    year: int


@dataclass(frozen=True)
class ReportedSpecies:
    mou_bird_id: int
    common_name: str
    scientific_name: str
    number_seen: int | None
    is_count_week: bool


@dataclass(frozen=True)
class TableSpecies:
    """One species row of a circle's all-years species table.

    @param number_by_year: every count year with a value; a species the count week found
        shows 0.
    @param status_by_year: the MOU's mark for each year in `number_by_year`.
    """

    common_name: str
    number_by_year: Mapping[int, int]
    status_by_year: Mapping[int, MouStatus]


@dataclass(frozen=True)
class CountResults:
    circle_name: str
    year: int
    count_date: date | None
    species: tuple[ReportedSpecies, ...]


def circle_url(circle_id: int) -> str:
    return f"{MOU_CBC_URL}locations.php?cid={circle_id}"


def count_results_url(circle_id: int, count_number: int) -> str:
    return f"{MOU_CBC_URL}count_data.php?cid={circle_id}&cy={count_number}"


def species_table_url(circle_id: int) -> str:
    return f"{MOU_CBC_URL}birds_table.php?cid={circle_id}"


def parse_count_year_links(html: bytes, circle_id: int) -> tuple[CountYearLink, ...]:
    """Each count year the circle page links to, oldest first."""
    soup = BeautifulSoup(html, "html.parser")
    links = []
    for anchor in soup.find_all("a", href=re.compile(r"^count_data\.php\?")):
        query = parse_qs(urlsplit(str(anchor["href"])).query)
        if query.get("cid") != [str(circle_id)]:
            continue
        links.append(CountYearLink(int(query["cy"][0]), int(anchor.get_text(strip=True))))
    if not links:
        raise PageFormatError(circle_url(circle_id), "no count year links")
    return tuple(sorted(set(links), key=lambda link: link.count_number))


def parse_count_results(html: bytes, url: str) -> CountResults:
    soup = BeautifulSoup(html, "html.parser")
    header = soup.find("h2", class_="hBeige")
    if header is None:
        raise PageFormatError(url, "no results header")
    title, _, date_text = header.get_text("\n", strip=True).partition("\n")
    match = HEADER_PATTERN.fullmatch(title)
    if match is None:
        raise PageFormatError(url, f"unexpected header {title!r}")
    table = soup.find("table", class_="tableBeige")
    if table is None:
        raise PageFormatError(url, "no results table")
    species = tuple(
        _parse_species_row(row, url)
        for row in table.find_all("tr")
        if "tableBeigeRowHeader" not in (row.get("class") or [])
    )
    _require_unique_names([s.common_name for s in species], url)
    return CountResults(
        circle_name=match["circle"],
        year=int(match["year"]),
        count_date=_parse_count_date(date_text, url),
        species=species,
    )


def parse_species_table(html: bytes, url: str) -> tuple[TableSpecies, ...]:
    """Each species row of the all-years table, with its number for each year it has one."""
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table")
    rows = table.find_all("tr", recursive=False) if table else []
    if not rows:
        raise PageFormatError(url, "no species table")
    header, *body = rows
    columns = header.find_all(["th", "td"], recursive=False)
    years = _column_years(columns, url)
    species = tuple(
        _parse_table_row(cells, len(columns), years, url)
        for row in body
        if _is_species_row(cells := row.find_all("td", recursive=False))
    )
    _require_unique_names([s.common_name for s in species], url)
    return species


def _require_unique_names(names: list[str], url: str) -> None:
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise PageFormatError(url, f"species listed more than once: {', '.join(repeated)}")


def _column_years(columns: list[Tag], url: str) -> dict[int, int]:
    years: dict[int, int] = {}
    for column, cell in enumerate(columns):
        label = cell.find("b")
        text = label.get_text(strip=True) if label is not None else ""
        if not YEAR_PATTERN.fullmatch(text):
            continue
        if int(text) in years.values():
            raise PageFormatError(url, f"species table header repeats year {text}")
        years[column] = int(text)
    if not years:
        raise PageFormatError(url, "species table header has no year columns")
    return years


def _is_species_row(cells: list[Tag]) -> bool:
    return any("species" in (cell.get("class") or []) for cell in cells)


def _parse_table_row(
    cells: list[Tag], width: int, years: Mapping[int, int], url: str
) -> TableSpecies:
    name_cell = next(cell for cell in cells if "species" in (cell.get("class") or []))
    name = name_cell.get_text(strip=True)
    if len(cells) != width:
        raise PageFormatError(
            url, f"species table row for {name!r} has {len(cells)} cells, header has {width}"
        )
    recorded = {
        year: cells[column] for column, year in years.items() if cells[column].get_text(strip=True)
    }
    return TableSpecies(
        common_name=name,
        number_by_year={
            year: _parse_number(cell.get_text(strip=True), url) for year, cell in recorded.items()
        },
        status_by_year={year: _parse_status(cell, url) for year, cell in recorded.items()},
    )


def _parse_status(cell: Tag, url: str) -> MouStatus:
    classes = frozenset(cell.get("class") or [])
    status = STATUS_CLASSES.get(classes - {COUNT_CELL}) if COUNT_CELL in classes else None
    if status is None:
        raise PageFormatError(url, f"unexpected species cell class {sorted(classes)}")
    return status


def _parse_count_date(text: str, url: str) -> date | None:
    if text == UNKNOWN_DATE:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError as err:
        raise PageFormatError(url, f"unexpected count date {text!r}") from err


def _parse_species_row(row: Tag, url: str) -> ReportedSpecies:
    cells = row.find_all("td", recursive=False)
    if len(cells) != 4:
        raise PageFormatError(url, f"species row has {len(cells)} cells, expected 4")
    bird_cell, number_cell, count_week_cell, _notes = cells
    anchor = bird_cell.find("a")
    scientific = bird_cell.find("em")
    bird_id = BIRD_ID_PATTERN.search(str(anchor["href"])) if anchor else None
    if anchor is None or scientific is None or bird_id is None:
        raise PageFormatError(url, f"unexpected bird cell {bird_cell.get_text(' ', strip=True)!r}")
    is_count_week = _parse_count_week(count_week_cell.get_text(strip=True), url)
    number_seen = _parse_number(number_cell.get_text(strip=True), url)
    return ReportedSpecies(
        mou_bird_id=int(bird_id["bid"]),
        common_name=anchor.get_text(strip=True),
        scientific_name=scientific.get_text(strip=True),
        # The page shows 0 for a species seen only in count week; it was not counted.
        number_seen=None if is_count_week and number_seen == 0 else number_seen,
        is_count_week=is_count_week,
    )


def _parse_count_week(text: str, url: str) -> bool:
    if text not in ("", "Yes"):
        raise PageFormatError(url, f"unexpected count week value {text!r}")
    return text == "Yes"


def _parse_number(text: str, url: str) -> int:
    if NUMBER_PATTERN.fullmatch(text) is None:
        raise PageFormatError(url, f"unexpected number seen {text!r}")
    return int(text.replace(",", ""))
