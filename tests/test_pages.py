from datetime import date

import pytest
from conftest import CIRCLE_ID, read_fixture

from cbc_forecast.cbc_results.pages import (
    CountYearLink,
    MouStatus,
    PageFormatError,
    ReportedSpecies,
    TableSpecies,
    parse_count_results,
    parse_count_year_links,
    parse_species_table,
)


def test_count_year_links_are_this_circles_years_oldest_first() -> None:
    links = parse_count_year_links(read_fixture("locations.html"), CIRCLE_ID)

    assert links == (CountYearLink(124, 2023), CountYearLink(125, 2024), CountYearLink(126, 2025))


def test_circle_page_without_count_year_links_is_a_format_error() -> None:
    with pytest.raises(PageFormatError, match="no count year links"):
        parse_count_year_links(b"<html><body>Not found</body></html>", CIRCLE_ID)


def test_results_page_decodes_by_its_declared_charset() -> None:
    html = (
        read_fixture("count_2025.html")
        .replace(b"<head>", b'<head><meta http-equiv="content-type" content="charset=iso-8859-1">')
        .replace(b"Example Lake", "Lac qui Parlé".encode())
    )

    # UTF-8 bytes read as the declared Latin-1, so a decoder that guessed UTF-8 would fail here.
    assert parse_count_results(html, "url").circle_name == "Lac qui ParlÃ©"


def test_count_results_read_header_and_species_rows() -> None:
    results = parse_count_results(read_fixture("count_2024.html"), "url")

    assert results.circle_name == "Example Lake"
    assert results.year == 2024
    assert results.count_date == date(2024, 12, 21)
    assert results.species == (
        ReportedSpecies(1065, "Canada Goose", "Branta canadensis", 1250, is_count_week=False),
        ReportedSpecies(1125, "Mallard", "Anas platyrhynchos", 3, is_count_week=False),
        ReportedSpecies(80065, "Redpoll", "Acanthis flammea", 4, is_count_week=False),
    )


def test_count_week_species_has_no_number_seen() -> None:
    results = parse_count_results(read_fixture("count_2025.html"), "url")

    gadwall = next(s for s in results.species if s.common_name == "Gadwall")
    assert gadwall.number_seen is None
    assert gadwall.is_count_week


def test_unknown_count_date_is_none() -> None:
    results = parse_count_results(read_fixture("count_2023.html"), "url")

    assert results.count_date is None


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("<td>Yes</td>", "<td>CW</td>", "unexpected count week value 'CW'"),
        ("<td>7</td>", "<td>7+</td>", "unexpected number seen '7\\+'"),
        ("2025-12-20", "Dec 20", "unexpected count date 'Dec 20'"),
        ("2025 Christmas", "2025 Spring", "unexpected header"),
        ('class="tableBeige"', 'class="other"', "no results table"),
        (">Gadwall<", ">Mallard<", "species listed more than once: Mallard"),
    ],
    ids=["count-week", "number", "date", "header", "table", "duplicate"],
)
def test_changed_results_page_is_a_format_error(old: str, new: str, message: str) -> None:
    html = read_fixture("count_2025.html").replace(old.encode(), new.encode(), 1)

    with pytest.raises(PageFormatError, match=message):
        parse_count_results(html, "url")


def test_species_table_maps_each_cell_to_its_header_year() -> None:
    species = parse_species_table(read_fixture("birds_table.html"), "url")

    # The 2026 column has no count yet, and the totals row is not a species.
    assert species == (
        TableSpecies(
            "Canada Goose",
            {2024: 1250, 2023: 120},
            {2024: MouStatus.PLAIN, 2023: MouStatus.PLAIN},
        ),
        TableSpecies("Redpoll (Hoary)", {2023: 0}, {2023: MouStatus.OCCASIONAL}),
        TableSpecies("Mallard", {2025: 7, 2024: 3}, {2025: MouStatus.PLAIN, 2024: MouStatus.PLAIN}),
        TableSpecies("Redpoll", {2024: 4}, {2024: MouStatus.RARE}),
        TableSpecies("Gadwall", {2025: 0}, {2025: MouStatus.OCCASIONAL}),
        TableSpecies("Example Warbler", {2025: 1}, {2025: MouStatus.FIRST}),
    )


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("<b>", "<i>", "header has no year columns"),
        ("Mallard</td><td></td>", "Mallard</td>", "row for 'Mallard' has 5 cells, header has 6"),
        (">1250<", ">1250+<", "unexpected number seen '1250\\+'"),
        (">Redpoll<", ">Mallard<", "species listed more than once: Mallard"),
        ("<b>2026</b>", "<b>2025</b>", "header repeats year 2025"),
        ("<table", "<div", "no species table"),
        ('"count first"', '"count vagrant"', "unexpected species cell class"),
        ('class="count">1250', 'class="total">1250', "unexpected species cell class"),
    ],
    ids=[
        "header",
        "row-width",
        "number",
        "duplicate",
        "repeated-year",
        "table",
        "unknown-mark",
        "no-count-class",
    ],
)
def test_changed_species_table_is_a_format_error(old: str, new: str, message: str) -> None:
    html = read_fixture("birds_table.html").replace(old.encode(), new.encode())

    with pytest.raises(PageFormatError, match=message):
        parse_species_table(html, "url")
