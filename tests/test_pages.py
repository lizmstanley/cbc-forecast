from datetime import date

import pytest
from conftest import CIRCLE_ID, read_fixture

from cbc_forecast.cbc_results.pages import (
    CountYearLink,
    PageFormatError,
    ReportedSpecies,
    parse_count_results,
    parse_count_year_links,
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
    ],
    ids=["count-week", "number", "date", "header", "table"],
)
def test_changed_results_page_is_a_format_error(old: str, new: str, message: str) -> None:
    html = read_fixture("count_2025.html").replace(old.encode(), new.encode(), 1)

    with pytest.raises(PageFormatError, match=message):
        parse_count_results(html, "url")
