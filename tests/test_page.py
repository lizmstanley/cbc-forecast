import re
from dataclasses import replace
from datetime import date
from pathlib import Path

from test_report import (
    FORECAST,
    FOUND,
    OUTLOOK,
    SPECIES,
    WITH_EBIRD,
    WITH_PUSHES,
    WITH_WHEN_FOUND,
)

from cbc_forecast.cbc_results.load import ResultsSource
from cbc_forecast.forecast.discussion import note
from cbc_forecast.forecast.files import write_forecast
from cbc_forecast.forecast.page import to_html

AUDUBON = replace(
    FORECAST,
    count_sources=(ResultsSource.AUDUBON,),
    audubon_accessed_on=date(2026, 2, 5),
    mou_statuses={},
    worth_noting=note(SPECIES, None, FOUND, 2.0999, None, {}),
)


def _band_rows(page: str, heading: str) -> list[str]:
    """The species names in the table under a band heading, in order."""
    section = page.split(f"<h2>{heading}</h2>", 1)[1].split("</section>", 1)[0]
    return [name.strip() for name in re.findall(r'<th scope="row">([^<]+)', section)]


def test_the_page_shows_every_section_in_the_site_s_order() -> None:
    page = to_html(replace(WITH_EBIRD, outlook=OUTLOOK))

    headings = re.findall(r"<h[23]>([^<]+)</h[23]>", page)
    assert headings == [
        "Expected species total: 2",
        "Count-day weather",
        "This year&#x27;s weather",
        "General birding knowledge",
        "Turnout",
        "Worth noting",
        "Likely (70% or more)",
        "Possible (30% to 70%)",
        "Long shots (5% to 30%)",
        "Reading the tables",
        "How it works",
        "Sources",
    ]
    assert "<title>CBC Forecast: Example Lake, 2026-12-19</title>" in page
    assert "Likely <strong>0 to 8</strong> species. The last 10 counts averaged 2." in page
    assert "Smews push south this winter." in page


def test_species_tables_are_collapsed_by_band_and_leave_out_species_under_5_percent() -> None:
    page = to_html(WITH_EBIRD)

    assert _band_rows(page, "Likely (70% or more)") == ["Mallard", "Snowy Owl"]
    assert _band_rows(page, "Possible (30% to 70%)") == ["Smew"]
    assert _band_rows(page, "Long shots (5% to 30%)") == ["Gadwall"]
    assert page.count("<details>") == 3
    assert "Ross" not in page
    assert '<td class="num">30%</td><td>2 (0 to 10)</td><td>Yes</td>' in page
    assert 'Smew <span class="mark">rare</span>' in page


def test_a_band_with_no_species_says_so_without_a_table() -> None:
    page = to_html(replace(FORECAST, species=SPECIES[:2]))

    section = page.split("<h2>Long shots (5% to 30%)</h2>", 1)[1].split("</section>", 1)[0]
    assert "<p>None this year.</p>" in section
    assert "<table>" not in section


def test_dynamic_text_is_escaped() -> None:
    hostile = '<script>alert("x")</script> & Co'
    species = (replace(SPECIES[0], species=hostile), *SPECIES[1:])
    page = to_html(replace(FORECAST, circle_name=hostile, species=species))

    assert "<script" not in page
    assert "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt; &amp; Co" in page


def test_the_page_loads_nothing_from_outside_itself() -> None:
    page = to_html(replace(WITH_EBIRD, outlook=OUTLOOK))

    for reference in ("<script", "<link", "<img", "<iframe", " src=", "@import", "url("):
        assert reference not in page


def test_an_audubon_circle_carries_audubon_s_credit_line_and_both_links() -> None:
    page = to_html(AUDUBON)

    assert (
        "CBC data assets are provided by the"
        ' <a href="https://www.audubon.org">National Audubon Society</a> and through the'
        " generous efforts of Birds Canada and countless volunteers across the Western"
        " Hemisphere."
    ) in page
    assert (
        '(<a href="https://www.audubon.org">https://www.audubon.org</a>,'
        ' <a href="https://www.christmasbirdcount.org">https://www.christmasbirdcount.org</a>)'
    ) in page
    assert (
        'Available <a href="https://www.christmasbirdcount.org">'
        "https://www.christmasbirdcount.org</a> [February 5, 2026]"
    ) in page
    assert "MOU" not in page


def test_write_forecast_writes_the_page_next_to_the_json_and_markdown(tmp_path: Path) -> None:
    json_path, markdown_path, html_path = write_forecast(tmp_path, FORECAST)

    assert [p.name for p in (json_path, markdown_path, html_path)] == [
        "2026-12-19.json",
        "2026-12-19.md",
        "2026-12-19.html",
    ]
    assert html_path.read_text(encoding="utf-8") == to_html(FORECAST)


def test_weather_pushes_follow_the_species_tables_collapsed() -> None:
    page = to_html(WITH_PUSHES)

    headings = re.findall(r"<h2>([^<]+)</h2>", page)
    pushes = headings.index("How this year&#x27;s weather moves each species")
    assert headings[pushes - 1] == "Long shots (5% to 30%)"
    assert headings[pushes + 1] == "Reading the tables"
    section = page.split("moves each species</h2>", 1)[1].split("</section>", 1)[0]
    assert "<summary>Show 2 species</summary>" in section
    assert (
        "<li>Mallard: high 62% not 55% (clear), about 40 not 25; snow depth 62% not 60%,"
        " about 40 not 41.</li>"
    ) in section


def test_without_pushes_the_page_has_no_weather_push_section() -> None:
    assert "moves each species" not in to_html(FORECAST)


def test_the_key_says_when_found_only_when_the_tables_show_numbers_when_found() -> None:
    assert "when it finds the species" in to_html(WITH_WHEN_FOUND)
    assert "when found" not in to_html(FORECAST)
