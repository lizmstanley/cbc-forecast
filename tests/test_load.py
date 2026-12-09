from dataclasses import replace

import pytest
from conftest import (
    CIRCLE_ID,
    COUNT_2025,
    GOOSE_CHART,
    MALLARD_CHART,
    NOT_ENOUGH_VALUES_SVG,
    SPECIES_TABLE,
    WARBLER_CHART,
    WEATHER_SUMMARY,
    FixtureFetcher,
    read_fixture,
)

from cbc_forecast.cbc_results.chart import ChartFormatError
from cbc_forecast.cbc_results.load import (
    ParticipantMismatchError,
    Participants,
    SpeciesTableMismatchError,
    fetch_circle_results,
    per_count_participants,
)
from cbc_forecast.cbc_results.names import load_current_names
from cbc_forecast.cbc_results.pages import MouStatus, PageFormatError
from cbc_forecast.count_weather.codes import load_weather_codes
from cbc_forecast.count_weather.page import Measurements

CURRENT_NAMES = {
    "Canada Goose": "Canada Goose",
    "Mallard": "Mallard",
    "Gadwall": "Gadwall",
    "Redpoll": "Redpoll",
    "Redpoll (Hoary)": "Redpoll",
}
WEATHER_CODES = load_weather_codes()
PLACEHOLDER = Measurements(0, 0, 0, None, 0, None, None, None, None, None, None, None, None)
RECORDED = replace(PLACEHOLDER, low_temp_f=29, high_temp_f=40)
OTHER_RECORDED = replace(PLACEHOLDER, low_temp_f=12, high_temp_f=22)


def test_participants_come_from_the_fewest_charts_that_cover_every_year(
    fixture_fetcher: FixtureFetcher,
) -> None:
    results = fetch_circle_results(fixture_fetcher, CIRCLE_ID, CURRENT_NAMES, WEATHER_CODES)

    # Goose and Mallard each cover two years; Goose has the lower bird id, so it goes first
    # and Mallard fills 2025. The Redpoll and Warbler charts are never needed.
    assert [url for url in fixture_fetcher.requested if "count_specific" in url] == [
        GOOSE_CHART,
        MALLARD_CHART,
    ]
    # The chart shows 0 participants for 2023, which loads as unknown. The weather summary
    # lists 2024 twice plus a placeholder and 2025 twice with different values, so each is
    # halved and approximate.
    assert {c.count_year: c.participants for c in results.counts} == {
        2023: None,
        2024: 22,
        2025: 26,
    }
    assert results.approximate_participants == {2024, 2025}


def test_results_keep_each_count_and_map_species_names(fixture_fetcher: FixtureFetcher) -> None:
    results = fetch_circle_results(fixture_fetcher, CIRCLE_ID, CURRENT_NAMES, WEATHER_CODES)

    assert results.name == "Example Lake"
    assert [(c.count_number, c.count_year) for c in results.counts] == [
        (124, 2023),
        (125, 2024),
        (126, 2025),
    ]
    first = results.counts[0]
    assert [(s.reported_name, s.species) for s in first.species] == [
        ("Canada Goose", "Canada Goose"),
        ("Redpoll (Hoary)", "Redpoll"),
    ]
    assert results.unmapped_names == {"Example Warbler"}
    warbler = next(s for s in results.counts[2].species if s.mou_bird_id == 9999)
    assert warbler.species == "Example Warbler"


def test_charts_that_disagree_on_a_year_fail_naming_the_year() -> None:
    disagreeing = read_fixture("chart_mallard.svg").replace(b"M140 310.01", b"M140 308")
    fetcher = FixtureFetcher({MALLARD_CHART: disagreeing})

    with pytest.raises(ParticipantMismatchError, match="2024 decode to 45 and 46") as error:
        fetch_circle_results(fetcher, CIRCLE_ID, CURRENT_NAMES, WEATHER_CODES)

    assert error.value.year == 2024


def test_committed_name_mapping_folds_forms_into_their_species() -> None:
    names = load_current_names()

    assert names["Redpoll (Hoary)"] == "Redpoll"
    assert names["Dark-eyed Junco (Oregon)"] == "Dark-eyed Junco"
    assert names["Mallard"] == "Mallard"


def test_year_no_chart_covers_loads_without_participants() -> None:
    fetcher = FixtureFetcher({MALLARD_CHART: NOT_ENOUGH_VALUES_SVG})

    results = fetch_circle_results(fetcher, CIRCLE_ID, CURRENT_NAMES, WEATHER_CODES)

    assert results.counts[2].participants is None
    # The Warbler is the only other species counted in 2025, in just that year.
    assert WARBLER_CHART not in fetcher.requested


def test_chart_plotting_a_year_with_no_published_results_fails() -> None:
    shifted = read_fixture("chart_mallard.svg").replace(
        b"M140 310.01L150 296", b"M150 310.01L160 296"
    )
    fetcher = FixtureFetcher({MALLARD_CHART: shifted})

    with pytest.raises(ChartFormatError, match=r"plots years with no published results \[2026\]"):
        fetch_circle_results(fetcher, CIRCLE_ID, CURRENT_NAMES, WEATHER_CODES)


def test_results_page_for_another_year_than_its_link_fails() -> None:
    fetcher = FixtureFetcher({COUNT_2025: read_fixture("count_2024.html")})

    with pytest.raises(PageFormatError, match="shows year 2024, circle page links it as 2025"):
        fetch_circle_results(fetcher, CIRCLE_ID, CURRENT_NAMES, WEATHER_CODES)


def test_each_species_row_takes_its_years_mark_from_the_species_table(
    fixture_fetcher: FixtureFetcher,
) -> None:
    results = fetch_circle_results(fixture_fetcher, CIRCLE_ID, CURRENT_NAMES, WEATHER_CODES)

    assert {
        (c.count_year, s.reported_name): s.mou_status for c in results.counts for s in c.species
    } == {
        (2023, "Canada Goose"): MouStatus.PLAIN,
        (2023, "Redpoll (Hoary)"): MouStatus.OCCASIONAL,
        (2024, "Canada Goose"): MouStatus.PLAIN,
        (2024, "Mallard"): MouStatus.PLAIN,
        (2024, "Redpoll"): MouStatus.RARE,
        (2025, "Mallard"): MouStatus.PLAIN,
        (2025, "Gadwall"): MouStatus.OCCASIONAL,
        (2025, "Example Warbler"): MouStatus.FIRST,
    }


@pytest.mark.parametrize(
    ("entries", "expected"),
    [
        ((), Participants({2018: 142}, frozenset())),
        ((RECORDED,), Participants({2018: 142}, frozenset())),
        ((RECORDED, RECORDED), Participants({2018: 71}, frozenset())),
        ((RECORDED, PLACEHOLDER, PLACEHOLDER), Participants({2018: 142}, frozenset({2018}))),
        ((PLACEHOLDER, PLACEHOLDER), Participants({2018: 142}, frozenset({2018}))),
        ((RECORDED, OTHER_RECORDED), Participants({2018: 71}, frozenset({2018}))),
    ],
    ids=[
        "not listed",
        "listed once",
        "identical repeat",
        "placeholders",
        "only placeholders",
        "differing repeat",
    ],
)
def test_participants_are_divided_by_real_weather_entries(
    entries: tuple[Measurements, ...], expected: Participants
) -> None:
    assert per_count_participants({2018: 142}, {2018: entries}) == expected


def test_participants_that_do_not_divide_evenly_round_and_are_approximate() -> None:
    participants = per_count_participants({2024: 123}, {2024: (RECORDED, RECORDED)})

    assert participants == Participants({2024: 62}, frozenset({2024}))


def test_year_with_no_participants_stays_unknown_when_listed_twice() -> None:
    participants = per_count_participants({2023: None}, {2023: (RECORDED, RECORDED)})

    assert participants == Participants({2023: None}, frozenset())


def test_weather_row_for_another_year_than_its_count_fails() -> None:
    summary = read_fixture("weather_summary.html").replace(b'cy=126">2025', b'cy=126">2026')
    fetcher = FixtureFetcher({WEATHER_SUMMARY: summary})

    with pytest.raises(PageFormatError, match="shows count 126 as 2026, circle page links it"):
        fetch_circle_results(fetcher, CIRCLE_ID, CURRENT_NAMES, WEATHER_CODES)


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ('class="count">3<', 'class="count">5<', ("Mallard", 2024, 3, 5)),
        (
            '<td class="count occ">0</td><td></td><td></td>',
            "<td></td><td></td><td></td>",
            ("Gadwall", 2025, 0, None),
        ),
        (
            '<td>1</td><td class="species">Canada Goose</td><td></td>',
            '<td>1</td><td class="species">Canada Goose</td><td class="count">9</td>',
            ("Canada Goose", 2026, None, 9),
        ),
    ],
    ids=["number", "count-week-species-missing", "year-with-no-results-page"],
)
def test_species_table_that_disagrees_with_a_results_page_stops_the_load(
    old: str, new: str, expected: tuple[str, int, int | None, int | None]
) -> None:
    table = read_fixture("birds_table.html").replace(old.encode(), new.encode(), 1)
    fetcher = FixtureFetcher({SPECIES_TABLE: table})

    with pytest.raises(SpeciesTableMismatchError) as error:
        fetch_circle_results(fetcher, CIRCLE_ID, CURRENT_NAMES, WEATHER_CODES)

    mismatch = error.value
    assert (
        mismatch.species,
        mismatch.year,
        mismatch.page_number,
        mismatch.table_number,
    ) == expected
    assert not any("count_specific" in url for url in fetcher.requested)


def test_earliest_year_mismatch_is_the_one_reported() -> None:
    table = (
        read_fixture("birds_table.html")
        .replace(b'class="count">3<', b'class="count">5<')
        .replace(
            b"Canada Goose</td><td></td><td></td>",
            b'Canada Goose</td><td></td><td class="count">2</td>',
        )
    )
    fetcher = FixtureFetcher({SPECIES_TABLE: table})

    with pytest.raises(SpeciesTableMismatchError) as error:
        fetch_circle_results(fetcher, CIRCLE_ID, CURRENT_NAMES, WEATHER_CODES)

    # Canada Goose sorts first by name, but Mallard's mismatch is in the earlier year.
    assert (error.value.species, error.value.year) == ("Mallard", 2024)
