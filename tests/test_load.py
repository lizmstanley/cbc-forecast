import pytest
from conftest import (
    CIRCLE_ID,
    COUNT_2025,
    GOOSE_CHART,
    MALLARD_CHART,
    NOT_ENOUGH_VALUES_SVG,
    WARBLER_CHART,
    FixtureFetcher,
    read_fixture,
)

from cbc_forecast.cbc_results.chart import ChartFormatError
from cbc_forecast.cbc_results.load import ParticipantMismatchError, fetch_circle_results
from cbc_forecast.cbc_results.names import load_current_names
from cbc_forecast.cbc_results.pages import PageFormatError

CURRENT_NAMES = {
    "Canada Goose": "Canada Goose",
    "Mallard": "Mallard",
    "Gadwall": "Gadwall",
    "Redpoll": "Redpoll",
    "Redpoll (Hoary)": "Redpoll",
}


def test_participants_come_from_the_fewest_charts_that_cover_every_year(
    fixture_fetcher: FixtureFetcher,
) -> None:
    results = fetch_circle_results(fixture_fetcher, CIRCLE_ID, CURRENT_NAMES)

    # Goose and Mallard each cover two years; Goose has the lower bird id, so it goes first
    # and Mallard fills 2025. The Redpoll and Warbler charts are never needed.
    assert [url for url in fixture_fetcher.requested if "count_specific" in url] == [
        GOOSE_CHART,
        MALLARD_CHART,
    ]
    # The chart shows 0 participants for 2023, which loads as unknown.
    assert {c.count_year: c.participants for c in results.counts} == {
        2023: None,
        2024: 45,
        2025: 52,
    }


def test_results_keep_each_count_and_map_species_names(fixture_fetcher: FixtureFetcher) -> None:
    results = fetch_circle_results(fixture_fetcher, CIRCLE_ID, CURRENT_NAMES)

    assert results.name == "Example Lake"
    assert [(c.count_number, c.count_year) for c in results.counts] == [
        (124, 2023),
        (125, 2024),
        (126, 2025),
    ]
    first = results.counts[0]
    assert [(s.reported.common_name, s.species) for s in first.species] == [
        ("Canada Goose", "Canada Goose"),
        ("Redpoll (Hoary)", "Redpoll"),
    ]
    assert results.unmapped_names == {"Example Warbler"}
    warbler = next(s for s in results.counts[2].species if s.reported.mou_bird_id == 9999)
    assert warbler.species == "Example Warbler"


def test_charts_that_disagree_on_a_year_fail_naming_the_year() -> None:
    disagreeing = read_fixture("chart_mallard.svg").replace(b"M140 310.01", b"M140 308")
    fetcher = FixtureFetcher({MALLARD_CHART: disagreeing})

    with pytest.raises(ParticipantMismatchError, match="2024 decode to 45 and 46") as error:
        fetch_circle_results(fetcher, CIRCLE_ID, CURRENT_NAMES)

    assert error.value.year == 2024


def test_committed_name_mapping_folds_forms_into_their_species() -> None:
    names = load_current_names()

    assert names["Redpoll (Hoary)"] == "Redpoll"
    assert names["Dark-eyed Junco (Oregon)"] == "Dark-eyed Junco"
    assert names["Mallard"] == "Mallard"


def test_year_no_chart_covers_loads_without_participants() -> None:
    fetcher = FixtureFetcher({MALLARD_CHART: NOT_ENOUGH_VALUES_SVG})

    results = fetch_circle_results(fetcher, CIRCLE_ID, CURRENT_NAMES)

    assert results.counts[2].participants is None
    # The Warbler is the only other species counted in 2025, in just that year.
    assert WARBLER_CHART not in fetcher.requested


def test_chart_plotting_a_year_with_no_published_results_fails() -> None:
    shifted = read_fixture("chart_mallard.svg").replace(
        b"M140 310.01L150 296", b"M150 310.01L160 296"
    )
    fetcher = FixtureFetcher({MALLARD_CHART: shifted})

    with pytest.raises(ChartFormatError, match=r"plots years with no published results \[2026\]"):
        fetch_circle_results(fetcher, CIRCLE_ID, CURRENT_NAMES)


def test_results_page_for_another_year_than_its_link_fails() -> None:
    fetcher = FixtureFetcher({COUNT_2025: read_fixture("count_2024.html")})

    with pytest.raises(PageFormatError, match="shows year 2024, circle page links it as 2025"):
        fetch_circle_results(fetcher, CIRCLE_ID, CURRENT_NAMES)
