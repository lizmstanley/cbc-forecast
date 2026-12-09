import json
from dataclasses import replace
from datetime import UTC, date, datetime
from typing import Any

import pytest

from cbc_forecast.cbc_results.load import ResultsSource
from cbc_forecast.forecast.choose import ChanceSource, TotalCheck
from cbc_forecast.forecast.count_day import CountDayWeather
from cbc_forecast.forecast.discussion import discuss_weather, note
from cbc_forecast.forecast.ebird import RecentSightings
from cbc_forecast.forecast.outlook import Direction, IrruptionOutlook, Link
from cbc_forecast.forecast.report import Forecast, to_json, to_markdown
from cbc_forecast.forecast.species import Band, SpeciesForecast
from cbc_forecast.model.data import CountYear, Inputs
from cbc_forecast.rivers.load import LatestDischarge

SPECIES = (
    SpeciesForecast("Mallard", 1.0, ChanceSource.FOUND_RATE, 1.0),
    SpeciesForecast("Snowy Owl", 0.7, ChanceSource.WEATHER, 0.5),
    SpeciesForecast("Smew", 0.3, ChanceSource.WITHOUT_WEATHER, 0.3),
    SpeciesForecast("Gadwall", 0.05, ChanceSource.WITHOUT_WEATHER, 0.05),
    SpeciesForecast("Ross's Gull", 0.0499, ChanceSource.FOUND_RATE, 0.0499),
)
THIS_YEAR = Inputs(14.0, 32.0, 10.0, 0.5, 5.0, 154.5, 60, 2026)
PAST = tuple(
    CountYear(
        year, frozenset({"Mallard", "Smew"}), Inputs(10.0, 20.0, 5.0, 0.0, 0.0, 200.0, 50, year)
    )
    for year in (2024, 2025)
)
FORECAST = Forecast(
    circle_name="Example Lake",
    results_source=ResultsSource.MOU,
    count_date=date(2026, 12, 19),
    generated_at=datetime(2026, 12, 17, 15, 30, tzinfo=UTC),
    weather=CountDayWeather(
        low_f=14.0,
        high_f=32.0,
        mean_wind_mph=10.0,
        precip_in=0.5,
        snow_depth_in=5.0,
        freezing_degree_days=154.5,
        forecast_snowfall_in=2.0,
        forecast_freezing_days=5,
    ),
    snow_depth_observed_in=3.0,
    snow_depth_observed_on=date(2026, 12, 13),
    participants=60,
    participants_set=False,
    count_year=2026,
    species=SPECIES,
    expected_total=2.0999,
    total_check=TotalCheck(years=40, error_low=-4.4, error_high=5.6, mae=6.6, mae_history=6.3),
    history_average=2.4,
    sightings=None,
    discussion=discuss_weather(THIS_YEAR, PAST, SPECIES, {"Smew": "waterfowl"}, ()),
    outlook=None,
    worth_noting=note(SPECIES, None, {c.year: c.found for c in PAST}, 2.0999, None),
)
SEEN = RecentSightings(frozenset({"Smew", "Gadwall"}), ("gull sp.",))
WITH_EBIRD = replace(
    FORECAST,
    sightings=SEEN,
    worth_noting=note(SPECIES, SEEN, {c.year: c.found for c in PAST}, 2.0999, None),
)
OUTLOOK = IrruptionOutlook(
    (
        Link("Winter Finch Forecast", "https://example.org/a"),
        Link("Alert", "https://example.org/b"),
    ),
    "Smews push south this winter.",
    {"Smew": Direction.EXPECTED_IN, "Pine Grosbeak": Direction.EXPECTED_SCARCE},
)
WITH_OUTLOOK = replace(
    FORECAST,
    outlook=OUTLOOK,
    worth_noting=note(SPECIES, None, {c.year: c.found for c in PAST}, 2.0999, OUTLOOK),
)


def _document(forecast: Forecast) -> Any:
    """The JSON as a reader parses it, which also checks that it serializes."""
    return json.loads(json.dumps(to_json(forecast)))


@pytest.mark.parametrize(
    ("chance", "band"),
    [
        (0.7, Band.LIKELY),
        (0.6999, Band.POSSIBLE),
        (0.3, Band.POSSIBLE),
        (0.2999, Band.LONG_SHOT),
        (0.05, Band.LONG_SHOT),
        (0.0499, Band.UNLIKELY),
    ],
)
def test_bands_split_at_70_30_and_5_percent(chance: float, band: Band) -> None:
    assert SpeciesForecast("Smew", chance, ChanceSource.WEATHER, chance).band is band


def test_the_range_adds_the_held_out_error_percentiles_to_the_expected_total() -> None:
    total = _document(FORECAST)["total"]

    assert total == {
        "expected": 2.1,
        "range_80": [0, 8],
        "history_average": 2.4,
        "held_out_years": 40,
        "mean_absolute_error": {"forecast": 6.6, "history": 6.3},
    }


def test_json_keeps_every_species_with_its_band_and_model() -> None:
    species = _document(FORECAST)["species"]

    assert species == [
        {"species": "Mallard", "chance": 1.0, "band": "likely", "model": "found_rate"},
        {"species": "Snowy Owl", "chance": 0.7, "band": "likely", "model": "weather"},
        {"species": "Smew", "chance": 0.3, "band": "possible", "model": "without_weather"},
        {"species": "Gadwall", "chance": 0.05, "band": "long_shot", "model": "without_weather"},
        {"species": "Ross's Gull", "chance": 0.05, "band": "unlikely", "model": "found_rate"},
    ]


def test_json_says_which_inputs_were_forecast() -> None:
    inputs = _document(FORECAST)["inputs"]

    assert inputs["low_f"] == {"value": 14.0, "source": "forecast"}
    assert inputs["freezing_degree_days"] == {
        "value": 154.5,
        "source": "observed and forecast",
        "forecast_days": 5,
    }
    assert inputs["snow_depth_in"] == {
        "value": 5.0,
        "source": "observed and forecast",
        "observed_in": 3.0,
        "observed_on": "2026-12-13",
        "forecast_snowfall_in": 2.0,
    }
    assert inputs["participants"] == {"value": 60, "source": "mean of the last 5 counts"}


def test_markdown_leaves_out_species_under_5_percent() -> None:
    markdown = to_markdown(FORECAST)

    assert "| Gadwall | 5% | without weather |" in markdown
    assert "Ross's Gull" not in markdown
    assert "80% range 0 to 8" in markdown


def test_without_ebird_there_is_no_flag_and_no_ebird_credit() -> None:
    document = _document(FORECAST)
    markdown = to_markdown(FORECAST)

    assert document["ebird"] is None
    assert all("seen_recently" not in s for s in document["species"])
    assert "eBird" not in markdown
    assert "Seen last 7 days" not in markdown


def test_with_ebird_species_are_flagged_and_ebird_is_credited_with_a_link() -> None:
    document = _document(WITH_EBIRD)
    markdown = to_markdown(WITH_EBIRD)

    flags = {s["species"]: s["seen_recently"] for s in document["species"]}
    assert flags["Smew"] is True
    assert flags["Snowy Owl"] is False
    assert document["ebird"] == {"unmatched_names": ["gull sp."]}
    assert "| Smew | 30% | without weather | yes |" in markdown
    assert "Recent sightings from eBird (https://ebird.org)" in markdown
    assert document["attribution"][-1] == "Recent sightings from eBird (https://ebird.org)"


def test_output_credits_the_mou_nws_and_iem() -> None:
    markdown = to_markdown(FORECAST)

    assert "the MOU's published CBC results" in markdown
    assert "National Weather Service" in markdown
    assert "Iowa Environmental Mesonet" in markdown


def test_json_carries_every_number_the_weather_discussion_states() -> None:
    discussion = _document(FORECAST)["weather_discussion"]

    snow = next(c for c in discussion["conditions"] if c["input"] == "snow_depth_in")
    assert snow == {
        "input": "snow_depth_in",
        "value": 5.0,
        "past_counts": 2,
        "below": 2,
        "same": 0,
        "above": 0,
        "as_extreme_since": None,
        "third": "high",
        "text": "Snow depth 5.0 in: more snow than 2 of 2 past counts,"
        " the most snow of any past count.",
    }
    assert discussion["what_the_counts_show"] is None
    assert {(c["input"], c["direction"]) for c in discussion["general_context"]} == {
        ("snow_depth_in", "cover"),
        ("freezing_degree_days", "low"),
        ("mean_wind_mph", "high"),
    }


def test_json_lists_what_is_worth_noting_with_the_numbers_behind_it() -> None:
    worth_noting = _document(WITH_EBIRD)["worth_noting"]

    assert worth_noting["seen_but_unlikely"] == [
        {"species": "Gadwall", "chance": 0.05, "band": "long_shot"}
    ]
    assert worth_noting["not_on_past_counts"] == []
    assert worth_noting["weather_moved"] == [
        {"species": "Snowy Owl", "chance": 0.7, "chance_without_weather": 0.5}
    ]
    assert worth_noting["total"] == {
        "expected": 2.1,
        "record": {"year": 2024, "species": 2},
        "last_count": {"year": 2025, "species": 2},
    }
    assert worth_noting["items"][0].endswith("on count day: Gadwall (5%).")


def test_markdown_keeps_general_birding_knowledge_apart_from_the_counts() -> None:
    markdown = to_markdown(FORECAST)

    weather = markdown[markdown.index("## This year's weather") : markdown.index("## Worth noting")]
    assert "- Snow depth 5.0 in: more snow than 2 of 2 past counts" in weather
    assert "**General birding knowledge**, not from this circle's counts:" in weather
    assert "- Snow on the ground covers seeds" in weather
    assert "- Expected species total 2, against the record of 2 in 2024" in markdown


def test_output_credits_audubon_instead_of_the_mou_for_an_audubon_circle() -> None:
    audubon = replace(FORECAST, results_source=ResultsSource.AUDUBON)

    markdown = to_markdown(audubon)
    attribution = _document(audubon)["attribution"]

    assert "MOU" not in markdown
    assert attribution[0] == (
        "Bird data: Audubon Christmas Bird Count results (https://www.christmasbirdcount.org)."
        " CBC data assets are provided by the National Audubon Society and through the"
        " generous efforts of Birds Canada and countless volunteers across the Western"
        " Hemisphere."
    )
    assert f"{attribution[0]}  " in markdown
    assert "National Weather Service" in markdown


def test_with_an_outlook_markdown_summarizes_links_and_credits_it() -> None:
    markdown = to_markdown(WITH_OUTLOOK)

    assert (
        "## Irruption outlook\n\nSmews push south this winter.\n\nOur summary of the Finch"
        " Research Network's [Winter Finch Forecast](https://example.org/a) and"
        " [Alert](https://example.org/b).\n\n## Worth noting"
    ) in markdown
    assert "- Irruption outlook for Minnesota, expected in: Smew (30%)." in markdown
    assert (
        "Irruption outlook summarized from the Finch Research Network (https://finchnetwork.org)"
    ) in markdown


def test_with_an_outlook_json_carries_the_note_and_the_marked_species() -> None:
    document = _document(WITH_OUTLOOK)

    assert document["irruption_outlook"] == {
        "source": "Finch Research Network",
        "links": [
            {"title": "Winter Finch Forecast", "url": "https://example.org/a"},
            {"title": "Alert", "url": "https://example.org/b"},
        ],
        "summary": "Smews push south this winter.",
        "species": {"Smew": "expected in", "Pine Grosbeak": "expected scarce"},
    }
    assert document["worth_noting"]["irruption_outlook"] == [
        {"species": "Smew", "chance": 0.3, "direction": "expected in"}
    ]
    assert document["attribution"][-1].startswith("Irruption outlook summarized from")


def test_without_an_outlook_there_is_no_note_and_no_credit() -> None:
    document = _document(FORECAST)
    markdown = to_markdown(FORECAST)

    assert document["irruption_outlook"] is None
    assert document["worth_noting"]["irruption_outlook"] is None
    assert "Irruption outlook" not in markdown
    assert "Finch Research Network" not in markdown


def test_river_discharge_joins_the_weather_discussion_and_credits_usgs() -> None:
    jordan = LatestDischarge(
        "Minnesota River near Jordan, MN", date(2026, 12, 18), 4510.0, (900.0,)
    )
    with_rivers = replace(
        FORECAST,
        discussion=discuss_weather(THIS_YEAR, PAST, SPECIES, {"Smew": "waterfowl"}, (jordan,)),
    )
    text = (
        "Minnesota River near Jordan, MN: 4,510 ft³/s on December 18, higher than on 1 of 1"
        " past count days."
    )

    document = _document(with_rivers)

    assert document["weather_discussion"]["rivers"] == [
        {
            "gauge": "Minnesota River near Jordan, MN",
            "observed_on": "2026-12-18",
            "discharge_cfs": 4510,
            "past_counts": 1,
            "below": 1,
            "same": 0,
            "above": 0,
            "text": text,
        }
    ]
    assert f"- {text}" in to_markdown(with_rivers)
    usgs = "River data: U.S. Geological Survey (https://waterdata.usgs.gov)"
    assert usgs in document["attribution"]
    assert usgs not in _document(FORECAST)["attribution"]
