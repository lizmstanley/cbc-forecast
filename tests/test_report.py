import json
import math
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest

from cbc_forecast.cbc_results.load import ResultsSource
from cbc_forecast.cbc_results.pages import MouStatus
from cbc_forecast.forecast.choose import ChanceSource, TotalCheck
from cbc_forecast.forecast.count_day import CountDayWeather, Provider
from cbc_forecast.forecast.discussion import FoundHistory, PastCounts, discuss_weather, note
from cbc_forecast.forecast.ebird import RecentSightings
from cbc_forecast.forecast.numbers import NumberForecast, WhenFound
from cbc_forecast.forecast.outlook import Direction, IrruptionOutlook, Link
from cbc_forecast.forecast.report import (
    METHOD_PATH,
    AddedInput,
    Forecast,
    to_json,
    to_markdown,
)
from cbc_forecast.forecast.species import Band, SpeciesForecast
from cbc_forecast.forecast.turnout import Turnout
from cbc_forecast.model.candidates import (
    GAUGES_ICED,
    LAKES_FROZEN,
    REGIONAL_LAKES_FROZEN,
    Candidate,
)
from cbc_forecast.model.data import CountYear, Inputs
from cbc_forecast.pooled.forecast_model import WeatherPush
from cbc_forecast.rivers.load import LatestDischarge

MALLARD_NUMBER = NumberForecast(412.34, 120.0, 1500.45, ChanceSource.WITHOUT_WEATHER)
SMEW_NUMBER = NumberForecast(2.04, 0.0, 9.6, ChanceSource.WEATHER, LAKES_FROZEN)
SPECIES = (
    SpeciesForecast("Mallard", 1.0, ChanceSource.FOUND_RATE, 1.0, 1.0, None, MALLARD_NUMBER),
    SpeciesForecast("Snowy Owl", 0.7, ChanceSource.WEATHER, 0.7, 0.5),
    SpeciesForecast("Smew", 0.3, ChanceSource.WITHOUT_WEATHER, 0.2, 0.2, LAKES_FROZEN, SMEW_NUMBER),
    SpeciesForecast("Gadwall", 0.05, ChanceSource.WITHOUT_WEATHER, 0.05, 0.05),
    SpeciesForecast("Ross's Gull", 0.0499, ChanceSource.FOUND_RATE, 0.0499, 0.0499),
)
MOU_STATUSES = {
    "Mallard": MouStatus.PLAIN,
    "Snowy Owl": MouStatus.OCCASIONAL,
    "Smew": MouStatus.RARE,
    "Gadwall": MouStatus.FIRST,
    "Ross's Gull": MouStatus.RARE,
}
DISCHARGE = Candidate("log10_discharge_cfs:USGS-05330000", "discharge, Minnesota River")
THIS_YEAR = Inputs(14.0, 32.0, 10.0, 0.5, 5.0, 154.5, 60, 2026)
PAST = tuple(
    CountYear(
        year, frozenset({"Mallard", "Smew"}), Inputs(10.0, 20.0, 5.0, 0.0, 0.0, 200.0, 50, year)
    )
    for year in (2024, 2025)
)
PAST_COUNTS = PastCounts.of(
    PAST,
    [s.species for s in SPECIES if s.source is not ChanceSource.FOUND_RATE],
    {"Smew": "waterfowl"},
)
FOUND = FoundHistory.of({c.year: c.found for c in PAST})
FORECAST = Forecast(
    circle_name="Example Lake",
    count_sources=(ResultsSource.MOU,),
    audubon_accessed_on=None,
    count_date=date(2026, 12, 19),
    generated_at=datetime(2026, 12, 17, 15, 30, tzinfo=UTC),
    lead_days=2,
    weather=CountDayWeather(
        low_f=14.0,
        high_f=32.0,
        mean_wind_mph=10.0,
        precip_in=0.5,
        snow_depth_in=5.0,
        freezing_degree_days=154.5,
        forecast_snowfall_in=2.0,
        forecast_freezing_days=5,
        observed_freezing_days=10,
        forecast_from=dict.fromkeys(
            (
                "low_f",
                "high_f",
                "mean_wind_mph",
                "precip_in",
                "snow_depth_in",
                "freezing_degree_days",
            ),
            (Provider.NWS,),
        ),
    ),
    snow_depth_observed_in=3.0,
    snow_depth_observed_on=date(2026, 12, 13),
    count_year=2026,
    species=SPECIES,
    mou_statuses=MOU_STATUSES,
    added_inputs=(
        AddedInput(Candidate(LAKES_FROZEN, "share of lakes frozen"), 0.25, 1, 1),
        AddedInput(DISCHARGE, None, 2, 0),
    ),
    expected_total=2.0999,
    total_check=TotalCheck(years=40, error_low=-4.4, error_high=5.6, mae=6.6, mae_history=6.3),
    turnout=Turnout(
        counters=60,
        counters_set=False,
        past_counts=2,
        past_low=50,
        past_high=50,
        past_average=50.0,
        extra_species=0.84,
        extra_birds=-12.4,
        species_above_average_turnout=0.04,
    ),
    history_average=2.4,
    sightings=None,
    discussion=discuss_weather(THIS_YEAR, PAST_COUNTS, SPECIES, {"Smew": "waterfowl"}, (), (), {}),
    outlook=None,
    worth_noting=note(SPECIES, None, FOUND, 2.0999, None, MOU_STATUSES),
)
SEEN = RecentSightings(frozenset({"Smew", "Gadwall"}), ("gull sp.",))
WITH_EBIRD = replace(
    FORECAST,
    sightings=SEEN,
    worth_noting=note(SPECIES, SEEN, FOUND, 2.0999, None, MOU_STATUSES),
)
OUTLOOK = IrruptionOutlook(
    (
        Link("Winter Finch Forecast", "https://example.org/a"),
        Link("Alert", "https://example.org/b"),
    ),
    "Smews push south this winter.",
    {"Smew": Direction.EXPECTED_IN, "Pine Grosbeak": Direction.EXPECTED_SCARCE},
)
POOLED_SPECIES = (
    SpeciesForecast(
        "Mallard",
        0.62,
        ChanceSource.POOLED,
        0.62,
        0.5,
        None,
        NumberForecast(40.2, 20.0, 80.0, ChanceSource.POOLED),
    ),
    SpeciesForecast("Snowy Owl", 0.7, ChanceSource.POOLED, 0.7, 0.5),
    *SPECIES[2:],
)
# Mallard: the low changes neither its chance nor its number as shown, snow depth
# has no p-values, and only the high's chance is clear, so the high comes first.
MALLARD_PUSHES = (
    WeatherPush("low_f", 0.618, math.log1p(39.8), 0.01, 0.01),
    WeatherPush("snow_depth_in", 0.6, math.log1p(41.0), None, None),
    WeatherPush("high_f", 0.55, math.log1p(25.0), 0.01, 0.2),
)
WITH_PUSHES = replace(
    FORECAST,
    species=POOLED_SPECIES,
    weather_pushes={
        "Mallard": MALLARD_PUSHES,
        "Snowy Owl": (WeatherPush("low_f", 0.704, None, 0.5, None),),
        "Ross's Gull": (WeatherPush("low_f", 0.2, None, 0.01, None),),
    },
)
WITH_OUTLOOK = replace(
    FORECAST,
    outlook=OUTLOOK,
    worth_noting=note(SPECIES, None, FOUND, 2.0999, OUTLOOK, MOU_STATUSES),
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
    assert SpeciesForecast("Smew", chance, ChanceSource.WEATHER, chance, chance).band is band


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

    mallard_number = {
        "typical": 412.3,
        "range_80": [120.0, 1500.5],
        "when_found": None,
        "model": "without_weather",
        "added_input": None,
    }
    smew_number = {
        "typical": 2.0,
        "range_80": [0.0, 9.6],
        "when_found": None,
        "model": "weather",
        "added_input": LAKES_FROZEN,
    }
    assert species == [
        _species_entry("Mallard", 1.0, "likely", "found_rate", "plain", number=mallard_number),
        _species_entry("Snowy Owl", 0.7, "likely", "weather", "occasional"),
        _species_entry(
            "Smew", 0.3, "possible", "without_weather", "rare", LAKES_FROZEN, smew_number
        ),
        _species_entry("Gadwall", 0.05, "long_shot", "without_weather", "first"),
        _species_entry("Ross's Gull", 0.05, "unlikely", "found_rate", "rare"),
    ]


def test_markdown_tables_give_numbers_in_plain_words_and_keep_models_in_details() -> None:
    markdown = to_markdown(FORECAST)
    tables, details = markdown.split("## Details")

    assert "| Mallard | 100% | 412 (120 to 1,500) |" in tables
    assert "| Smew | 30% | 2 (0 to 10) |" in tables
    assert "| Snowy Owl | 70% | too few past counts for a number |" in tables
    assert "| Mallard | found rate | without weather |" in details
    assert (
        "| Smew | without weather + share of lakes frozen | weather + share of lakes frozen |"
        in details
    )
    assert "| Snowy Owl | weather |  |" in details
    assert "Ross's Gull" not in details


@pytest.mark.parametrize("word", ["model", "beat chance", "held-out", "held out", "brier"])
def test_markdown_above_the_details_and_json_sentences_avoid_statistics_words(word: str) -> None:
    for forecast in (FORECAST, WITH_EBIRD, WITH_OUTLOOK, WITH_PUSHES):
        document = _document(forecast)
        discussion = document["weather_discussion"]
        sentences = [
            to_markdown(forecast).split("## Details")[0],
            document["turnout"]["text"],
            *document["worth_noting"]["items"],
            *(c["text"] for c in (*discussion["conditions"], *discussion["general_context"])),
        ]
        assert all(word not in sentence.lower() for sentence in sentences)


def test_turnout_says_what_10_more_counters_add_and_where_counter_counts_come_from() -> None:
    markdown = to_markdown(FORECAST)
    turnout = _document(FORECAST)["turnout"]

    assert turnout == {
        "counters": 60,
        "past_counts": 2,
        "past_range": [50, 50],
        "past_average": 50.0,
        "extra_counters": 10,
        "extra_species": 0.84,
        "extra_birds": -12.4,
        "species_against_average_turnout": 0.04,
        "text": turnout["text"],
    }
    assert turnout["text"] == (
        "Expect about 60 counters, the average of the last 5 counts. The 2 past counts"
        " with full weather had 50 to 50, 50 on average. Going by those counts, 10 more"
        " counters this year, with the same weather, would find about 0.8 more species and about"
        " 12 fewer birds of the species given a number. At 60 counters, the expected species"
        " total is about the same as at an average turnout. Counters per year come from the"
        " MOU's published CBC results."
    )
    assert f"## Turnout\n\n{turnout['text']}\n" in markdown


def test_turnout_for_an_audubon_circle_names_the_compilers_audubon_data() -> None:
    turnout = replace(FORECAST.turnout, counters_set=True, species_above_average_turnout=-1.26)
    text = turnout.text((ResultsSource.AUDUBON,))

    assert text.startswith("Expect about 60 counters, set for this forecast.")
    assert "the expected species total is about 1.3 species below the total at an" in text
    assert text.endswith("come from the compiler's Audubon CBC data.")


@pytest.mark.parametrize(
    ("depth", "value"),
    [
        (0.0, "No snow on the ground"),
        (0.0001, "No snow on the ground (a trace)"),
        (0.5, "No snow on the ground (0.5 in)"),
        (0.53, "No snow on the ground (0.5 in)"),
        (0.6, "0.6 in"),
    ],
)
def test_snow_under_half_an_inch_reads_as_no_snow_on_the_ground(depth: float, value: str) -> None:
    weather = replace(FORECAST.weather, snow_depth_in=depth)

    assert f"| Snow depth | {value} |" in to_markdown(replace(FORECAST, weather=weather))


def _species_entry(
    species: str,
    chance: float,
    band: str,
    model: str,
    status: str,
    added: str | None = None,
    number: dict[str, object] | None = None,
) -> dict[str, object]:
    return {
        "species": species,
        "chance": chance,
        "band": band,
        "model": model,
        "added_input": added,
        "number": number,
        "mou_status": status,
        "weather_pushes": None,
    }


def test_added_inputs_show_their_value_or_that_their_species_went_without() -> None:
    document = _document(FORECAST)
    markdown = to_markdown(FORECAST)

    assert document["added_inputs"] == [
        {
            "name": LAKES_FROZEN,
            "label": "share of lakes frozen",
            "value": 0.25,
            "species": 1,
            "number_species": 1,
        },
        {
            "name": DISCHARGE.name,
            "label": DISCHARGE.label,
            "value": None,
            "species": 2,
            "number_species": 0,
        },
    ]
    assert (
        "| Share of lakes frozen | 25% | latest before the count; added for 1 species' chances"
        " and 1 species' numbers |" in markdown
    )
    assert (
        "| Discharge, Minnesota River | not available | no reading, so its 2 species' chances go"
        " without it |" in markdown
    )
    assert "| Smew | without weather + share of lakes frozen |" in markdown
    assert "Lake ice data: Minnesota Department of Natural Resources" in markdown


def test_lake_ice_is_credited_only_when_its_value_was_used() -> None:
    without_lakes = replace(
        FORECAST,
        species=tuple(replace(s, added_input=None, number=None) for s in SPECIES),
        added_inputs=(AddedInput(DISCHARGE, 3.5, 2, 0),),
    )

    assert "| Discharge, Minnesota River | 3,162 ft³/s |" in to_markdown(without_lakes)
    assert not any("Lake ice" in line for line in without_lakes.attribution)


def test_regional_freeze_up_credits_its_sources_when_used() -> None:
    regional = replace(
        FORECAST,
        species=tuple(replace(s, added_input=None, number=None) for s in SPECIES),
        added_inputs=(
            AddedInput(
                Candidate(REGIONAL_LAKES_FROZEN, "share of regional lakes frozen"), 0.5, 1, 0
            ),
            AddedInput(Candidate(GAUGES_ICED, "share of upstream gauges iced"), 1.0, 1, 0),
        ),
    )

    attribution = regional.attribution

    assert "| Share of regional lakes frozen | 50% |" in to_markdown(regional)
    assert any(line.startswith("Lake ice data:") for line in attribution)
    assert any(line.startswith("River data:") for line in attribution)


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

    assert "| Gadwall | 5% | too few past counts for a number |" in markdown
    assert "Ross's Gull" not in markdown
    assert "likely 0 to 8" in markdown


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
    assert "| Smew | 30% | 2 (0 to 10) | yes |" in markdown
    assert "Recent sightings from eBird (https://ebird.org)" in markdown
    assert document["attribution"][-1] == "Recent sightings from eBird (https://ebird.org)"


def test_output_credits_the_mou_nws_and_iem() -> None:
    markdown = to_markdown(FORECAST)

    assert "the MOU's published CBC results" in markdown
    assert "National Weather Service" in markdown
    assert "Iowa Environmental Mesonet" in markdown


def test_json_links_the_methods_document_in_this_repo() -> None:
    method_url = _document(FORECAST)["method_url"]

    assert method_url == f"https://github.com/lizmstanley/cbc-forecast/blob/main/{METHOD_PATH}"
    assert (Path(__file__).parents[1] / METHOD_PATH).is_file()


def test_an_nws_forecast_has_no_long_range_note_or_credit() -> None:
    document = _document(FORECAST)
    markdown = to_markdown(FORECAST)

    assert document["long_range"] is None
    assert "Open-Meteo" not in markdown
    assert "less reliable" not in markdown


LONG_RANGE = replace(
    FORECAST,
    lead_days=10,
    weather=replace(
        FORECAST.weather,
        forecast_from={
            "low_f": (Provider.OPEN_METEO,),
            "high_f": (Provider.OPEN_METEO,),
            "mean_wind_mph": (Provider.OPEN_METEO,),
            "precip_in": (Provider.OPEN_METEO,),
            "snow_depth_in": (Provider.NWS, Provider.OPEN_METEO),
            "freezing_degree_days": (Provider.NWS, Provider.OPEN_METEO),
        },
    ),
)


def test_a_long_range_forecast_names_each_input_s_forecast() -> None:
    inputs = _document(LONG_RANGE)["inputs"]
    markdown = to_markdown(LONG_RANGE)

    assert inputs["low_f"] == {"value": 14.0, "source": "Open-Meteo forecast"}
    assert inputs["snow_depth_in"]["source"] == "observed and NWS and Open-Meteo forecast"
    assert inputs["freezing_degree_days"]["source"] == ("observed and NWS and Open-Meteo forecast")
    assert "| Low | 14 °F | Open-Meteo forecast |" in markdown
    assert "plus 2.0 in NWS and Open-Meteo forecast snowfall |" in markdown


@pytest.mark.parametrize(
    ("observed_days", "source"),
    [(1, "observed and NWS and Open-Meteo forecast"), (0, "NWS and Open-Meteo forecast")],
    ids=["today-partly-observed", "none-observed"],
)
def test_freezing_days_all_forecast_say_observed_only_when_an_hour_was_observed(
    observed_days: int, source: str
) -> None:
    # Two weeks out, the first of the 14 days is today, with this morning observed.
    two_weeks_out = replace(
        LONG_RANGE,
        weather=replace(
            LONG_RANGE.weather, forecast_freezing_days=14, observed_freezing_days=observed_days
        ),
    )

    assert _document(two_weeks_out)["inputs"]["freezing_degree_days"]["source"] == source
    assert f"| {source} (14 of 14 days used a forecast hour) |" in to_markdown(two_weeks_out)


def test_a_long_range_forecast_says_it_is_less_reliable_and_credits_open_meteo() -> None:
    document = _document(LONG_RANGE)
    markdown = to_markdown(LONG_RANGE)

    long_range = document["long_range"]
    assert long_range["lead_days"] == 10
    assert long_range["note"].startswith("This count is 10 days out")
    assert "Forecasts more than a week out are much less reliable" in long_range["note"]
    assert f"**{long_range['note']}**" in markdown
    credit = next(line for line in document["attribution"] if "Open-Meteo" in line)
    assert "https://open-meteo.com" in credit
    assert "CC BY 4.0" in credit
    assert f"{credit}  " in markdown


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
        "counts_with_none": 2,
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


def test_worth_noting_lists_mou_marked_species_shown_in_the_tables_with_past_finds() -> None:
    document = _document(FORECAST)
    markdown = to_markdown(FORECAST)

    # Mallard is plain, Snowy Owl is occasional, and Ross's Gull is under 5%, so none is listed.
    assert document["worth_noting"]["mou_marks"] == [
        {"species": "Smew", "chance": 0.3, "status": "rare", "found_on": 2, "past_counts": 2},
        {"species": "Gadwall", "chance": 0.05, "status": "first", "found_on": 0, "past_counts": 2},
    ]
    assert (
        "- Marked by the MOU for this circle: Smew (rare, found on 2 of 2 past counts), Gadwall"
        " (first county winter record, found on 0 of 2 past counts).\n"
    ) in markdown


def test_json_weather_moved_gives_the_weather_model_chance_before_an_added_measure() -> None:
    owl = SpeciesForecast("Snowy Owl", 0.9, ChanceSource.WEATHER, 0.7, 0.5, LAKES_FROZEN)
    forecast = replace(
        FORECAST,
        worth_noting=note((owl,), None, FoundHistory.of({2000: frozenset()}), 0.9, None, {}),
    )

    assert _document(forecast)["worth_noting"]["weather_moved"] == [
        {"species": "Snowy Owl", "chance": 0.7, "chance_without_weather": 0.5}
    ]


def test_markdown_keeps_general_birding_knowledge_apart_from_the_counts() -> None:
    markdown = to_markdown(FORECAST)

    weather = markdown[markdown.index("## This year's weather") : markdown.index("## Worth noting")]
    assert "- Snow depth 5.0 in: more snow than 2 of 2 past counts" in weather
    assert "**General birding knowledge**, not from this circle's counts:" in weather
    assert "- Snow on the ground covers seeds" in weather
    assert "- Expected species total 2, compared with the record of 2 in 2024" in markdown


def test_output_credits_audubon_instead_of_the_mou_for_an_audubon_circle() -> None:
    audubon = replace(
        FORECAST,
        count_sources=(ResultsSource.AUDUBON,),
        audubon_accessed_on=date(2026, 2, 5),
        mou_statuses={},
        worth_noting=note(SPECIES, None, FOUND, 2.0999, None, {}),
    )

    markdown = to_markdown(audubon)
    document = _document(audubon)
    attribution = document["attribution"]

    assert "MOU" not in markdown
    assert {s["mou_status"] for s in document["species"]} == {None}
    assert document["worth_noting"]["mou_marks"] is None
    assert attribution[:3] == [
        "Bird data: the National Audubon Society's Christmas Bird Count"
        " (https://www.audubon.org, https://www.christmasbirdcount.org)",
        "CBC data assets are provided by the National Audubon Society and through the generous"
        " efforts of Birds Canada and countless volunteers across the Western Hemisphere.",
        "National Audubon Society (2026). The Christmas Bird Count Historical Results [Online]."
        " Available https://www.christmasbirdcount.org [February 5, 2026]",
    ]
    assert all(f"{line}  " in markdown for line in attribution[:3])
    assert attribution[3].startswith("Forecast: National Weather Service")


def test_an_mou_circle_credits_the_mou_alone() -> None:
    attribution = _document(FORECAST)["attribution"]

    assert attribution[0] == "Bird data: the MOU's published CBC results (https://moumn.org/CBC/)"
    assert not any("Audubon" in line for line in attribution)


def test_with_an_outlook_markdown_summarizes_links_and_credits_it() -> None:
    markdown = to_markdown(WITH_OUTLOOK)

    assert (
        "## Irruption outlook\n\nSmews push south this winter.\n\nOur summary of the Finch"
        " Research Network's [Winter Finch Forecast](https://example.org/a) and"
        " [Alert](https://example.org/b).\n\n## Turnout"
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
        discussion=discuss_weather(
            THIS_YEAR, PAST_COUNTS, SPECIES, {"Smew": "waterfowl"}, (jordan,), (), {}
        ),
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


COUNT_DAY = replace(
    FORECAST,
    lead_days=0,
    weather=replace(
        FORECAST.weather,
        observed_inputs=frozenset({"low_f", "high_f", "mean_wind_mph"}),
        forecast_freezing_days=0,
        observed_freezing_days=14,
    ),
)


def test_a_count_day_forecast_names_observed_hours_in_its_sources() -> None:
    inputs = _document(COUNT_DAY)["inputs"]
    markdown = to_markdown(COUNT_DAY)

    assert inputs["low_f"]["source"] == "observed and forecast"
    assert inputs["mean_wind_mph"]["source"] == "observed and forecast"
    assert inputs["precip_in"]["source"] == "forecast"
    assert inputs["freezing_degree_days"]["source"] == "observed"
    assert "| Low | 14 °F | observed and forecast |" in markdown


def test_a_count_day_input_with_every_hour_observed_says_observed() -> None:
    all_observed = replace(
        COUNT_DAY,
        weather=replace(
            COUNT_DAY.weather, forecast_from={**COUNT_DAY.weather.forecast_from, "low_f": ()}
        ),
    )

    assert _document(all_observed)["inputs"]["low_f"]["source"] == "observed"


def test_a_count_day_forecast_with_open_meteo_hours_says_why_without_a_lead_time() -> None:
    open_meteo_today = replace(
        COUNT_DAY,
        weather=replace(
            COUNT_DAY.weather,
            forecast_from={
                **COUNT_DAY.weather.forecast_from,
                "low_f": (Provider.OPEN_METEO,),
                "precip_in": (Provider.OPEN_METEO,),
            },
        ),
    )
    document = _document(open_meteo_today)

    assert document["inputs"]["low_f"]["source"] == "observed and Open-Meteo forecast"
    assert document["inputs"]["precip_in"]["source"] == "Open-Meteo forecast"
    assert document["long_range"]["note"].startswith(
        "The NWS forecast doesn't cover all of today's hours"
    )
    assert "days out" not in to_markdown(open_meteo_today)


def test_a_supplemented_audubon_circle_credits_every_count_source() -> None:
    supplemented = replace(
        FORECAST,
        count_sources=(ResultsSource.AUDUBON, ResultsSource.MOU, ResultsSource.FILE),
        audubon_accessed_on=date(2026, 2, 5),
        mou_statuses={},
    )

    attribution = _document(supplemented)["attribution"]

    assert attribution[0].startswith("Bird data: the National Audubon Society's")
    assert attribution[2].startswith("National Audubon Society (2026).")
    assert attribution[3] == (
        "Supplement, for counts newer than the Audubon download: the MOU's published CBC"
        " results (https://moumn.org/CBC/)"
    )
    assert attribution[4].startswith("Forecast: National Weather Service")
    assert supplemented.turnout.text(supplemented.count_sources).endswith(
        "come from the compiler's Audubon CBC data and the MOU's published CBC results and the"
        " compiler's own count files."
    )


def test_json_gives_each_pooled_species_its_weather_pushes_and_their_clear_test() -> None:
    species = {s["species"]: s for s in _document(WITH_PUSHES)["species"]}

    low, snow, high = species["Mallard"]["weather_pushes"]
    assert high == {
        "input": "high_f",
        "chance": {"forecast": 0.62, "at_mean": 0.55, "adjusted_p_value": 0.01, "clear": True},
        "number": {
            "forecast": 40.2,
            "at_mean": 25.0,
            "adjusted_p_value": 0.2,
            "clear": False,
        },
    }
    assert low["input"] == "low_f"
    assert snow["chance"]["clear"] is None
    assert snow["number"]["adjusted_p_value"] is None
    assert species["Snowy Owl"]["weather_pushes"][0]["number"] is None
    assert species["Smew"]["model"] == "without_weather"
    assert species["Smew"]["weather_pushes"] is None


def test_markdown_lists_the_pushes_that_move_each_shown_species_clear_ones_first() -> None:
    markdown = to_markdown(WITH_PUSHES)
    section = markdown.split("## How this year's weather moves each species")[1].split("##")[0]

    assert (
        "- Mallard: high 62% not 55% (clear), about 40 not 25; snow depth 62% not 60%,"
        " about 40 not 41.\n"
    ) in section
    assert "- Snowy Owl: no input changes its chance or number as shown.\n" in section
    assert "Smew" not in section
    assert "Ross" not in section


def test_without_pushes_markdown_has_no_weather_push_section() -> None:
    assert "moves each species" not in to_markdown(FORECAST)


FOUND_SMEW = replace(
    SMEW_NUMBER, typical=0.4, low=0.0, high=2.0, when_found=WhenFound(2.04, 1.0, 4.6)
)
WITH_WHEN_FOUND = replace(
    FORECAST,
    species=tuple(replace(s, number=FOUND_SMEW) if s.species == "Smew" else s for s in SPECIES),
)


def test_a_number_when_found_replaces_the_typical_number_in_the_tables() -> None:
    tables = to_markdown(WITH_WHEN_FOUND).split("## Details")[0]

    assert "| Smew | 30% | 2 (1 to 5) when found |" in tables
    assert "| Mallard | 100% | 412 (120 to 1,500) |" in tables
    assert "when it finds the species" in to_markdown(WITH_WHEN_FOUND)


def test_a_model_file_without_numbers_when_found_keeps_the_typical_number_note() -> None:
    markdown = to_markdown(FORECAST)

    assert "About how many of the species the count should see, with the range" in markdown
    assert "when found" not in markdown


def test_json_keeps_the_typical_number_and_adds_the_number_when_found() -> None:
    species = {s["species"]: s for s in _document(WITH_WHEN_FOUND)["species"]}

    smew = species["Smew"]["number"]
    assert (smew["typical"], smew["range_80"]) == (0.4, [0.0, 2.0])
    assert smew["when_found"] == {"typical": 2.0, "range_80": [1.0, 4.6]}


FOUND_MALLARD = replace(
    POOLED_SPECIES[0],
    number=NumberForecast(
        40.2, 20.0, 80.0, ChanceSource.POOLED, when_found=WhenFound(60.4, 30.0, 110.0)
    ),
)
# A species whose number alone is the pooled fit's, with a number when found from this circle.
GOLDENEYE = SpeciesForecast(
    "Common Goldeneye",
    0.9,
    ChanceSource.WITHOUT_WEATHER,
    0.9,
    0.5,
    None,
    NumberForecast(30.0, 10.0, 60.0, ChanceSource.POOLED, when_found=WhenFound(33.0, 12.0, 61.0)),
)
FOUND_PUSHES = replace(
    WITH_PUSHES,
    species=(FOUND_MALLARD, GOLDENEYE, *POOLED_SPECIES[1:]),
    weather_pushes=dict(WITH_PUSHES.weather_pushes)
    | {"Common Goldeneye": (WeatherPush("low_f", None, math.log1p(20.0), None, 0.01),)},
)


def test_pushes_give_chances_alone_once_the_tables_show_numbers_when_found() -> None:
    markdown = to_markdown(FOUND_PUSHES)
    section = markdown.split("## How this year's weather moves each species")[1].split("##")[0]
    high = _document(FOUND_PUSHES)["species"][0]["weather_pushes"][2]

    assert "- Mallard: high 62% not 55% (clear); snow depth 62% not 60%.\n" in section
    assert "Common Goldeneye" not in section
    assert "doesn't change the chance as shown. The number when found comes from" in section
    assert high["number"] == {
        "forecast": 40.2,
        "at_mean": 25.0,
        "adjusted_p_value": 0.2,
        "clear": False,
    }
