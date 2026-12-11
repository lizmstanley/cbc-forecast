from datetime import date
from statistics import median

import pytest

from cbc_forecast.cbc_results.pages import MouStatus
from cbc_forecast.forecast.choose import ChanceSource
from cbc_forecast.forecast.discussion import (
    CONDITIONS,
    FoundHistory,
    FreezeFinding,
    NumbersFinding,
    PastCounts,
    PastTotal,
    Third,
    discuss_weather,
    note,
    rank,
    river_rank,
    third,
)
from cbc_forecast.forecast.ebird import RecentSightings
from cbc_forecast.forecast.outlook import Direction, IrruptionOutlook
from cbc_forecast.forecast.species import SpeciesForecast
from cbc_forecast.model.candidates import LAKES_FROZEN
from cbc_forecast.model.data import CountYear, Inputs
from cbc_forecast.model.numbers import FREEZING
from cbc_forecast.model.permutation import WEATHER, MeasureTest
from cbc_forecast.rivers.load import LatestDischarge

CONDITION = {c.name: c for c in CONDITIONS}
GROUPS = {
    "Mallard": "waterfowl",
    "Canvasback": "waterfowl",
    "Ring-billed Gull": "gulls",
    "Snowy Owl": "owls",
}


def _inputs(
    year: int = 2026,
    *,
    low: float = 20,
    precip: float = 0,
    snow: float = 2,
    freezing: float = 100,
) -> Inputs:
    return Inputs(low, low + 10, 10, precip, snow, freezing, 50, year)


def _count(year: int, found: frozenset[str] = frozenset(), **weather: float) -> CountYear:
    return CountYear(year, found, _inputs(year, **weather))


def _past(past: list[CountYear], species: list[SpeciesForecast] | None = None) -> PastCounts:
    """The past counts as the model file keeps them, with the species fitted that `species`
    doesn't give the found rate."""
    fitted = [s.species for s in species or [] if s.source is not ChanceSource.FOUND_RATE]
    return PastCounts.of(past, fitted, GROUPS)


def _freeze(
    freezing: float, past: list[CountYear], species: list[SpeciesForecast]
) -> FreezeFinding | None:
    this_year = _inputs(freezing=freezing)
    return discuss_weather(this_year, _past(past, species), species, GROUPS, (), (), {}).freeze


def _numbers(
    group: str,
    freezing: float,
    past: list[CountYear],
    tests: tuple[MeasureTest, ...] = (),
    labels: dict[str, str] | None = None,
) -> NumbersFinding | None:
    discussion = discuss_weather(
        _inputs(freezing=freezing), _past(past), [], GROUPS, (), tests, labels or {}
    )
    return next((f for f in discussion.numbers if f.group == group), None)


def _species(
    name: str, chance: float, source: ChanceSource, without: float | None = None
) -> SpeciesForecast:
    return SpeciesForecast(name, chance, source, chance, chance if without is None else without)


def test_a_zero_value_counts_the_past_counts_that_also_had_none() -> None:
    past = [_inputs(2000 + i, snow=s) for i, s in enumerate((0, 0, 3, 5))]

    ranked = rank(CONDITION["snow_depth_in"], _inputs(snow=0), past)

    assert (ranked.below, ranked.same, ranked.above) == (0, 2, 2)
    assert ranked.text == "No snow on the ground, as in 2 of 4 past counts."


@pytest.mark.parametrize(
    ("snow", "text"),
    [
        pytest.param(
            0.0001, "No snow on the ground (a trace), as in 3 of 5 past counts.", id="trace"
        ),
        pytest.param(0.5, "No snow on the ground (0.5 in), as in 3 of 5 past counts.", id="half"),
        pytest.param(0.6, "Snow depth 0.6 in: more snow than 3 of 5 past counts.", id="over-half"),
    ],
)
def test_snow_up_to_half_an_inch_reads_as_none_compared_with_past_counts_with_as_little(
    snow: float, text: str
) -> None:
    past = [_inputs(2000 + i, snow=s) for i, s in enumerate((0, 0.0001, 0.5, 0.7, 3))]

    ranked = rank(CONDITION["snow_depth_in"], _inputs(snow=snow), past)

    assert ranked.counts_with_none == 3
    assert ranked.text == text


def test_a_zero_value_no_past_count_had_says_so() -> None:
    past = [_inputs(2000 + i, freezing=f) for i, f in enumerate((40, 90))]

    ranked = rank(CONDITION["freezing_degree_days"], _inputs(freezing=0), past)

    assert (
        ranked.text == "No freezing degree-days in the 14 days before, unlike any of 2 past counts."
    )


def test_values_tie_as_the_json_rounds_them() -> None:
    past = [_inputs(2000, precip=0), _inputs(2001, precip=0.3)]

    ranked = rank(CONDITION["precip_in"], _inputs(precip=0.004), past)

    assert (ranked.value, ranked.same) == (0, 1)
    assert ranked.text == "No precipitation forecast, as in 1 of 2 past counts."


def test_a_value_past_every_count_is_the_most_extreme_of_any() -> None:
    past = [_inputs(2000 + i, low=v) for i, v in enumerate((10, 15, 5))]

    ranked = rank(CONDITION["low_f"], _inputs(low=25), past)

    assert ranked.as_extreme_since is None
    assert ranked.third is Third.HIGH
    assert (
        ranked.text == "Low 25 °F: milder than 3 of 3 past counts, the mildest of any past count."
    )


@pytest.mark.parametrize(
    ("mild_year", "text"),
    [
        (2010, "Low 25 °F: milder than 7 of 8 past counts, the mildest since 2010."),
        (2014, "Low 25 °F: milder than 7 of 8 past counts."),
    ],
    ids=["seven counts since", "three counts since"],
)
def test_the_since_year_shows_only_when_five_counts_came_after(mild_year: int, text: str) -> None:
    past = [_inputs(y, low=30 if y == mild_year else 10) for y in range(2010, 2018)]

    ranked = rank(CONDITION["low_f"], _inputs(low=25), past)

    assert ranked.as_extreme_since == mild_year
    assert ranked.text == text


def test_a_low_value_counts_the_past_counts_above_it() -> None:
    past = [_inputs(2000 + i, freezing=v) for i, v in enumerate((50, 150, 200, 250))]

    ranked = rank(CONDITION["freezing_degree_days"], _inputs(freezing=100), past)

    assert ranked.as_extreme_since == 2000
    assert ranked.text.startswith("Freezing degree-days 100 over the 14 days before: milder than 3")


@pytest.mark.parametrize(
    ("value", "expected"),
    [(1, Third.LOW), (3, Third.MIDDLE), (5, Third.HIGH), (2, Third.MIDDLE)],
)
def test_thirds_go_by_mid_rank(value: float, expected: Third) -> None:
    # 2 sits at 1/3 by mid-rank: one below and two ties, (1 + 2 / 2) / 6.
    assert third(value, [1, 2, 2, 3, 4, 5]) is expected


def test_general_context_follows_snow_cover_and_the_outer_thirds() -> None:
    past = [_count(2000 + i, low=10 + i, freezing=100 + 50 * i) for i in range(6)]
    species = [_species("Mallard", 0.5, ChanceSource.WITHOUT_WEATHER)]

    mild = discuss_weather(
        _inputs(low=9, snow=0, freezing=0), _past(past), species, GROUPS, (), (), {}
    )
    cold = discuss_weather(
        _inputs(low=13, snow=1, freezing=500), _past(past), species, GROUPS, (), (), {}
    )

    assert [(c.input, c.direction) for c in mild.general_context] == [
        ("snow_depth_in", "none"),
        ("freezing_degree_days", "low"),
        ("low_f", "low"),
    ]
    assert [(c.input, c.direction) for c in cold.general_context] == [
        ("snow_depth_in", "cover"),
        ("freezing_degree_days", "high"),
    ]


def test_the_freeze_finding_needs_a_waterfowl_or_gull_species_on_the_weather_model() -> None:
    past = [_count(2000 + i, freezing=100 * i) for i in range(6)]
    species = [
        _species("Mallard", 0.5, ChanceSource.WITHOUT_WEATHER),
        _species("Snowy Owl", 0.5, ChanceSource.WEATHER),
    ]

    assert _freeze(0, past, species) is None


def test_the_freeze_finding_compares_waterfowl_and_gulls_found_in_this_years_third() -> None:
    water = frozenset({"Mallard", "Ring-billed Gull"})
    past = [
        # Canvasback is waterfowl but not fitted, so it is not counted.
        _count(2000, water | {"Snowy Owl", "Canvasback"}, freezing=10),
        _count(2001, water, freezing=20),
        _count(2002, frozenset({"Mallard"}), freezing=200),
        _count(2003, frozenset(), freezing=300),
        _count(2004, frozenset({"Mallard"}), freezing=400),
        _count(2005, frozenset(), freezing=500),
    ]
    species = [
        _species("Mallard", 0.9, ChanceSource.WITHOUT_WEATHER),
        _species("Ring-billed Gull", 0.6, ChanceSource.WEATHER, 0.4),
        _species("Snowy Owl", 0.3, ChanceSource.WEATHER, 0.2),
    ]

    finding = _freeze(0, past, species)

    assert finding is not None
    assert (finding.similar_counts, finding.similar_low, finding.similar_high) == (2, 10, 20)
    assert (finding.found_similar, finding.other_counts, finding.found_other) == (2, 4, 0.5)
    assert (finding.species_fitted, finding.species_using_weather) == (2, 1)
    assert finding.groups_using_weather == ("gulls",)
    assert finding.text == (
        "In the 2 mildest past counts (freezing degree-days 10 to 20), counters found 2.0 of"
        " 2 waterfowl and gull species on average, compared with 0.5 in the other 4. The 2"
        " leave out species found nearly every year or rarely. Counts also changed over the"
        " decades, so this is not the weather's effect alone. In past counts, weather predicted"
        " which gulls were found better than the same weather shuffled at random did, so 1 of"
        " the 2 uses this year's weather here."
    )


@pytest.mark.parametrize(
    ("freezing", "opening"),
    [
        pytest.param(0, "In the 2 mildest past counts (freezing degree-days 10 to 20)", id="low"),
        pytest.param(
            250,
            "In the 2 past counts in the middle third for freezing degree-days (200 to 300)",
            id="middle",
        ),
        pytest.param(
            1000, "In the 2 coldest past counts (freezing degree-days 400 to 500)", id="high"
        ),
    ],
)
def test_the_freeze_finding_names_this_years_third(freezing: float, opening: str) -> None:
    past = [_count(2000 + i, freezing=f) for i, f in enumerate((10, 20, 200, 300, 400, 500))]
    species = [_species("Mallard", 0.6, ChanceSource.WEATHER, 0.4)]

    finding = _freeze(freezing, past, species)

    assert finding is not None
    assert finding.text.startswith(f"{opening}, counters found 0.0 of 1 ")


def _numbers_count(year: int, freezing: float, numbers: dict[str, int]) -> CountYear:
    return CountYear(year, frozenset(numbers), _inputs(year, freezing=freezing), {}, numbers)


def test_the_numbers_finding_compares_each_count_with_the_counts_before_it() -> None:
    past = [
        # The owl is not waterfowl, so it adds nothing to the total.
        _numbers_count(2000, 10, {"Mallard": 100, "Canvasback": 20, "Snowy Owl": 500}),
        _numbers_count(2001, 20, {"Mallard": 1000}),
        _numbers_count(2002, 200, {"Mallard": 3000}),
        _numbers_count(2003, 300, {"Mallard": 2000, "Canvasback": 1000}),
        _numbers_count(2004, 400, {}),
        _numbers_count(2005, 500, {"Mallard": 5000}),
    ]
    tests = (
        MeasureTest(FREEZING, "waterfowl", 2, -0.1, 0.0, 1.0, 0.001, 999, 0.01, True),
        MeasureTest(LAKES_FROZEN, "waterfowl", 2, -0.1, 0.0, 1.0, 0.001, 999, 0.01, True),
        MeasureTest(WEATHER, "waterfowl", 2, -0.1, 0.0, 1.0, 0.2, 999, 0.4, False),
        MeasureTest(FREEZING, "gulls", 1, -0.1, 0.0, 1.0, 0.001, 999, 0.01, True),
    )

    finding = _numbers("waterfowl", 0, past, tests, {LAKES_FROZEN: "share of lakes frozen"})

    assert finding is not None
    # 2001: 1,000 over 120. The others: 3,000 over 560, 3,000 over 4,120 / 3, 0, and 5,000
    # over 7,120 / 5, with the median between 2.18 and 3.51.
    assert (finding.similar_counts, finding.similar_compared) == (2, 1)
    assert finding.median_ratio_similar == 8.33
    assert (finding.other_counts, finding.other_compared) == (4, 4)
    assert finding.median_ratio_other == 2.85
    assert finding.passed == (FREEZING, LAKES_FROZEN)
    assert finding.text == (
        "In the 2 mildest past counts (freezing degree-days 10 to 20), counters tallied a median"
        " of 8.3 times as many waterfowl as the average of the counts before each (up to 10),"
        " compared with 2.9 times in the other 4. Comparing each count with the counts just"
        " before it keeps slow change over the decades out, but not a sudden rise or drop in the"
        " counts just after it, so this is not the weather's effect alone. Left out: 1 of the 2"
        " and 0 of the 4, with no count before or no waterfowl on the counts before. In past"
        " counts, freezing degree-days and share of lakes frozen each predicted total waterfowl"
        " better than their values shuffled at random did."
    )


def test_the_numbers_finding_takes_history_from_counts_without_weather_too() -> None:
    past = [
        CountYear(2000, frozenset({"Ring-billed Gull"}), None, {}, {"Ring-billed Gull": 100}),
        *(
            _numbers_count(year, f, {"Ring-billed Gull": 50})
            for year, f in ((2001, 10), (2002, 200), (2003, 300))
        ),
    ]

    finding = _numbers("gulls", 0, past)

    assert finding is not None
    # 2001: 50 over 100; 2002: 50 over 75; 2003: 50 over 200 / 3.
    assert (finding.similar_compared, finding.median_ratio_similar) == (1, 0.5)
    assert (finding.other_compared, finding.median_ratio_other) == (2, 0.71)


def test_the_numbers_finding_shows_a_ratio_under_a_hundredth_as_under() -> None:
    past = [
        _numbers_count(2000, 10, {"Ring-billed Gull": 1000}),
        _numbers_count(2001, 20, {"Ring-billed Gull": 1000}),
        _numbers_count(2002, 500, {}),
    ]

    finding = _numbers("gulls", 1000, past)

    assert finding is not None
    assert finding.median_ratio_similar == 0
    assert "tallied a median of under 0.01 times as many gulls" in finding.text


def test_the_numbers_finding_shows_no_gap_from_an_era_that_happened_to_be_mild() -> None:
    """Gulls jump from 10 a count to 1,000 in 2015 whatever the weather, and most of the
    mildest counts fall late in the high era."""
    mild = {2000: 10, 2001: 11} | {year: 12 + i for i, year in enumerate(range(2022, 2030))}
    past = [
        _numbers_count(
            year,
            mild.get(year, 200 + year % 100),
            {"Ring-billed Gull": 10 if year < 2015 else 1000},
        )
        for year in range(2000, 2030)
    ]
    raw = [c.numbers["Ring-billed Gull"] for c in past]
    in_mild = [n for c, n in zip(past, raw, strict=True) if c.year in mild]
    others = [n for c, n in zip(past, raw, strict=True) if c.year not in mild]
    assert (median(in_mild), median(others)) == (1000, 10)

    finding = _numbers("gulls", 0, past)

    assert finding is not None
    assert (finding.similar_counts, finding.similar_compared) == (10, 9)
    assert (finding.other_counts, finding.other_compared) == (20, 20)
    assert (finding.median_ratio_similar, finding.median_ratio_other) == (1.0, 1.0)
    assert finding.text.startswith(
        "In the 10 mildest past counts (freezing degree-days 10 to 19), counters tallied a median"
        " of 1.0 times as many gulls as the average of the counts before each (up to 10),"
        " compared with 1.0 times in the other 20."
    )


def test_the_numbers_finding_leaves_out_counts_with_none_of_the_group_before() -> None:
    gulls = (0, 0, 4, 8, 2, 6)
    past = [
        _numbers_count(2000 + i, f, {"Ring-billed Gull": n} if n else {})
        for i, (f, n) in enumerate(zip((10, 20, 200, 300, 400, 500), gulls, strict=True))
    ]

    finding = _numbers("gulls", 1000, past)

    assert finding is not None
    # 2004: 2 over 12 / 4; 2005: 6 over 14 / 5. 2002 had only 0s before it.
    assert (finding.similar_compared, finding.median_ratio_similar) == (2, 1.4)
    assert (finding.other_compared, finding.median_ratio_other) == (1, 6.0)
    assert (
        " Left out: 0 of the 2 and 3 of the 4, with no count before or no gulls on the counts"
        " before."
    ) in finding.text


def test_the_numbers_finding_needs_a_count_compared_in_this_years_third() -> None:
    past = [_numbers_count(2000 + i, f, {"Ring-billed Gull": 10}) for i, f in enumerate((1, 2, 3))]

    assert _numbers("gulls", 0, past) is None


def test_the_numbers_finding_says_when_no_measure_beat_chance_for_the_total() -> None:
    past = [_numbers_count(2000 + i, f, {"Ring-billed Gull": 10}) for i, f in enumerate((1, 2, 3))]

    finding = _numbers("gulls", 3, past)

    assert finding is not None
    assert finding.text.endswith(
        "In past counts, nothing tested predicted total gulls better than the same values"
        " shuffled at random did."
    )


def test_the_numbers_finding_needs_past_counts_outside_this_years_third() -> None:
    past = [_numbers_count(2000, 10, {"Mallard": 5})]

    assert _numbers("waterfowl", 10, past) is None


def test_worth_noting_lists_unlikely_species_seen_and_species_new_to_the_count() -> None:
    species = [
        _species("Mallard", 0.9, ChanceSource.FOUND_RATE),
        _species("Snowy Owl", 0.2, ChanceSource.WITHOUT_WEATHER),
        _species("Smew", 0.01, ChanceSource.FOUND_RATE),
        _species("Gadwall", 0.1, ChanceSource.WITHOUT_WEATHER),
    ]
    sightings = RecentSightings(
        frozenset({"Mallard", "Snowy Owl", "Smew"}),
        (
            "Ross's Goose",
            "Smew",
            "gull sp.",
            "Cackling/Canada Goose",
            "Mallard x American Black Duck (hybrid)",
            "Mallard (Domestic type)",
        ),
    )

    noted = note(
        species, sightings, FoundHistory.of({2000: frozenset({"Mallard", "Smew"})}), 3.2, None, {}
    )

    assert [s.species for s in noted.seen_but_unlikely or ()] == ["Snowy Owl", "Smew"]
    assert noted.not_on_past_counts == ("Ross's Goose",)
    assert noted.items[:2] == (
        "Seen in the circle in the last 7 days but a long shot or unlikely on count day:"
        " Snowy Owl (20%), Smew (1%).",
        "Seen in the circle in the last 7 days under a name not found on any past count day:"
        " Ross's Goose.",
    )


MOU_SPECIES = [
    _species("Common Grackle", 0.9, ChanceSource.FOUND_RATE),
    _species("Snowy Owl", 0.2, ChanceSource.WITHOUT_WEATHER),
    _species("Smew", 0.1, ChanceSource.FOUND_RATE),
    _species("Gadwall", 0.05, ChanceSource.WITHOUT_WEATHER),
    _species("Ross's Gull", 0.0499, ChanceSource.FOUND_RATE),
    _species("Snow Bunting", 0.04, ChanceSource.FOUND_RATE),
    _species("Mallard", 1.0, ChanceSource.FOUND_RATE),
]
MOU_STATUSES = {
    "Common Grackle": MouStatus.OCCASIONAL,
    "Snowy Owl": MouStatus.OCCASIONAL,
    "Smew": MouStatus.RARE,
    "Gadwall": MouStatus.FIRST,
    "Ross's Gull": MouStatus.RARE,
    "Snow Bunting": MouStatus.OCCASIONAL,
    "Mallard": MouStatus.PLAIN,
}


def test_mou_marks_list_only_rare_and_first_species_even_occasional_ones_seen_this_week() -> None:
    sightings = RecentSightings(
        frozenset({"Common Grackle", "Snowy Owl", "Mallard", "Ross's Gull", "Snow Bunting"}), ()
    )
    past = {2000: frozenset({"Common Grackle", "Smew"}), 2001: frozenset({"Smew"})}

    noted = note(MOU_SPECIES, sightings, FoundHistory.of(past), 3, None, MOU_STATUSES)

    assert [(m.species.species, m.status, m.found_on) for m in noted.mou_marks or ()] == [
        ("Smew", MouStatus.RARE, 2),
        ("Gadwall", MouStatus.FIRST, 0),
    ]


def test_without_ebird_mou_marks_still_list_rare_and_first_species() -> None:
    noted = note(MOU_SPECIES, None, FoundHistory.of({2000: frozenset()}), 3, None, MOU_STATUSES)

    assert [m.species.species for m in noted.mou_marks or ()] == ["Smew", "Gadwall"]


def test_without_ebird_worth_noting_leaves_the_sightings_out() -> None:
    noted = note(
        [_species("Mallard", 0.9, ChanceSource.FOUND_RATE)],
        None,
        FoundHistory.of({2000: frozenset()}),
        1,
        None,
        {},
    )

    assert (noted.seen_but_unlikely, noted.not_on_past_counts) == (None, None)
    assert noted.items == (
        "Expected species total 1, compared with the record of 0 in 2000 and 0 on the last count,"
        " in 2000.",
    )


def test_weather_moved_keeps_the_five_largest_weather_model_changes_of_5_points_or_more() -> None:
    species = [
        _species("A", 0.50, ChanceSource.WEATHER, 0.10),
        _species("B", 0.50, ChanceSource.WEATHER, 0.80),
        _species("C", 0.50, ChanceSource.WEATHER, 0.45),
        _species("D", 0.50, ChanceSource.WEATHER, 0.46),
        _species("E", 0.50, ChanceSource.WEATHER, 0.60),
        _species("F", 0.50, ChanceSource.WEATHER, 0.65),
        _species("G", 0.50, ChanceSource.WEATHER, 0.30),
        _species("H", 0.50, ChanceSource.WITHOUT_WEATHER, 0.50),
    ]

    noted = note(species, None, FoundHistory.of({2000: frozenset()}), 4, None, {})

    assert [s.species for s in noted.weather_moved] == ["A", "B", "G", "F", "E"]
    assert noted.items[0].startswith(
        "Chances that change most when weather is left out: A 50% (10% without weather), B 50%"
    )


def test_weather_moved_leaves_out_what_an_added_measure_moved() -> None:
    # Weather moves A 2 points and its added measure 38 more; weather alone moves B 10.
    species = [
        SpeciesForecast("A", 0.90, ChanceSource.WEATHER, 0.52, 0.50, "lakes_frozen_share"),
        SpeciesForecast("B", 0.30, ChanceSource.WEATHER, 0.60, 0.50, "lakes_frozen_share"),
    ]

    noted = note(species, None, FoundHistory.of({2000: frozenset()}), 4, None, {})

    assert [s.species for s in noted.weather_moved] == ["B"]
    assert noted.items[0].endswith(": B 60% (50% without weather).")


def test_the_record_is_the_first_count_to_reach_it_and_last_count_the_latest() -> None:
    past = {
        2003: frozenset({"A"}),
        2001: frozenset({"A", "B", "C"}),
        2000: frozenset({"A", "B"}),
        2002: frozenset({"A", "C", "D"}),
    }

    noted = note([], None, FoundHistory.of(past), 2.6, None, {})

    assert (noted.record, noted.last_count) == (PastTotal(2001, 3), PastTotal(2003, 1))
    assert noted.items == (
        "Expected species total 3, compared with the record of 3 in 2001 and 1 on the last count,"
        " in 2003.",
    )


def test_outlook_marks_forecast_species_it_covers_by_direction_in_chance_order() -> None:
    outlook = IrruptionOutlook(
        (),
        "Summary.",
        {
            "Pine Grosbeak": Direction.EXPECTED_SCARCE,
            "Red Crossbill": Direction.EXPECTED_IN,
            "Pine Siskin": Direction.EXPECTED_IN,
            "Bohemian Waxwing": Direction.EXPECTED_SCARCE,
        },
    )
    species = [
        _species("Pine Siskin", 0.6, ChanceSource.FOUND_RATE),
        _species("Mallard", 0.5, ChanceSource.FOUND_RATE),
        _species("Pine Grosbeak", 0.2, ChanceSource.FOUND_RATE),
        _species("Red Crossbill", 0.1, ChanceSource.FOUND_RATE),
    ]

    noted = note(species, None, FoundHistory.of({2000: frozenset()}), 1.4, outlook, {})

    assert [(m.species.species, m.direction) for m in noted.outlook_marks or ()] == [
        ("Pine Siskin", Direction.EXPECTED_IN),
        ("Pine Grosbeak", Direction.EXPECTED_SCARCE),
        ("Red Crossbill", Direction.EXPECTED_IN),
    ]
    assert noted.items[:2] == (
        "Irruption outlook for Minnesota, expected in: Pine Siskin (60%), Red Crossbill (10%).",
        "Irruption outlook for Minnesota, expected scarce: Pine Grosbeak (20%).",
    )


def test_without_an_outlook_worth_noting_marks_no_species() -> None:
    species = [_species("Pine Siskin", 0.6, ChanceSource.FOUND_RATE)]

    noted = note(species, None, FoundHistory.of({2000: frozenset()}), 1, None, {})

    assert noted.outlook_marks is None
    assert not any("Irruption outlook" in item for item in noted.items)


@pytest.mark.parametrize(
    ("discharge", "counts", "text"),
    [
        (4510.4, (1000.0, 2000.0, 4510.0, 9000.0), "higher than on 2 of 4 past count days."),
        (1500.0, (1000.0, 2000.0, 3000.0), "lower than on 2 of 3 past count days."),
        (1500.0, (1500.0, 1500.0), "the same as on all 2 past count days."),
    ],
    ids=["higher", "lower", "all-same"],
)
def test_river_discharge_reads_compared_with_past_count_days(
    discharge: float, counts: tuple[float, ...], text: str
) -> None:
    latest = LatestDischarge("Example River at Town", date(2026, 12, 7), discharge, counts)

    ranked = river_rank(latest)

    assert ranked.text == f"Example River at Town: {round(discharge):,} ft³/s on December 7, {text}"
    assert ranked.below + ranked.same + ranked.above == ranked.past_counts == len(counts)


def test_a_gauge_with_no_past_count_day_is_left_out_of_the_discussion() -> None:
    past = [_count(2000 + i) for i in range(3)]
    rivers = (
        LatestDischarge("Kept", date(2026, 12, 7), 100.0, (50.0,)),
        LatestDischarge("New gauge", date(2026, 12, 7), 100.0, ()),
    )

    discussion = discuss_weather(_inputs(), _past(past), [], GROUPS, rivers, (), {})

    assert [r.gauge for r in discussion.rivers] == ["Kept"]
