from dataclasses import replace

import pytest

from cbc_forecast.forecast.choose import (
    CandidateScore,
    ChanceSource,
    Selection,
    check_total,
    score_candidate,
    select,
)
from cbc_forecast.model.data import CountYear
from cbc_forecast.model.fit import Prediction
from cbc_forecast.model.validate import HeldOutYear, SpeciesScore, Validation

SELECTION = Selection(helped=frozenset({"Snowy Owl"}), modeled=frozenset({"Snowy Owl", "Smew"}))


def _prediction(chances: dict[str, float]) -> Prediction:
    return Prediction(chances, sum(chances.values()), 0, 0)


def _held_out(year: int, found: int, weather: float, without: float) -> HeldOutYear:
    """A held-out year whose Snowy Owl chance differs by model; Mallard is a sure thing."""
    species = frozenset(f"species {n}" for n in range(found))
    prior = (CountYear(year - 1, frozenset({"Mallard"}), None),)
    return HeldOutYear(
        CountYear(year, species, None),
        _prediction({"Mallard": 1.0, "Snowy Owl": weather}),
        _prediction({"Mallard": 1.0, "Snowy Owl": without}),
        prior,
    )


def test_weather_is_used_only_where_it_beat_the_model_without_it() -> None:
    validation = Validation(
        years_scored=10,
        total_mae_model=0.0,
        total_mae_without_weather=0.0,
        total_mae_baseline=0.0,
        total_interval_coverage=0.0,
        species=(
            SpeciesScore("Snowy Owl", 0.10, 0.12, 0.2),
            SpeciesScore("Smew", 0.12, 0.12, 0.2),
            SpeciesScore("Gadwall", 0.15, 0.11, 0.2),
        ),
    )

    selection = select(validation, ["Snowy Owl", "Smew", "Gadwall"])

    assert selection.helped == {"Snowy Owl"}
    assert [selection.source(s) for s in ("Snowy Owl", "Smew", "Mallard")] == [
        ChanceSource.WEATHER,
        ChanceSource.WITHOUT_WEATHER,
        ChanceSource.FOUND_RATE,
    ]


def test_each_species_takes_the_chance_of_its_selected_model() -> None:
    weather = _prediction({"Mallard": 0.9, "Snowy Owl": 0.6, "Smew": 0.4})
    without = _prediction({"Mallard": 0.9, "Snowy Owl": 0.2, "Smew": 0.1})

    assert SELECTION.chance(weather, without, "Snowy Owl") == 0.6
    assert SELECTION.chance(weather, without, "Smew") == 0.1
    assert SELECTION.total(weather, without) == pytest.approx(0.9 + 0.6 + 0.1)


def test_the_range_comes_from_the_selected_totals_held_out_errors() -> None:
    # Predicted total is 1.5 each year with weather, 1.0 without; actual totals run 0 to 10.
    held_out = [_held_out(2000 + n, found=n, weather=0.5, without=0.0) for n in range(11)]

    check = check_total(held_out, SELECTION)

    # Errors are -1.5 to 8.5 in steps of 1: the 10th percentile is -0.5, the 90th 7.5.
    assert check.years == 11
    assert (check.error_low, check.error_high) == pytest.approx((-0.5, 7.5))
    assert check.mae == pytest.approx(sum(abs(n - 1.5) for n in range(11)) / 11)
    # History is the one species found the year before.
    assert check.mae_history == pytest.approx(sum(abs(n - 1) for n in range(11)) / 11)


def test_the_range_follows_the_without_weather_chance_for_species_weather_did_not_help() -> None:
    held_out = [_held_out(2000 + n, found=n, weather=0.5, without=0.0) for n in range(11)]
    no_weather = Selection(helped=frozenset(), modeled=frozenset({"Snowy Owl"}))

    check = check_total(held_out, no_weather)

    assert (check.error_low, check.error_high) == pytest.approx((0.0, 8.0))


def _validation(*species: SpeciesScore) -> Validation:
    return Validation(
        years_scored=10,
        total_mae_model=0.0,
        total_mae_without_weather=0.0,
        total_mae_baseline=0.0,
        total_interval_coverage=0.0,
        species=species,
    )


def _score(species: str, candidate: str, before: float, after: float) -> CandidateScore:
    return CandidateScore(species, candidate, False, before, after)


def test_a_candidate_is_added_only_where_it_beats_the_species_selected_version() -> None:
    validation = _validation(
        SpeciesScore("Snowy Owl", 0.10, 0.12, 0.2), SpeciesScore("Smew", 0.2, 0.1, 0.2)
    )
    scores = [
        _score("Snowy Owl", "river", 0.10, 0.08),
        _score("Snowy Owl", "snow", 0.10, 0.07),
        _score("Snowy Owl", "lakes", 0.10, 0.07),
        _score("Smew", "river", 0.10, 0.10),
        _score("Smew", "lakes", 0.10, 0.11),
    ]

    selection = select(validation, ["Snowy Owl", "Smew"], scores)

    assert selection.helped == {"Snowy Owl"}
    # Lakes and snow tie at the lowest score; the first name wins. Smew's tie doesn't count.
    assert selection.added == {"Snowy Owl": "lakes"}


def test_a_species_whose_added_candidate_has_no_chance_falls_back_to_its_version() -> None:
    weather = _prediction({"Mallard": 0.9, "Snowy Owl": 0.6, "Smew": 0.4})
    without = _prediction({"Mallard": 0.9, "Snowy Owl": 0.2, "Smew": 0.1})
    selection = replace(SELECTION, added={"Snowy Owl": "lakes", "Smew": "river"})
    with_candidates = {"lakes": {"Snowy Owl": 0.75}}

    assert selection.chance(weather, without, "Snowy Owl", with_candidates) == 0.75
    assert selection.added_input("Snowy Owl", with_candidates) == "lakes"
    assert selection.chance(weather, without, "Smew", with_candidates) == 0.1
    assert selection.added_input("Smew", with_candidates) is None
    assert selection.total(weather, without, with_candidates) == pytest.approx(0.9 + 0.75 + 0.1)


def test_the_range_follows_an_added_candidates_chance() -> None:
    held_out = [
        replace(
            _held_out(2000 + n, found=n, weather=0.5, without=0.0),
            with_candidates={"lakes": {"Snowy Owl": 1.0}},
        )
        for n in range(11)
    ]
    with_lakes = replace(SELECTION, added={"Snowy Owl": "lakes"})

    check = check_total(held_out, with_lakes)

    # Predicted total is 2.0 each year, so errors run -2 to 8 in steps of 1.
    assert (check.error_low, check.error_high) == pytest.approx((-1.0, 7.0))


def test_a_candidate_is_scored_against_each_species_selected_version() -> None:
    validation = _validation(
        SpeciesScore("Snowy Owl", 0.10, 0.12, 0.2), SpeciesScore("Smew", 0.2, 0.15, 0.2)
    )
    # Neither species is found in these years, so each Brier score is the chance squared.
    held_out = [
        replace(
            _held_out(2000 + n, found=0, weather=0.5, without=0.0),
            with_candidates={"lakes": {"Snowy Owl": 0.3, "Smew": 0.4}},
        )
        for n in range(3)
    ]

    scores = score_candidate(held_out, validation, SELECTION, "lakes")

    assert [(s.species, s.uses_weather, s.brier_before) for s in scores] == [
        ("Snowy Owl", True, 0.10),
        ("Smew", False, 0.15),
    ]
    assert [s.brier_with for s in scores] == pytest.approx([0.09, 0.16])
    assert [s.improves for s in scores] == [True, False]
