import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cbc_forecast.forecast.build import CountRecords, fit_models, forecast_species, store_models
from cbc_forecast.forecast.candidate_report import write_candidate_results
from cbc_forecast.forecast.freeze_report import write_regional_freeze
from cbc_forecast.model.candidates import OPEN_WATER_GROUPS, REGIONAL_LAKES_FROZEN, Candidate
from cbc_forecast.model.data import CountYear, Inputs
from cbc_forecast.model.fit import Model, NoCandidateValuesError
from cbc_forecast.model.species_tests import species_tests
from cbc_forecast.model.validate import add_candidate, has_enough_values, leave_one_year_out

YEARS = 60
OPEN_WATER = "open_water"


def _counts(seed: int = 11) -> list[CountYear]:
    """Made-up years where Common Goldeneye is found with more open water, a candidate measure
    the weather doesn't carry. Mallard is found every year, Gadwall at random."""
    rng = np.random.default_rng(seed)
    counts = []
    for i in range(YEARS):
        water = float(rng.uniform(0, 1))
        inputs = Inputs(
            low_f=float(rng.normal(10, 8)),
            high_f=float(rng.normal(25, 8)),
            mean_wind_mph=float(rng.uniform(2, 20)),
            precip_in=float(rng.exponential(0.05)),
            snow_depth_in=float(rng.uniform(0, 12)),
            freezing_degree_days=float(rng.uniform(0, 250)),
            participants=int(rng.integers(30, 120)),
            count_year=1966 + i,
        )
        found = {"Mallard"}
        if rng.random() < 1 / (1 + np.exp(-(water - 0.5) * 12)):
            found.add("Common Goldeneye")
        if rng.random() < 0.5:
            found.add("Gadwall")
        numbers = {s: 20 for s in found}
        counts.append(CountYear(1966 + i, frozenset(found), inputs, {OPEN_WATER: water}, numbers))
    return counts


def _inputs(count: CountYear) -> Inputs:
    assert count.inputs is not None
    return count.inputs


def test_a_candidate_becomes_an_input_before_the_recent_found_rate() -> None:
    model = Model(_counts(), use_weather=False, candidate=OPEN_WATER)

    assert model.terms == ("participants", "count_year", OPEN_WATER, "recent_found_rate")
    assert model.coefficients("Common Goldeneye")[OPEN_WATER] > 0.5
    assert abs(model.coefficients("Gadwall")[OPEN_WATER]) < 0.3


def test_a_missing_value_takes_the_mean_of_the_fitted_counts() -> None:
    counts = _counts()
    with_gap = [*counts[:20], replace(counts[20], candidates={}), *counts[21:]]
    model = Model(with_gap, candidate=OPEN_WATER)
    # The first count has no count before it, so it isn't fitted.
    mean = float(np.mean([c.candidates[OPEN_WATER] for c in with_gap[1:] if c.candidates]))
    target = _inputs(counts[40])

    missing = model.predict(target, {})

    assert missing == model.predict(target, {OPEN_WATER: mean})
    assert missing != model.predict(target, {OPEN_WATER: 0.9})


def test_only_the_named_species_are_fitted() -> None:
    model = Model(_counts(), candidate=OPEN_WATER, species={"Common Goldeneye"})

    assert model.modeled == ["Common Goldeneye"]
    assert model.frequencies == {"Mallard": 1.0}


def test_a_candidate_no_fitted_count_has_is_an_error() -> None:
    counts = [replace(c, candidates={}) for c in _counts()]

    with pytest.raises(NoCandidateValuesError) as error:
        Model(counts, candidate=OPEN_WATER)

    assert error.value.candidate == OPEN_WATER


@pytest.mark.parametrize(
    ("missing", "is_enough"),
    [pytest.param(30, True, id="half"), pytest.param(31, False, id="under-half")],
)
def test_a_candidate_needs_a_value_on_half_the_counts_with_inputs(
    missing: int, is_enough: bool
) -> None:
    counts = _counts()
    gaps = [replace(c, candidates={}) if i < missing else c for i, c in enumerate(counts)]
    no_inputs = [replace(c, inputs=None, candidates={}) for c in counts[:5]]

    assert has_enough_values(gaps + no_inputs, OPEN_WATER) is is_enough


def test_weather_details_are_kept_apart_from_the_candidates_and_their_report(
    tmp_path: Path,
) -> None:
    counts = _counts()
    detail = Candidate(OPEN_WATER, "open water")
    empty = Candidate("empty", "a detail with no readings")
    groups = {"Common Goldeneye": "waterfowl", "Gadwall": "dabblers", "Mallard": "dabblers"}

    models = fit_models(counts, [], groups, [detail, empty])
    write_candidate_results(tmp_path, models, counts, groups)

    assert (models.tested, models.untested, models.tested_details) == ((), (), (detail,))
    assert {t.measure for t in models.tests if t.is_weather_detail} == {OPEN_WATER}
    summary = json.loads((tmp_path / "candidates.json").read_text(encoding="utf-8"))
    assert (summary["tested"], summary["untested"]) == ({}, {})
    rows = (tmp_path / "measure_tests.csv").read_text(encoding="utf-8").splitlines()
    assert [row.split(",")[0] for row in rows[1:]] == ["weather", "weather"]


def test_a_measure_that_predicts_a_group_is_added_to_it_and_reported(tmp_path: Path) -> None:
    counts = _counts()
    empty = Candidate("empty", "a measure with no readings")
    groups = {"Common Goldeneye": "waterfowl", "Gadwall": "dabblers", "Mallard": "dabblers"}

    models = fit_models(counts, [Candidate(OPEN_WATER, "open water"), empty], groups)
    write_candidate_results(tmp_path, models, counts, groups)

    assert models.selection.added == {"Common Goldeneye": OPEN_WATER}
    assert models.selection.helped == set()
    assert (models.tested, models.untested) == ((Candidate(OPEN_WATER, "open water"),), (empty,))
    summary = json.loads((tmp_path / "candidates.json").read_text(encoding="utf-8"))
    assert summary["weather"] == {"groups_passed": [], "groups_used": [], "species": 0}
    assert summary["tested"][OPEN_WATER] == {
        "label": "open water",
        "counts": YEARS,
        "counts_with_value": YEARS,
        "groups_passed": ["waterfowl"],
        "groups_used": ["waterfowl"],
        "species": 1,
    }
    assert summary["untested"] == {
        "empty": {"label": "a measure with no readings", "counts": YEARS, "counts_with_value": 0}
    }
    after = summary["selected_chances"]["mean_brier_after"]
    assert after < summary["selected_chances"]["mean_brier_before"]
    rows = (tmp_path / "measure_tests.csv").read_text(encoding="utf-8").splitlines()
    assert [(row.split(",")[:3], row.split(",")[-1]) for row in rows[1:]] == [
        (["weather", "dabblers", "1"], "False"),
        (["weather", "waterfowl", "1"], "False"),
        ([OPEN_WATER, "dabblers", "1"], "False"),
        ([OPEN_WATER, "waterfowl", "1"], "True"),
    ]


def test_a_stored_forecast_holds_an_added_measure_to_its_fitted_range() -> None:
    counts = _counts()
    groups = {"Common Goldeneye": "waterfowl", "Gadwall": "dabblers", "Mallard": "dabblers"}
    records = CountRecords(2025, {c.year: c.found for c in counts}, 44, {}, {}, {})
    model = store_models(
        fit_models(counts, [Candidate(OPEN_WATER, "open water")], groups),
        counts,
        groups,
        records,
        2026,
    )
    top = max(c.candidates[OPEN_WATER] for c in counts[1:])
    future = replace(_inputs(counts[-1]), count_year=2026)

    def goldeneye(water: float) -> tuple[float, float]:
        (species,) = (
            s
            for s in forecast_species(model, future, {OPEN_WATER: water})
            if s.species == "Common Goldeneye"
        )
        assert species.added_input == OPEN_WATER and species.number is not None
        return species.chance, species.number.typical

    assert model.candidate_ranges[OPEN_WATER].high == top
    assert goldeneye(5.0) == pytest.approx(goldeneye(top))
    assert goldeneye(top)[0] > goldeneye(0.5)[0]


def test_regional_freeze_up_is_tested_for_its_groups_and_reported(tmp_path: Path) -> None:
    counts = [
        replace(c, candidates={REGIONAL_LAKES_FROZEN: c.candidates[OPEN_WATER]} if i >= 10 else {})
        for i, c in enumerate(_counts())
    ]
    groups = {"Common Goldeneye": "waterfowl", "Gadwall": "dabblers", "Mallard": "dabblers"}

    regional = Candidate(REGIONAL_LAKES_FROZEN, "regional lakes", OPEN_WATER_GROUPS)
    detail = Candidate(OPEN_WATER, "open water")
    models = fit_models(counts, [regional], groups, [detail])
    write_regional_freeze(tmp_path, models, counts, groups, species_tests(counts))

    text = (tmp_path / "regional_freeze.json").read_text(encoding="utf-8")
    summary = json.loads(text)
    measure = summary["measures"][REGIONAL_LAKES_FROZEN]
    assert (measure["counts"], measure["counts_with_value"]) == (YEARS, YEARS - 10)
    # Dabblers are outside the open-water groups, so only waterfowl is tested.
    assert [t["group"] for t in measure["chances"]] == ["waterfowl"]
    assert [t["group"] for t in measure["numbers"]] == ["waterfowl"]
    assert [t["group"] for t in measure["group_totals"]] == ["waterfowl"]
    # The weather detail's tests are their own family, not counted here.
    assert summary["tests_corrected_together"] == {"chances": 3, "numbers": 3, "group_totals": 5}
    assert summary["shuffles"] == {
        "chances": 999,
        "numbers": 999,
        "group_totals": 999,
        "species_tests": 999,
    }
    (goldeneye,) = measure["number_effects"]
    assert (goldeneye["group"], goldeneye["species"], goldeneye["positive"]) == ("waterfowl", 1, 1)
    assert goldeneye["mean_coefficient"] > 0.5
    assert [(t["species"], t["measure"]) for t in summary["species_tests"]] == [
        ("Bald Eagle", REGIONAL_LAKES_FROZEN),
        ("Common Goldeneye", REGIONAL_LAKES_FROZEN),
        ("Common Goldeneye", "freezing_degree_days"),
    ]
    # Summaries only: nothing per count.
    assert set(summary) == {
        "block_years",
        "false_discovery_rate",
        "measures",
        "shuffles",
        "species_tests",
        "tests_corrected_together",
    }


def test_a_species_rare_without_the_held_out_year_takes_its_found_rate() -> None:
    smew_years = (3, 10, 20, 30, 41)
    counts = [
        replace(c, found=c.found | {"Smew"}) if i in smew_years else c
        for i, c in enumerate(_counts())
    ]
    assert "Smew" in Model(counts).modeled

    held_out = add_candidate(leave_one_year_out(counts), counts, OPEN_WATER, {"Smew"}, set())

    # Without year 20, Smew is found in 4 of the other 58 fitted years.
    assert held_out[19].with_candidates[OPEN_WATER] == {"Smew": 4 / 58}


def test_a_held_out_year_without_the_value_keeps_each_version_chance() -> None:
    counts = _counts()[:30]
    counts[20] = replace(counts[20], candidates={})
    base = leave_one_year_out(counts)

    held_out = add_candidate(base, counts, OPEN_WATER, {"Common Goldeneye"}, {"Gadwall"})

    assert held_out[19].with_candidates[OPEN_WATER] == {
        "Common Goldeneye": base[19].prediction.chances["Common Goldeneye"],
        "Gadwall": base[19].without_weather.chances["Gadwall"],
    }
    assert held_out[18].with_candidates[OPEN_WATER] != {
        "Common Goldeneye": base[18].prediction.chances["Common Goldeneye"],
        "Gadwall": base[18].without_weather.chances["Gadwall"],
    }


def test_candidate_chances_come_from_each_species_version_without_the_held_out_year() -> None:
    counts = _counts()[:30]
    held = 20
    changed = list(counts)
    changed[held] = replace(counts[held], found=frozenset({"Mallard"}))

    def chances(years: list[CountYear]) -> dict[str, float]:
        held_out = add_candidate(
            leave_one_year_out(years), years, OPEN_WATER, {"Common Goldeneye"}, {"Gadwall"}
        )
        return dict(held_out[held - 1].with_candidates[OPEN_WATER])

    others = counts[:held] + counts[held + 1 :]
    target, values = _inputs(counts[held]), counts[held].candidates
    goldeneye = Model(others, candidate=OPEN_WATER, species={"Common Goldeneye"})
    gadwall = Model(others, use_weather=False, candidate=OPEN_WATER, species={"Gadwall"})
    assert chances(counts) == chances(changed)
    assert chances(counts) == {
        "Common Goldeneye": goldeneye.predict(target, values).chances["Common Goldeneye"],
        "Gadwall": gadwall.predict(target, values).chances["Gadwall"],
    }
