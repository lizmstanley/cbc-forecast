from dataclasses import replace

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from cbc_forecast.model import fit, permutation
from cbc_forecast.model.candidates import Candidate
from cbc_forecast.model.data import CountYear, Inputs
from cbc_forecast.model.fit import REGULARIZATION_C, Model
from cbc_forecast.model.permutation import (
    BLOCK_YEARS,
    WEATHER,
    MeasureTest,
    adjusted_p_values,
    all_corrected,
    block_order,
    corrected,
    fit_predict,
    measure_tests,
    shuffles_for,
    weather_passes,
    year_blocks,
)
from cbc_forecast.model.report import UngroupedSpeciesError
from cbc_forecast.model.validate import (
    HeldOutYear,
    add_candidate,
    brier,
    leave_one_year_out,
    score,
)

YEARS = 50
SHUFFLES = 999
WATER = "open_water"
NOISE = "noise"
WATER_CANDIDATE = Candidate(WATER, "open water")
NOISE_CANDIDATE = Candidate(NOISE, "noise")
GROUPS = {
    "Snow Bunting": "ground feeders",
    "Common Goldeneye": "waterfowl",
    "Gadwall": "dabblers",
}


def _counts(seed: int = 6) -> list[CountYear]:
    """Made-up years where Snow Bunting follows snow depth, Common Goldeneye follows open water,
    and Gadwall is found at random. Mallard is found every year. One year has no weather and
    one has no open water value."""
    rng = np.random.default_rng(seed)
    counts = []
    for i in range(YEARS):
        snow, water = float(rng.uniform(0, 12)), float(rng.uniform(0, 1))
        inputs = Inputs(
            low_f=float(rng.normal(10, 8)),
            high_f=float(rng.normal(25, 8)),
            mean_wind_mph=float(rng.uniform(2, 20)),
            precip_in=float(rng.exponential(0.05)),
            snow_depth_in=snow,
            freezing_degree_days=float(rng.uniform(0, 250)),
            participants=int(rng.integers(30, 120)),
            count_year=1966 + i,
        )
        found = {"Mallard"}
        if rng.random() < 1 / (1 + np.exp(-(snow - 6) * 1.2)):
            found.add("Snow Bunting")
        if rng.random() < 1 / (1 + np.exp(-(water - 0.5) * 12)):
            found.add("Common Goldeneye")
        if rng.random() < 0.5:
            found.add("Gadwall")
        values = {WATER: water, NOISE: float(rng.normal())}
        counts.append(CountYear(1966 + i, frozenset(found), inputs, values))
    counts[12] = replace(counts[12], inputs=None)
    counts[30] = replace(counts[30], candidates={NOISE: counts[30].candidates[NOISE]})
    return counts


def _change(held_out: list[HeldOutYear], species: str, before: str, after: str) -> float:
    """Brier score with `after`'s chance minus with `before`'s: each "weather", "without", or a
    candidate's name."""

    def chance(name: str) -> float:
        return brier(
            held_out,
            species,
            lambda h, s: (
                h.chance(s)
                if name == "weather"
                else h.chance_without_weather(s)
                if name == "without"
                else h.with_candidates[name][s]
            ),
        )

    return chance(after) - chance(before)


def _scikit_learn_fit() -> Pipeline:
    """The model's fit, run to the minimum."""
    regression = LogisticRegression(C=REGULARIZATION_C, tol=1e-12, max_iter=10_000)
    return make_pipeline(StandardScaler(), regression)


def test_the_batched_fit_matches_the_scikit_learn_fit() -> None:
    rng = np.random.default_rng(3)
    design = rng.normal(size=(4, 40, 3)) * [1.0, 10.0, 0.1]
    design[3, :, 1] = 7.0
    found = (rng.random((4, 40)) < 0.4).astype(np.float64)
    target = rng.normal(size=(4, 3))

    chances = fit_predict(design, np.ones((4, 40)), found, target)

    expected = [
        _scikit_learn_fit().fit(design[p], found[p]).predict_proba(target[p : p + 1])[0, 1]
        for p in range(4)
    ]
    assert chances == pytest.approx(expected, abs=1e-6)


def test_unused_row_slots_do_not_change_the_fit() -> None:
    rng = np.random.default_rng(4)
    design = rng.normal(size=(1, 30, 2))
    found = (rng.random((1, 30)) < 0.5).astype(np.float64)
    weights = np.ones((1, 30))
    weights[0, 20:] = 0.0
    padded = design.copy()
    padded[0, 20:] = 1e6

    assert fit_predict(padded, weights, found, design[:, 0]) == pytest.approx(
        fit_predict(design[:, :20], weights[:, :20], found[:, :20], design[:, 0])
    )


def _tight_fit(features: np.ndarray, found: np.ndarray) -> Pipeline:
    return _scikit_learn_fit().fit(features, found)


def test_real_changes_match_leave_one_year_out_with_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The model stops at scikit-learn's default tolerance, a little short of the minimum the
    # batched fit reaches, so this fits it to the same minimum.
    monkeypatch.setattr(fit, "_fit_species", _tight_fit)
    counts = _counts()
    species = Model(counts).modeled
    held_out = leave_one_year_out(counts)
    validation = {s.species: s for s in score(held_out, species).species}

    tests = measure_tests(counts, species, GROUPS, [WATER_CANDIDATE])

    weather = {t.group: t for t in tests if t.measure == WEATHER}
    for s in species:
        expected = validation[s].brier_model - validation[s].brier_without_weather
        assert weather[GROUPS[s]].change == pytest.approx(expected, abs=1e-8)
    uses_weather = {s for s in species if weather[GROUPS[s]].passes}
    with_water = add_candidate(held_out, counts, WATER, uses_weather, set(species) - uses_weather)
    water = {t.group: t for t in tests if t.measure == WATER}
    for s in species:
        version = "weather" if s in uses_weather else "without"
        expected = _change(with_water, s, version, WATER)
        assert water[GROUPS[s]].change == pytest.approx(expected, abs=1e-8)


def test_measures_pass_only_for_the_groups_they_predict() -> None:
    counts = _counts()
    species = Model(counts).modeled

    tests = measure_tests(counts, species, GROUPS, [WATER_CANDIDATE, NOISE_CANDIDATE])

    passed = {(t.measure, t.group) for t in tests if t.passes}
    assert passed == {(WEATHER, "ground feeders"), (WATER, "waterfowl")}
    goldeneye = next(t for t in tests if (t.measure, t.group) == (WATER, "waterfowl"))
    assert (goldeneye.species, goldeneye.share_beaten) == (1, 1.0)
    # The two passing tests tie at the lowest p-value, so both rank 2 of 9.
    passing = [t for t in tests if t.passes]
    assert [t.p_value for t in passing] == [1 / (1 + SHUFFLES)] * 2
    assert [t.adjusted_p_value for t in passing] == pytest.approx([9 / 2 / (1 + SHUFFLES)] * 2)
    assert goldeneye.change < goldeneye.shuffled_median


def test_real_detail_changes_match_leave_one_year_out_without_weather(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fit, "_fit_species", _tight_fit)
    counts = _counts()
    species = Model(counts).modeled
    held_out = leave_one_year_out(counts)

    tests = measure_tests(counts, species, GROUPS, [], [WATER_CANDIDATE])

    with_water = add_candidate(held_out, counts, WATER, set(), set(species))
    water = {t.group: t for t in tests if t.measure == WATER}
    for s in species:
        expected = _change(with_water, s, "without", WATER)
        assert water[GROUPS[s]].change == pytest.approx(expected, abs=1e-8)


def test_weather_details_are_their_own_family_and_leave_the_other_tests_as_they_are(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A smaller step makes the family's shuffle count depend on its size: 3 tests need 59.
    monkeypatch.setattr(permutation, "SHUFFLES_STEP", 20)
    counts = _counts()
    species = Model(counts).modeled
    before = measure_tests(counts, species, GROUPS, [NOISE_CANDIDATE])

    tests = measure_tests(counts, species, GROUPS, [NOISE_CANDIDATE], [WATER_CANDIDATE])

    assert tests[: len(before)] == before
    details = tests[len(before) :]
    assert [(t.measure, t.is_weather_detail, t.shuffles) for t in details] == [
        (WATER, True, 59)
    ] * 3
    assert [t.group for t in details if t.passes] == ["waterfowl"]
    water = next(t for t in details if t.passes)
    # Corrected over the 3 detail tests only, not the 9 others.
    assert water.adjusted_p_value == pytest.approx(3 / (1 + 59))


def test_weather_and_candidates_run_enough_shuffles_for_their_family(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A smaller step makes the family's shuffle count depend on its size: 9 tests need 179.
    monkeypatch.setattr(permutation, "SHUFFLES_STEP", 20)
    counts = _counts()
    species = Model(counts).modeled

    tests = measure_tests(counts, species, GROUPS, [WATER_CANDIDATE, NOISE_CANDIDATE])

    assert {t.shuffles for t in tests} == {179}
    water = next(t for t in tests if (t.measure, t.group) == (WATER, "waterfowl"))
    assert water.p_value == 1 / (1 + 179)
    assert water.passes


@pytest.mark.parametrize(
    ("family", "shuffles"),
    [(1, 999), (40, 999), (50, 999), (51, 1999), (64, 1999), (101, 2999)],
)
def test_shuffles_let_a_test_no_shuffle_beats_pass_its_family_alone(
    family: int, shuffles: int
) -> None:
    assert shuffles_for(family) == shuffles
    assert 1 / (1 + shuffles) <= 0.05 / family


def test_the_shuffles_repeat_run_to_run() -> None:
    counts = _counts()
    species = Model(counts).modeled

    first = measure_tests(counts, species, GROUPS, [NOISE_CANDIDATE])

    assert first == measure_tests(counts, species, GROUPS, [NOISE_CANDIDATE])


def test_a_candidate_is_tested_only_for_its_own_groups() -> None:
    counts = _counts()
    species = Model(counts).modeled
    scoped = Candidate(WATER, "open water", frozenset({"waterfowl", "owls"}))

    tests = measure_tests(counts, species, GROUPS, [scoped])

    water = [t for t in tests if t.measure == WATER]
    assert [t.group for t in water] == ["waterfowl"]
    every = measure_tests(counts, species, GROUPS, [WATER_CANDIDATE])
    same = next(t for t in every if (t.measure, t.group) == (WATER, "waterfowl"))
    # The other groups' species don't change the group's predictions or its shuffles.
    assert (water[0].change, water[0].p_value) == (same.change, same.p_value)
    # 3 weather tests and 1 candidate test, where testing every group makes 6.
    assert (len(tests), len(every)) == (4, 6)


def test_every_species_needs_a_group() -> None:
    counts = _counts()

    with pytest.raises(UngroupedSpeciesError) as error:
        measure_tests(counts, Model(counts).modeled, {"Gadwall": "dabblers"}, [])

    assert error.value.species == ("Common Goldeneye", "Snow Bunting")


def test_blocks_can_start_before_the_first_year_given() -> None:
    years = list(range(1968, 1980))

    own = year_blocks(years)
    from_fitted = year_blocks(years, origin=1967)

    assert [len(b) for b in own] == [10, 2]
    assert [len(b) for b in from_fitted] == [9, 3]


def test_adjusted_p_values_follow_benjamini_hochberg() -> None:
    # Sorted: 0.01, 0.03, 0.04, 0.2, scaled by 4 / rank to 0.04, 0.06, 0.0533, 0.2; each then
    # takes the lowest scaled value at or above its rank.
    adjusted = adjusted_p_values([0.01, 0.04, 0.03, 0.2], 4)

    assert adjusted == pytest.approx([0.04, 0.16 / 3, 0.16 / 3, 0.2])


def test_tests_left_out_of_the_family_count_as_p_of_1() -> None:
    p_values = [0.01, 0.04, 0.03, 0.2]

    assert adjusted_p_values(p_values, 8) == pytest.approx(
        adjusted_p_values([*p_values, 1.0, 1.0, 1.0, 1.0], 8)[:4]
    )
    assert adjusted_p_values([0.5], 4) == pytest.approx([1.0])


@pytest.mark.parametrize(
    ("change", "p_value", "family", "passes"),
    [
        pytest.param(-0.001, 0.05, 1, True, id="at-the-cutoff"),
        pytest.param(-0.001, 0.055, 1, False, id="past-the-cutoff"),
        pytest.param(0.0, 0.01, 1, False, id="no-better-than-without"),
        pytest.param(0.001, 0.005, 1, False, id="worse-but-beats-the-shuffles"),
        pytest.param(-0.001, 0.01, 40, False, id="beats-the-shuffles-but-not-the-correction"),
    ],
)
def test_a_measure_passes_only_when_it_improves_and_its_adjusted_p_value_is_under_5_percent(
    change: float, p_value: float, family: int, passes: bool
) -> None:
    test = MeasureTest(WEATHER, "owls", 2, change, 0.001, 1 - p_value, p_value, 999)

    assert corrected([test], family)[0].passes is passes


def test_blocks_hold_each_run_of_ten_count_years() -> None:
    # 1970 has no count with inputs.
    years = [1968, 1969, *range(1971, 1990)]

    blocks = year_blocks(years)

    assert [[years[i] for i in b] for b in blocks] == [
        [1968, 1969, 1971, 1972, 1973, 1974, 1975, 1976, 1977],
        list(range(1978, 1988)),
        [1988, 1989],
    ]


def test_a_shuffle_moves_each_count_only_within_its_block() -> None:
    years = np.arange(1968, 2026)
    blocks = year_blocks(years.tolist())
    rng = np.random.default_rng(0)

    orders = [block_order(rng, blocks) for _ in range(50)]

    for order in orders:
        assert sorted(order) == list(range(len(years)))
        assert np.all(np.abs(years[order] - years) < BLOCK_YEARS)
        assert np.all((years[order] - 1968) // BLOCK_YEARS == (years - 1968) // BLOCK_YEARS)
    moved = np.mean([order != np.arange(len(years)) for order in orders], axis=0)
    assert np.all(moved > 0)


def _passing_test(measure: str, group: str, p_value: float) -> MeasureTest:
    return MeasureTest(measure, group, 2, -0.001, 0.001, 1 - p_value, p_value, 999)


def test_an_adjusted_p_value_that_ties_the_cutoff_passes() -> None:
    p_values = [0.001, 0.010, 0.025, 0.2, 0.3, 0.4]

    # 0.025 * 6 / 3 is exactly 0.05, which floating point lands a hair above.
    tests = corrected([_passing_test("snow", str(p), p) for p in p_values], 6)

    assert [t.passes for t in tests] == [True, True, True, False, False, False]


def test_weather_counts_every_candidate_test_it_has_not_seen() -> None:
    others = [_passing_test(WEATHER, f"group {n}", 0.5) for n in range(7)]
    weather = [_passing_test(WEATHER, "owls", 0.004), *others]

    # Over 8 tests, 0.004 adjusts to 0.032; over 40, to 0.16.
    assert weather_passes(weather, 0) == {"owls"}
    assert weather_passes(weather, 32) == set()


def test_weather_passes_only_where_it_was_decided_before_the_candidate_tests() -> None:
    weather = [_passing_test(WEATHER, "owls", 0.004)]
    candidates = [_passing_test("snow", f"group {n}", 0.001) for n in range(31)]

    tests = all_corrected([*weather, *candidates], weather_groups=set())

    # Rank 32 of 32: 0.004 adjusts to 0.004, under the cutoff, but weather was decided first.
    assert tests[0].adjusted_p_value == pytest.approx(0.004)
    assert not tests[0].passes
    assert all(t.passes for t in tests[1:])
