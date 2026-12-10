import math
from collections.abc import Sequence

import numpy as np
import pytest
from numpy.typing import NDArray

from cbc_forecast.model import species_tests as species_tests_module
from cbc_forecast.model.candidates import REGIONAL_LAKES_FROZEN
from cbc_forecast.model.data import CountYear, Inputs
from cbc_forecast.model.permutation import year_blocks
from cbc_forecast.model.species_tests import (
    FREEZING,
    StatedTest,
    holm,
    species_tests,
)

YEARS = 50
# Enough for a lone test of the 3 to pass Holm's first step.
SHUFFLES = 999


def _counts(seed: int = 3) -> list[CountYear]:
    """Made-up counts where Common Goldeneye rises with freezing degree-days, Bald Eagle rises
    only with the year, and regional lake ice is known from the 6th count on."""
    rng = np.random.default_rng(seed)
    counts = []
    for i in range(YEARS):
        freezing = float(rng.uniform(0, 250))
        inputs = Inputs(10.0, 25.0, 8.0, 0.0, 4.0, freezing, int(rng.integers(30, 120)), 1970 + i)
        numbers = {
            "Common Goldeneye": round(math.expm1(freezing / 60 + rng.normal(0, 0.3))),
            "Bald Eagle": round(math.expm1(i / 12 + rng.normal(0, 0.3))),
        }
        lakes = {REGIONAL_LAKES_FROZEN: float(rng.uniform(0, 1))} if i >= 5 else {}
        counts.append(
            CountYear(
                1970 + i,
                frozenset(s for s, n in numbers.items() if n > 0),
                inputs,
                lakes,
                {s: n for s, n in numbers.items() if n > 0},
            )
        )
    return counts


def test_a_species_that_follows_the_measure_passes_and_one_that_does_not_fails() -> None:
    tests = {(t.stated.species, t.stated.measure): t for t in species_tests(_counts())}

    goldeneye = tests["Common Goldeneye", FREEZING]
    eagle = tests["Bald Eagle", REGIONAL_LAKES_FROZEN]
    assert goldeneye.coefficient > 0
    assert goldeneye.shuffles == SHUFFLES
    assert goldeneye.p_value == 1 / (1 + SHUFFLES)
    assert goldeneye.adjusted_p_value == pytest.approx(3 / (1 + SHUFFLES))
    assert goldeneye.passes
    assert goldeneye.counts == YEARS
    assert eagle.counts == YEARS - 5
    assert not eagle.passes


def test_an_effect_against_the_stated_direction_does_not_pass() -> None:
    fewer = StatedTest("Common Goldeneye", FREEZING, expects_more=False)

    (test,) = species_tests(_counts(), [fewer])

    assert test.coefficient > 0
    assert test.p_value == 1.0
    assert not test.passes


def test_a_measure_on_too_few_counts_is_not_run() -> None:
    counts = [
        CountYear(c.year, c.found, c.inputs, {}, c.numbers) if c.year % 3 else c for c in _counts()
    ]

    tests = species_tests(counts)

    assert [t.stated.measure for t in tests] == [FREEZING]


def test_shuffle_blocks_start_at_the_first_fitted_count(monkeypatch: pytest.MonkeyPatch) -> None:
    origins: list[int | None] = []

    def recording(years: Sequence[int], origin: int | None = None) -> tuple[NDArray[np.intp], ...]:
        origins.append(origin)
        return year_blocks(years, origin)

    monkeypatch.setattr(species_tests_module, "year_blocks", recording)

    species_tests(_counts(), [StatedTest("Bald Eagle", REGIONAL_LAKES_FROZEN, expects_more=True)])

    # Regional lake ice starts at the 6th count, 1975; the group tests' blocks start at 1970.
    assert origins == [1970]


def test_the_shuffles_repeat_run_to_run() -> None:
    assert species_tests(_counts()) == species_tests(_counts())


def test_holm_scales_each_p_value_by_its_rank_and_keeps_order() -> None:
    # Sorted 0.01, 0.02, 0.04: times 3, 2, 1 gives 0.03, 0.04, 0.04.
    assert holm([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])
