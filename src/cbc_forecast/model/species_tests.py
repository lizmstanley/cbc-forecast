import math
import zlib
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

from cbc_forecast.model.candidates import REGIONAL_LAKES_FROZEN
from cbc_forecast.model.data import CountYear
from cbc_forecast.model.permutation import (
    FALSE_DISCOVERY_RATE,
    Array,
    block_order,
    fitted_counts,
    shuffles_for,
    year_blocks,
)
from cbc_forecast.model.validate import MIN_CANDIDATE_SHARE

FREEZING = "freezing_degree_days"


@dataclass(frozen=True)
class StatedTest:
    """A single-species test, with the direction stated before it is run.

    @param measure: a candidate's name, or `FREEZING`.
    @param expects_more: whether more of the measure is expected to come with more birds found.
    """

    species: str
    measure: str
    expects_more: bool


# Stated in docs/method.md before they were run; changing one means stating it there first.
STATED_TESTS = (
    StatedTest("Bald Eagle", REGIONAL_LAKES_FROZEN, expects_more=True),
    StatedTest("Common Goldeneye", REGIONAL_LAKES_FROZEN, expects_more=True),
    StatedTest("Common Goldeneye", FREEZING, expects_more=True),
)


@dataclass(frozen=True)
class SpeciesTest:
    """How a measure moved one species' log(number found + 1), after allowing for the count
    year and participants, against the same fit with the measure shuffled among count years in
    the same block.

    @param counts: the counts fitted: those with inputs and a value of the measure.
    @param counts_found: how many of them found the species on count day.
    @param coefficient: the change in log(number + 1) for one standard deviation more of the
        measure.
    @param shuffled_median: the median coefficient over the shuffles.
    @param p_value: one-sided in the stated direction: (1 + shuffles at or beyond
        `coefficient`) / (1 + shuffles).
    @param shuffles: how many shuffles the test ran.
    @param adjusted_p_value: `p_value` adjusted by Holm over every stated test run.
    @param passes: in the stated direction, with an adjusted p-value at or under the cutoff.
    """

    stated: StatedTest
    counts: int
    counts_found: int
    coefficient: float
    shuffled_median: float
    p_value: float
    shuffles: int
    adjusted_p_value: float = 1.0
    passes: bool = False

    @property
    def number_plus_one_change(self) -> float:
        """The coefficient as a share change in (number found + 1) per standard deviation of
        the measure; below 0 is fewer."""
        return math.expm1(self.coefficient)


def species_tests(
    counts: Sequence[CountYear], stated: Sequence[StatedTest] = STATED_TESTS
) -> tuple[SpeciesTest, ...]:
    """Runs each stated test whose measure has enough values, `shuffles_for` the stated tests,
    then adjusts the p-values over the tests run."""
    shuffles = shuffles_for(len(stated))
    run = tuple(test for s in stated if (test := _species_test(counts, s, shuffles)) is not None)
    adjusted = holm([t.p_value for t in run])
    return tuple(
        replace(
            t,
            adjusted_p_value=a,
            passes=(t.coefficient > 0) == t.stated.expects_more and a <= FALSE_DISCOVERY_RATE,
        )
        for t, a in zip(run, adjusted, strict=True)
    )


@dataclass(frozen=True)
class GroupEffect:
    """Which way a measure moves a species group's numbers found, after allowing for the count
    year and participants, from the same fit as a species test, unshuffled.

    @param mean_coefficient: the mean over the group's species of the change in
        log(number + 1) for one standard deviation more of the measure.
    @param positive: how many species have more found with more of the measure.
    """

    group: str
    species: int
    mean_coefficient: float
    positive: int


def group_effects(
    counts: Sequence[CountYear],
    species: Sequence[str],
    groups: Mapping[str, str],
    measure: str,
    tested: Collection[str],
) -> tuple[GroupEffect, ...]:
    """The measure's fitted effect for each group in `tested` with any of `species`, in group
    order; empty when the measure has too few values to test."""
    loaded = _rows(counts, measure)
    if loaded is None:
        return ()
    controls, values, rows = loaded
    effects = []
    for group in sorted(tested):
        members = [s for s in species if groups.get(s) == group]
        if not members:
            continue
        coefficients = [_coefficient(controls, values, _found(rows, s)) for s in members]
        effects.append(
            GroupEffect(
                group, len(members), float(np.mean(coefficients)), sum(c > 0 for c in coefficients)
            )
        )
    return tuple(effects)


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm adjusted p-values: the k-th smallest is scaled by (tests - k + 1), and none is
    below the one before it."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [1.0] * len(p_values)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def _rows(counts: Sequence[CountYear], measure: str) -> tuple[Array, Array, list[CountYear]] | None:
    """The controls, the measure's values, and the counts with inputs and the measure; None when
    under `MIN_CANDIDATE_SHARE` of the counts with inputs have it, as the group tests require."""
    fitted = fitted_counts(counts)
    rows = [c for c in fitted if _measure(c, measure) is not None]
    if not rows or len(rows) < MIN_CANDIDATE_SHARE * len(fitted):
        return None
    controls = np.array([[c.year, c.inputs.participants] for c in rows if c.inputs is not None])
    values = np.array([_measure(c, measure) for c in rows], dtype=np.float64)
    return controls, values, rows


def _found(rows: Sequence[CountYear], species: str) -> Array:
    return np.array([math.log1p(c.numbers.get(species, 0)) for c in rows])


def _species_test(
    counts: Sequence[CountYear], stated: StatedTest, shuffles: int
) -> SpeciesTest | None:
    loaded = _rows(counts, stated.measure)
    if loaded is None:
        return None
    controls, measure, rows = loaded
    found = _found(rows, stated.species)
    real = _coefficient(controls, measure, found)
    rng = np.random.default_rng(zlib.crc32(f"{stated.species}:{stated.measure}".encode()))
    # Blocks start where the group tests' do, at the first fitted count.
    blocks = year_blocks([c.year for c in rows], fitted_counts(counts)[0].year)
    shuffled = np.array(
        [_coefficient(controls, measure[block_order(rng, blocks)], found) for _ in range(shuffles)]
    )
    beyond = shuffled >= real if stated.expects_more else shuffled <= real
    return SpeciesTest(
        stated,
        len(rows),
        sum(stated.species in c.numbers for c in rows),
        real,
        float(np.median(shuffled)),
        float((1 + np.sum(beyond)) / (1 + shuffles)),
        shuffles,
    )


def _measure(count: CountYear, name: str) -> float | None:
    if count.inputs is None:
        return None
    if name == FREEZING:
        return count.inputs.freezing_degree_days
    return count.candidates.get(name)


def _coefficient(controls: Array, measure: Array, found: Array) -> float:
    """The least-squares coefficient of the standardized measure, with the standardized
    controls and an intercept."""
    inputs = np.column_stack([controls, measure])
    spread = inputs.std(axis=0)
    spread[spread == 0] = 1.0
    design = np.column_stack([(inputs - inputs.mean(axis=0)) / spread, np.ones(len(found))])
    solution, *_ = np.linalg.lstsq(design, found, rcond=None)
    return float(solution[inputs.shape[1] - 1])
