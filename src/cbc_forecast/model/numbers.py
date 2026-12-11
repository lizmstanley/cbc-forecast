import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean

import numpy as np
from numpy.typing import NDArray

from cbc_forecast.model.candidates import Candidate
from cbc_forecast.model.data import FEATURES, WEATHER_TERMS, CountYear, Inputs
from cbc_forecast.model.fit import (
    NoCountsError,
    NoHistoryError,
    candidate_mean,
    candidate_ranges,
    history,
    input_values,
    limited,
)
from cbc_forecast.model.permutation import (
    WEATHER,
    Array,
    Folds,
    MeasureTest,
    Outcome,
    Tested,
    corrected,
    fitted_counts,
    fold_table,
    group_tests,
    problems,
    run_tests,
    shuffles_for,
    tested_groups,
    year_blocks,
)

MIN_YEARS_COUNTED = 10
# Ridge strength on standardized inputs. Picked from 1, 3, 10, 30, and 100 by the
# leave-one-year-out mean squared error, so that error is slightly optimistic.
RIDGE_ALPHA = 10.0
NUMBER_INTERVAL = 0.8
RECENT_NUMBER = "recent_log_number"
FREEZING = "freezing_degree_days"


class NumberModel:
    """Each species' log(number + 1) seen on count day, by ridge regression on the standardized
    inputs, fitted to the counts with inputs and a count before them.

    Each species' inputs add its mean log(number + 1) over the counts before, as the chance
    model adds the found rate.

    @param use_weather: False leaves out the weather inputs.
    @param candidate: a candidate measure to add as an input. A count without its value gets the
        mean of the fitted counts that have one; a value outside the fitted counts' range takes
        the nearer end.
    @param found_only: fits each species only to the counts that found it, so it predicts the
        number on a count that finds it. The inputs stay the same.
    @throws NoCountsError: no count has inputs and a count before it.
    @throws NoCandidateValuesError: no fitted count has the candidate's value.
    """

    def __init__(
        self,
        counts: Sequence[CountYear],
        species: Sequence[str],
        *,
        use_weather: bool = True,
        candidate: str | None = None,
        found_only: bool = False,
    ) -> None:
        self._counts = tuple(sorted(counts, key=lambda c: c.year))
        self.species = tuple(species)
        self.found_only = found_only
        self.use_weather = use_weather
        self.candidate = candidate
        self.terms = (
            *FEATURES[0 if use_weather else len(WEATHER_TERMS) :],
            *((candidate,) if candidate else ()),
            RECENT_NUMBER,
        )
        rows = [c for i, c in enumerate(self._counts) if c.inputs is not None and i > 0]
        if not rows:
            raise NoCountsError()
        self._fill = candidate_mean(candidate, rows)
        self._ranges = candidate_ranges((candidate,) if candidate else (), rows)
        features = np.array([self._features(c.inputs, c.candidates) for c in rows if c.inputs])
        recent = np.array([self._recent(c.year) for c in rows])
        self._design = np.concatenate(
            [np.broadcast_to(features, (len(self.species), *features.shape)), recent.T[..., None]],
            axis=2,
        )
        self._values = np.array(
            [[log_number(c, s) for c in rows] for s in self.species], dtype=np.float64
        ).reshape(len(self.species), len(rows))

    def predict(
        self, inputs: Inputs, candidates: Mapping[str, float] | None = None
    ) -> dict[str, float]:
        """Each species' predicted log(number + 1).

        @param candidates: candidate values by name; the model's candidate, when missing, takes
            the fitted mean.
        @throws NoHistoryError: the model has no count before `inputs.count_year`.
        """
        if not history(self._counts, inputs.count_year):
            raise NoHistoryError(inputs.count_year)
        known = self._features(inputs, candidates or {})
        recent = self._recent(inputs.count_year)
        predicted = ridge_predict(self._fit(), _targets(known, recent))
        return dict(zip(self.species, (float(p) for p in predicted), strict=True))

    def version(self) -> NumberVersion:
        fits = self._fit()
        return NumberVersion(
            self.use_weather,
            self.candidate,
            self._fill,
            self.species,
            _rows(fits.mean),
            _rows(fits.spread),
            _rows(fits.beta),
            tuple(float(v) for v in fits.center),
        )

    def recent_log_numbers(self, count_year: int) -> dict[str, float]:
        """Each species' mean log(number + 1) over the history before the year.

        @throws NoHistoryError: the model has no count before the year.
        """
        if not history(self._counts, count_year):
            raise NoHistoryError(count_year)
        return dict(zip(self.species, (float(v) for v in self._recent(count_year)), strict=True))

    def _fit(self) -> RidgeFits:
        weights = (self._values > 0) if self.found_only else np.ones(self._values.shape)
        return ridge_fit(self._design, weights.astype(np.float64), self._values)

    def _recent(self, count_year: int) -> Array:
        before = history(self._counts, count_year)
        return np.array([fmean(log_number(c, s) for c in before) for s in self.species])

    def _features(self, inputs: Inputs, candidates: Mapping[str, float]) -> tuple[float, ...]:
        return input_values(
            inputs, self.use_weather, self.candidate, limited(candidates, self._ranges), self._fill
        )


@dataclass(frozen=True)
class NumberVersion:
    """A fitted number model version's values, enough to predict without the counts: by
    species, then input, each input's mean and spread over the fitted counts and its
    coefficient on the standardized input, and each species' mean log(number + 1).

    @param fill: the candidate's value for a count without one.
    """

    use_weather: bool
    candidate: str | None
    fill: float
    species: tuple[str, ...]
    mean: tuple[tuple[float, ...], ...]
    spread: tuple[tuple[float, ...], ...]
    beta: tuple[tuple[float, ...], ...]
    center: tuple[float, ...]

    def predict(
        self,
        inputs: Inputs,
        recent: Mapping[str, float],
        candidates: Mapping[str, float] | None = None,
    ) -> dict[str, float]:
        """Each species' predicted log(number + 1).

        @param recent: each species' mean log(number + 1) over the counts before the year.
        @param candidates: candidate values by name; the version's candidate, when missing,
            takes `fill`.
        """
        if not self.species:
            return {}
        known = input_values(inputs, self.use_weather, self.candidate, candidates or {}, self.fill)
        fits = RidgeFits(
            np.array(self.mean), np.array(self.spread), np.array(self.beta), np.array(self.center)
        )
        predicted = ridge_predict(
            fits, _targets(known, np.array([recent[s] for s in self.species]))
        )
        return dict(zip(self.species, (float(p) for p in predicted), strict=True))


def _targets(known: tuple[float, ...], recent: Array) -> Array:
    return np.column_stack([np.broadcast_to(known, (len(recent), len(known))), recent])


def _rows(values: Array) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(float(v) for v in row) for row in values)


@dataclass(frozen=True)
class NumberTests:
    """Weather and each candidate tested on numbers by species group, and each held-out year's
    log(number + 1): actual, history's, and each version's, by fold, then species.

    @param history: the mean over the 10 counts before the held-out year.
    @param chosen: the weather version for species whose group passed weather, else the version
        without.
    @param added: by candidate, `chosen` with the candidate added.
    """

    tests: tuple[MeasureTest, ...]
    species: tuple[str, ...]
    years: tuple[int, ...]
    actual: Array
    history: Array
    with_weather: Array
    without_weather: Array
    chosen: Array
    added: Mapping[str, Array]

    def selected(self, added_input: Mapping[str, str]) -> Array:
        """Each species' chosen version, with its added candidate where it has one."""
        selected = self.chosen.copy()
        for i, s in enumerate(self.species):
            if s in added_input:
                selected[:, i] = self.added[added_input[s]][:, i]
        return selected


def log_number(count: CountYear, species: str) -> float:
    return math.log1p(count.numbers.get(species, 0))


def number_species(counts: Sequence[CountYear]) -> list[str]:
    """Species seen on count day in at least `MIN_YEARS_COUNTED` of the counts with inputs."""
    seen: dict[str, int] = {}
    for c in counts:
        if c.inputs is None:
            continue
        for s, n in c.numbers.items():
            seen[s] = seen.get(s, 0) + (n > 0)
    return sorted(s for s, years in seen.items() if years >= MIN_YEARS_COUNTED)


def number_tests(
    counts: Sequence[CountYear],
    species: Sequence[str],
    groups: Mapping[str, str],
    candidates: Sequence[Candidate],
    details: Sequence[Candidate] = (),
) -> NumberTests:
    """Tests weather, each candidate, and each weather detail on numbers by species group, by
    the rules the chances are tested by.

    Fits match `NumberModel`'s leave-one-year-out fits.

    @param species: `number_species(counts)`.
    @throws UngroupedSpeciesError: a species has no group.
    """
    tested = run_tests(counts, species, groups, candidates, log_number, _numbers, details)
    return _held_out(tested, species, counts)


def group_total_tests(
    counts: Sequence[CountYear], groups: Mapping[str, str], candidates: Sequence[Candidate]
) -> tuple[MeasureTest, ...]:
    """Tests, for each group's log(1 + total individuals), weather as one block, freezing
    degree-days alone, and each candidate, each added to the version without weather, against
    within-block shuffles, `shuffles_for` these tests. Corrected by Benjamini-Hochberg over
    these tests only.

    @param groups: species group by species; a group's total adds up the species it lists.
    @param candidates: candidate measures with enough values to test; each is tested only for
        its own groups.
    """
    names = sorted(set(groups.values()))
    fitted = fitted_counts(counts)
    features = np.array([c.inputs.vector() for c in fitted if c.inputs is not None])
    weather = len(WEATHER_TERMS)
    table = fold_table(counts, fitted, names, group_log_total(groups))
    blocks = year_blocks([c.year for c in fitted])
    every = np.ones(len(names), dtype=np.bool_)
    member_of = np.array(names)
    without = _numbers(table, features[:, weather:], every, None)

    def shuffled_weather(order: NDArray[np.intp]) -> Array:
        moved = features.copy()
        moved[:, :weather] = features[order, :weather]
        return _numbers(table, moved, every, None)

    measures = [
        (FREEZING, features[:, FEATURES.index(FREEZING)], names),
        *(
            (
                c.name,
                np.array([count.candidates.get(c.name, np.nan) for count in fitted]),
                tested_groups(c, names),
            )
            for c in candidates
        ),
    ]
    shuffles = shuffles_for(len(names) + sum(len(scope) for _, _, scope in measures))
    tests = group_tests(
        WEATHER, table, member_of, names, without, shuffled_weather, blocks, shuffles
    )
    for name, values, scope in measures:
        if not scope:
            continue
        in_scope = np.isin(member_of, scope)

        def added(
            order: NDArray[np.intp], values: Array = values, in_scope: NDArray[np.bool_] = in_scope
        ) -> Array:
            moved = values[order]
            predictions = _numbers(table, features[:, weather:], in_scope, moved)
            unchanged = np.isnan(moved[table.held])[:, None] | ~in_scope
            return np.where(unchanged, without, predictions)

        tests += group_tests(name, table, member_of, scope, without, added, blocks, shuffles)
    return corrected(tests, len(tests))


def group_log_total(groups: Mapping[str, str]) -> Outcome:
    def total(count: CountYear, group: str) -> float:
        return math.log1p(sum(n for s, n in count.numbers.items() if groups.get(s) == group))

    return total


@dataclass(frozen=True)
class RidgeFits:
    """Many ridge regressions on standardized inputs: by problem, each input's mean and spread,
    the coefficients, and the mean value, which the unpenalized intercept equals."""

    mean: Array
    spread: Array
    beta: Array
    center: Array


def ridge_fit_predict(design: Array, weights: Array, values: Array, target: Array) -> Array:
    """Fits many ridge regressions at once and predicts each one's target row.

    @param target: problem, then input.
    """
    return ridge_predict(ridge_fit(design, weights, values), target)


def ridge_fit(design: Array, weights: Array, values: Array) -> RidgeFits:
    """Fits many ridge regressions at once on standardized inputs (alpha = `RIDGE_ALPHA`,
    intercept not penalized), the objective scikit-learn's `Ridge` fits after a
    `StandardScaler`.

    @param design: problem, then row, then input.
    @param weights: 1 for a row of the problem, 0 for an unused slot.
    @param values: problem, then row.
    """
    rows = weights.sum(axis=1, keepdims=True)
    mean = np.einsum("pn,pnq->pq", weights, design) / rows
    spread = np.sqrt(np.einsum("pn,pnq->pq", weights, (design - mean[:, None]) ** 2) / rows)
    # As StandardScaler does, a constant input is centered but not scaled.
    spread[spread < 10 * np.finfo(np.float64).eps * np.maximum(np.abs(mean), 1.0)] = 1.0
    z = (design - mean[:, None]) / spread[:, None] * weights[..., None]
    center = np.sum(weights * values, axis=1, keepdims=True) / rows
    gram = np.matmul(z.transpose(0, 2, 1), z) + RIDGE_ALPHA * np.eye(design.shape[2])
    moment = np.matmul(z.transpose(0, 2, 1), ((values - center) * weights)[..., None])
    beta = np.linalg.solve(gram, moment)[..., 0]
    return RidgeFits(mean, spread, beta, center[:, 0])


def ridge_predict(fits: RidgeFits, target: Array) -> Array:
    """Each problem's prediction for its target row, problem by input."""
    return np.asarray(
        fits.center + np.einsum("pq,pq->p", (target - fits.mean) / fits.spread, fits.beta)
    )


def error_range(errors: Array) -> tuple[Array, Array]:
    """The 10th and 90th percentiles of each column's errors, for an 80% range. NaN marks a
    year without an error, such as one that didn't find the species."""
    tail = (1 - NUMBER_INTERVAL) / 2
    return np.nanquantile(errors, tail, axis=0), np.nanquantile(errors, 1 - tail, axis=0)


def range_coverage(errors: Array) -> Array:
    """Each column's share of held-out years with an error whose error falls inside the range
    made from the other years' errors."""
    known = ~np.isnan(errors)
    inside = np.zeros(errors.shape, dtype=np.bool_)
    for f in range(len(errors)):
        low, high = error_range(np.delete(errors, f, axis=0))
        inside[f] = (low <= errors[f]) & (errors[f] <= high)
    return np.asarray(inside.sum(axis=0) / known.sum(axis=0))


def found_errors(actual: Array, predicted: Array) -> Array:
    """Actual minus predicted log(number + 1) on the held-out years that found the species;
    NaN on the others."""
    return np.where(actual > 0, actual - predicted, np.nan)


def found_held_out(
    counts: Sequence[CountYear],
    species: Sequence[str],
    helped: Collection[str],
    added: Mapping[str, str],
) -> Array:
    """Each held-out year's log(number + 1) from `NumberModel`'s found-only fits of each
    species' picked version, by fold, then species, as `NumberTests` holds them.

    @param helped: the species whose version takes weather.
    @param added: the measure added to a species' version, by species; a held-out year
        without its value takes the version without it.
    """
    fitted = fitted_counts(counts)
    features = np.array([c.inputs.vector() for c in fitted if c.inputs is not None])
    weather = len(WEATHER_TERMS)
    table = fold_table(counts, fitted, species, log_number)
    uses_weather = np.isin(species, sorted(helped))
    picked = np.where(
        uses_weather,
        _found_numbers(table, features, uses_weather, None),
        _found_numbers(table, features[:, weather:], ~uses_weather, None),
    )
    for name in sorted(set(added.values())):
        values = np.array([c.candidates.get(name, np.nan) for c in fitted])
        names = np.isin(species, sorted(s for s, c in added.items() if c == name))
        with_measure = np.where(
            uses_weather,
            _found_numbers(table, features, uses_weather & names, values),
            _found_numbers(table, features[:, weather:], ~uses_weather & names, values),
        )
        kept = np.isnan(values[table.held])[:, None] | ~names
        picked = np.where(kept, picked, with_measure)
    return np.asarray(picked)


def _numbers(
    table: Folds, features: Array, species: NDArray[np.bool_], candidate: Array | None
) -> Array:
    """Each fold's held-out log(number + 1) for each of `species`; one outside is NaN."""
    predictions = np.full(table.held_values.shape, np.nan)
    targets = np.broadcast_to(species, predictions.shape)
    f, s, design, target = problems(table, features, targets, candidate)
    predictions[f, s] = ridge_fit_predict(design, table.weights[f], table.values[f, s], target)
    return predictions


def _found_numbers(
    table: Folds, features: Array, species: NDArray[np.bool_], candidate: Array | None
) -> Array:
    """`_numbers` with each fit on only the fold's rows that found the species."""
    predictions = np.full(table.held_values.shape, np.nan)
    targets = np.broadcast_to(species, predictions.shape)
    f, s, design, target = problems(table, features, targets, candidate)
    values = table.values[f, s]
    weights = table.weights[f] * (values > 0)
    predictions[f, s] = ridge_fit_predict(design, weights, values, target)
    return predictions


def _held_out(tested: Tested, species: Sequence[str], counts: Sequence[CountYear]) -> NumberTests:
    table = tested.table
    fitted = fitted_counts(counts)
    return NumberTests(
        tests=tested.tests,
        species=tuple(species),
        years=tuple(fitted[i].year for i in table.held),
        actual=table.held_values,
        history=table.held_rates,
        with_weather=tested.with_weather,
        without_weather=tested.without_weather,
        chosen=tested.chosen,
        added=tested.added,
    )
