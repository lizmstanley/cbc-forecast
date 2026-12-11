import math
import os
import zlib
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from cbc_forecast.model.candidates import Candidate
from cbc_forecast.model.data import WEATHER_TERMS, CountYear
from cbc_forecast.model.fit import (
    HISTORY_YEARS,
    REGULARIZATION_C,
    SpeciesStatus,
    species_status,
)
from cbc_forecast.model.report import UngroupedSpeciesError
from cbc_forecast.model.validate import folds

WEATHER = "weather"
SHUFFLES_STEP = 1000
FALSE_DISCOVERY_RATE = 0.05
CUTOFF_TOLERANCE = 1e-12
BLOCK_YEARS = 10
MAX_NEWTON_STEPS = 100
MAX_HALVINGS = 30
STEP_TOLERANCE = 1e-9
LOSS_TOLERANCE = 1e-12
# Each worker holds a few hundred MB of arrays at once.
WORKERS = min(8, os.cpu_count() or 1)

type Array = NDArray[np.float64]
type Shuffled = Callable[[NDArray[np.intp]], Array]
type Outcome = Callable[[CountYear, str], float]
type Predict = Callable[[Folds, Array, NDArray[np.bool_], Array | None], Array]


class NoConvergenceError(ArithmeticError):
    def __init__(self, problems: int) -> None:
        super().__init__(
            f"permutation: the logistic fit did not converge for {problems} species and years"
        )
        self.problems = problems


@dataclass(frozen=True)
class MeasureTest:
    """How a measure changed one species group's held-out mean squared error, against the same
    change with the measure's values shuffled among count years in the same block. For chances
    the squared error is the Brier score; for numbers, it is on log(number + 1).

    @param change: the mean over the group's species of the squared error with the measure
        minus without; below 0 is better.
    @param shuffled_median: the median change over the shuffles.
    @param share_beaten: the share of shuffles whose change is above `change`.
    @param p_value: (1 + shuffles at or below `change`) / (1 + shuffles).
    @param shuffles: how many shuffles the test ran.
    @param adjusted_p_value: `p_value` adjusted by Benjamini-Hochberg over every test.
    @param passes: whether the forecast may use the measure for the group: better with it, and
        past the false discovery rate cutoff.
    @param is_weather_detail: whether the measure is a weather detail, tested alone against the
        version without weather in its own family of tests.
    """

    measure: str
    group: str
    species: int
    change: float
    shuffled_median: float
    share_beaten: float
    p_value: float
    shuffles: int
    adjusted_p_value: float = 1.0
    passes: bool = False
    is_weather_detail: bool = False


@dataclass(frozen=True)
class Folds:
    """Every leave-one-year-out fold as arrays, by fold, then target (a species, or a species
    group's total), then fitted row.

    Rows index the counts with inputs, in year order, so one shuffle of those counts' values
    reaches every fold. Unused row slots have weight 0.

    @param rates: each row's mean outcome over the `HISTORY_YEARS` counts before it: the recent
        found rate, or the recent mean log number.
    @param values: each row's outcome: found (1) or not (0), or log(number + 1).
    @param fallback: the chance of a species the fold doesn't model: its found rate over the
        fold's fitted rows.
    """

    rows: NDArray[np.intp]
    weights: Array
    held: NDArray[np.intp]
    rates: Array
    values: Array
    held_rates: Array
    held_values: Array
    modeled: NDArray[np.bool_]
    fallback: Array


@dataclass(frozen=True)
class Tested:
    """The tests, and each held-out year's predictions by fold, then target.

    @param chosen: the weather version for targets whose group passed weather, else the version
        without.
    @param added: by candidate, `chosen` with the candidate added; by weather detail, the
        version without weather with the detail added. A held-out year without the value keeps
        the version it was added to.
    """

    tests: tuple[MeasureTest, ...]
    table: Folds
    with_weather: Array
    without_weather: Array
    chosen: Array
    added: Mapping[str, Array]


def measure_tests(
    counts: Sequence[CountYear],
    species: Sequence[str],
    groups: Mapping[str, str],
    candidates: Sequence[Candidate],
    details: Sequence[Candidate] = (),
) -> tuple[MeasureTest, ...]:
    """Tests weather, each candidate, and each weather detail on the chances, as `run_tests`
    says.

    Fits match `Model`'s leave-one-year-out fits.

    @throws UngroupedSpeciesError: a species has no group.
    """
    return run_tests(counts, species, groups, candidates, found_flag, _chances, details).tests


def run_tests(
    counts: Sequence[CountYear],
    species: Sequence[str],
    groups: Mapping[str, str],
    candidates: Sequence[Candidate],
    outcome: Outcome,
    predict: Predict,
    details: Sequence[Candidate] = (),
) -> Tested:
    """Tests weather, as one block, for each species group, then each candidate added to each
    group's version: the weather version where weather passed, else the version without.

    Every test is corrected for the others by Benjamini-Hochberg. Weather is decided first, with
    each candidate test counted as p = 1, since the candidate tests build on its answer; a
    weather pass there also passes the full correction.

    Each weather detail is then tested alone, added to the version without weather for every
    group, and the detail tests are corrected as their own family, so they leave the weather
    and candidate tests as they are.

    Each family runs `shuffles_for` its size, and each measure's shuffles repeat run to run.

    @param species: the species the model fits on every count.
    @param groups: species group by species.
    @param candidates: candidate measures with enough values to test; each is tested only for
        its own groups.
    @param outcome: what is predicted for a count and species.
    @param predict: held-out predictions from the fold table and inputs.
    @param details: weather details with enough values to test.
    @throws UngroupedSpeciesError: a species has no group.
    """
    ungrouped = [s for s in species if s not in groups]
    if ungrouped:
        raise UngroupedSpeciesError(ungrouped)
    member_of = np.array([groups[s] for s in species])
    fitted = fitted_counts(counts)
    features = np.array([c.inputs.vector() for c in fitted if c.inputs is not None])
    weather = len(WEATHER_TERMS)
    table = fold_table(counts, fitted, species, outcome)
    blocks = year_blocks([c.year for c in fitted])
    everyone = np.ones(len(species), dtype=np.bool_)
    without = predict(table, features[:, weather:], everyone, None)

    def shuffled_weather(order: NDArray[np.intp]) -> Array:
        moved = features.copy()
        moved[:, :weather] = features[order, :weather]
        return predict(table, moved, everyone, None)

    names = sorted(set(member_of))
    scopes = {c.name: tested_groups(c, names) for c in candidates}
    candidate_tests = sum(len(scope) for scope in scopes.values())
    shuffles = shuffles_for(len(names) + candidate_tests)
    tests = group_tests(
        WEATHER, table, member_of, names, without, shuffled_weather, blocks, shuffles
    )
    weather_groups = weather_passes(tests, candidate_tests)
    # np.isin takes a set as one object, not as its members.
    uses_weather = np.isin(member_of, sorted(weather_groups))
    with_weather = predict(table, features, everyone, None)
    base = np.where(uses_weather, with_weather, without)
    added: dict[str, Array] = {}
    for name, scope in scopes.items():
        if not scope:
            continue
        values = _values(fitted, name)
        in_scope = np.isin(member_of, scope)

        def with_candidate(
            order: NDArray[np.intp], values: Array = values, in_scope: NDArray[np.bool_] = in_scope
        ) -> Array:
            moved = values[order]
            predictions = np.where(
                uses_weather,
                predict(table, features, uses_weather & in_scope, moved),
                predict(table, features[:, weather:], ~uses_weather & in_scope, moved),
            )
            # A held-out year without the value is scored without the measure.
            unchanged = np.isnan(moved[table.held])[:, None] | ~in_scope
            return np.where(unchanged, base, predictions)

        tests += group_tests(name, table, member_of, scope, base, with_candidate, blocks, shuffles)
        added[name] = with_candidate(np.arange(len(fitted)))
    detail_tests: tuple[MeasureTest, ...] = ()
    detail_shuffles = shuffles_for(len(names) * len(details))
    for detail in details:
        values = _values(fitted, detail.name)

        def alone(order: NDArray[np.intp], values: Array = values) -> Array:
            moved = values[order]
            predictions = predict(table, features[:, weather:], everyone, moved)
            return np.where(np.isnan(moved[table.held])[:, None], without, predictions)

        detail_tests += group_tests(
            detail.name, table, member_of, names, without, alone, blocks, detail_shuffles
        )
        added[detail.name] = alone(np.arange(len(fitted)))
    details_corrected = tuple(
        replace(t, is_weather_detail=True) for t in corrected(detail_tests, len(detail_tests))
    )
    return Tested(
        all_corrected(tests, weather_groups) + details_corrected,
        table,
        with_weather,
        without,
        base,
        added,
    )


def shuffles_for(family: int) -> int:
    """Shuffles in steps of `SHUFFLES_STEP`, less the real run, enough that a test no shuffle
    beats, p = 1 / (1 + shuffles), can pass the first step of a Benjamini-Hochberg or Holm
    correction alone:
    999 for up to 50 tests, 1999 for up to 100."""
    steps = max(1, math.ceil(family / FALSE_DISCOVERY_RATE / SHUFFLES_STEP))
    return steps * SHUFFLES_STEP - 1


def _values(fitted: Sequence[CountYear], name: str) -> Array:
    return np.array([c.candidates.get(name, np.nan) for c in fitted])


def tested_groups(candidate: Candidate, present: Collection[str]) -> list[str]:
    """The groups among `present` the candidate is tested for, in name order."""
    return sorted(g for g in present if candidate.groups is None or g in candidate.groups)


def weather_passes(weather: Sequence[MeasureTest], candidate_tests: int) -> frozenset[str]:
    """The groups whose weather test passes over the full family of tests, counting each of
    the `candidate_tests` tests as p = 1.

    A group that passes here passes the full correction too, whatever the candidate tests give.
    """
    family = len(weather) + candidate_tests
    return frozenset(t.group for t in corrected(weather, family) if t.passes)


def all_corrected(
    tests: Sequence[MeasureTest], weather_groups: Collection[str]
) -> tuple[MeasureTest, ...]:
    """Every test corrected over all of them. Weather passes only for `weather_groups`, the
    answer the candidate tests were built on."""
    return tuple(
        replace(t, passes=t.group in weather_groups) if t.measure == WEATHER else t
        for t in corrected(tests, len(tests))
    )


def corrected(tests: Sequence[MeasureTest], family: int) -> tuple[MeasureTest, ...]:
    """Each test with its adjusted p-value and whether it passes, corrected over a family of
    `family` tests."""
    adjusted = adjusted_p_values([t.p_value for t in tests], family)
    return tuple(
        replace(
            t,
            adjusted_p_value=float(a),
            # p * family / rank can land a hair above an exact tie with the cutoff.
            passes=t.change < 0 and bool(a <= FALSE_DISCOVERY_RATE + CUTOFF_TOLERANCE),
        )
        for t, a in zip(tests, adjusted, strict=True)
    )


def adjusted_p_values(p_values: Sequence[float], family: int) -> Array:
    """Benjamini-Hochberg adjusted p-values: a test passes at false discovery rate q when its
    adjusted p-value is at most q.

    @param family: the number of tests corrected for; the ones not given count as p = 1, which
        can only raise the adjusted values.
    """
    p = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p, kind="stable")
    scaled = p[order] * family / np.arange(1, len(p) + 1)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1.0)
    return adjusted


def year_blocks(years: Sequence[int], origin: int | None = None) -> tuple[NDArray[np.intp], ...]:
    """The positions of `years` in each run of `BLOCK_YEARS` count years from `origin`, by
    default the first of `years`."""
    block = (np.asarray(years) - (min(years) if origin is None else origin)) // BLOCK_YEARS
    return tuple(np.flatnonzero(block == b) for b in np.unique(block))


def block_order(rng: np.random.Generator, blocks: Sequence[NDArray[np.intp]]) -> NDArray[np.intp]:
    """A shuffle of every position that moves each one only within its block, so a shuffled
    measure keeps its trend across blocks and loses only its year-to-year swings."""
    order = np.arange(sum(len(b) for b in blocks))
    for positions in blocks:
        order[positions] = rng.permutation(positions)
    return order


def group_tests(
    measure: str,
    table: Folds,
    member_of: NDArray[np.str_],
    names: Sequence[str],
    before: Array,
    with_measure: Shuffled,
    blocks: Sequence[NDArray[np.intp]],
    shuffles: int,
) -> tuple[MeasureTest, ...]:
    """@param member_of: each target's group.
    @param names: the groups to test.
    @param with_measure: held-out predictions with the measure's values in the given order of
        the counts with inputs.
    @param blocks: the positions of the counts with inputs that a shuffle mixes together.
    @param shuffles: how many shuffles to run; `shuffles_for` gives a family's.
    @returns: the tests, uncorrected and not passed."""
    rng = np.random.default_rng(zlib.crc32(measure.encode()))
    orders = [block_order(rng, blocks) for _ in range(shuffles)]

    def changes(order: NDArray[np.intp]) -> Array:
        return _group_changes(table, member_of, names, before, with_measure(order))

    real = changes(np.arange(sum(len(b) for b in blocks)))
    # numpy releases the GIL in its array work, so threads run shuffles side by side.
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        shuffled = np.array(list(pool.map(changes, orders)))
    return tuple(
        MeasureTest(
            measure=measure,
            group=group,
            species=int(np.sum(member_of == group)),
            change=float(real[i]),
            shuffled_median=float(np.median(shuffled[:, i])),
            share_beaten=float(np.mean(shuffled[:, i] > real[i])),
            p_value=float((1 + np.sum(shuffled[:, i] <= real[i])) / (1 + shuffles)),
            shuffles=shuffles,
        )
        for i, group in enumerate(names)
    )


def _group_changes(
    table: Folds, member_of: NDArray[np.str_], names: Sequence[str], before: Array, after: Array
) -> Array:
    change = squared_errors(table, after) - squared_errors(table, before)
    return np.array([np.mean(change[member_of == group]) for group in names])


def squared_errors(table: Folds, predictions: Array) -> Array:
    """Each target's mean squared error over the held-out years."""
    return np.asarray(np.mean((predictions - table.held_values) ** 2, axis=0))


def found_flag(count: CountYear, species: str) -> float:
    return float(species in count.found)


def fitted_counts(counts: Sequence[CountYear]) -> list[CountYear]:
    """The counts with inputs, in year order: the rows a shuffle reorders."""
    return sorted((c for c in counts if c.inputs is not None), key=lambda c: c.year)


def fold_table(
    counts: Sequence[CountYear],
    fitted: Sequence[CountYear],
    targets: Sequence[str],
    outcome: Outcome = found_flag,
) -> Folds:
    """Each held-out year's fitted rows and recent outcomes, as `Model` builds them from every
    other count.

    @param fitted: `fitted_counts(counts)`.
    """
    position = {c.year: i for i, c in enumerate(fitted)}
    held_out = [(count, others) for count, _, others in folds(counts)]
    years = [_fold(others, count, targets, outcome) for count, others in held_out]
    width = max(len(rows) for rows, *_ in years)
    shape = (len(years), len(targets), width)
    table = Folds(
        rows=np.zeros(shape[::2], dtype=np.intp),
        weights=np.zeros(shape[::2]),
        held=np.array([position[count.year] for count, _ in held_out], dtype=np.intp),
        rates=np.zeros(shape),
        values=np.zeros(shape),
        held_rates=np.zeros(shape[:2]),
        held_values=np.zeros(shape[:2]),
        modeled=np.zeros(shape[:2], dtype=np.bool_),
        fallback=np.zeros(shape[:2]),
    )
    for f, (rows, rates, values, held_rates, held_values) in enumerate(years):
        n = len(rows)
        table.rows[f, :n] = [position[c.year] for c in rows]
        table.weights[f, :n] = 1.0
        table.rates[f, :, :n] = rates.T
        table.values[f, :, :n] = values.T
        table.held_rates[f] = held_rates
        table.held_values[f] = held_values
        years_found = (values > 0).sum(axis=0)
        table.fallback[f] = years_found / n
        table.modeled[f] = [species_status(int(k), n) is SpeciesStatus.MODELED for k in years_found]
    return table


def _fold(
    others: Sequence[CountYear], held: CountYear, targets: Sequence[str], outcome: Outcome
) -> tuple[list[CountYear], Array, Array, Array, Array]:
    """The fitted rows of a model fitted to `others`, in year order, with each row's recent
    outcomes and outcomes by target, then the held-out year's.

    A row's recent outcome is the mean over the `HISTORY_YEARS` counts of `others` before it, as
    `Model.history` gives them.
    """
    values = np.array([[outcome(c, t) for t in targets] for c in others], dtype=np.float64)
    seen = np.vstack([np.zeros(len(targets)), np.cumsum(values, axis=0)])

    def rate(before: int) -> Array:
        start = max(0, before - HISTORY_YEARS)
        return np.asarray((seen[before] - seen[start]) / (before - start))

    rows = [i for i, c in enumerate(others) if c.inputs is not None and i > 0]
    return (
        [others[i] for i in rows],
        np.array([rate(i) for i in rows]),
        values[rows],
        rate(sum(c.year < held.year for c in others)),
        np.array([outcome(held, t) for t in targets], dtype=np.float64),
    )


def problems(
    table: Folds, features: Array, targets: NDArray[np.bool_], candidate: Array | None
) -> tuple[NDArray[np.intp], NDArray[np.intp], Array, Array]:
    """The fold and target of each fit, with its rows' inputs and its held-out year's: `features`
    (one row per count with inputs), then the candidate's values when given, then the recent
    outcome.

    A row missing the candidate's value takes the mean of the fold's rows that have one. A
    held-out value outside the range of the fold's rows takes the nearer end, as `Model` does.

    @param targets: by fold, then target, whether to fit it.
    """
    columns = features[table.rows]
    held = features[table.held]
    if candidate is not None:
        values = candidate[table.rows]
        known = ~np.isnan(values) & (table.weights > 0)
        fill = np.where(known, values, 0.0).sum(axis=1) / known.sum(axis=1)
        columns = np.concatenate(
            [columns, np.where(known, values, fill[:, None])[..., None]], axis=2
        )
        low = np.where(known, values, np.inf).min(axis=1)
        high = np.where(known, values, -np.inf).max(axis=1)
        own = np.clip(candidate[table.held], low, high)
        held = np.column_stack([held, np.where(np.isnan(own), fill, own)])
    f, s = np.nonzero(targets)
    design = np.concatenate([columns[f], table.rates[f, s][..., None]], axis=2)
    target = np.column_stack([held[f], table.held_rates[f, s]])
    return f, s, design, target


def _chances(
    table: Folds,
    features: Array,
    species: NDArray[np.bool_],
    candidate: Array | None,
) -> Array:
    """Each fold's held-out chance for each of `species`. A species the fold doesn't model takes
    its found rate; one outside `species` is NaN."""
    chances = np.where(species, table.fallback, np.nan)
    if not np.any(table.modeled & species):
        return chances
    f, s, design, target = problems(table, features, table.modeled & species, candidate)
    chances[f, s] = fit_predict(design, table.weights[f], table.values[f, s], target)
    return chances


def fit_predict(design: Array, weights: Array, found: Array, target: Array) -> Array:
    """Fits many standardized L2 logistic regressions at once, the objective `Model` fits with
    scikit-learn (C = `REGULARIZATION_C`, intercept not penalized), by damped Newton steps, and
    predicts each one's target row.

    @param design: problem, then row, then input.
    @param weights: 1 for a row of the problem, 0 for an unused slot.
    @param found: 1 where the species was found.
    @param target: problem, then input.
    @returns: each problem's chance for its target row.
    @throws NoConvergenceError: a problem's steps didn't settle in `MAX_NEWTON_STEPS`.
    """
    rows = weights.sum(axis=1, keepdims=True)
    mean = np.einsum("pn,pnq->pq", weights, design) / rows
    spread = np.sqrt(np.einsum("pn,pnq->pq", weights, (design - mean[:, None]) ** 2) / rows)
    # As StandardScaler does, a constant input is centered but not scaled.
    spread[spread < 10 * np.finfo(np.float64).eps * np.maximum(np.abs(mean), 1.0)] = 1.0
    z = _with_intercept((design - mean[:, None]) / spread[:, None])
    penalty = np.ones(z.shape[2])
    penalty[-1] = 0.0

    def loss(beta: Array) -> Array:
        logit = _apply(z, beta)
        fit = np.sum(weights * (np.logaddexp(0.0, logit) - found * logit), axis=1)
        return np.asarray(REGULARIZATION_C * fit + 0.5 * np.sum(penalty * beta**2, axis=1))

    beta = np.zeros(z.shape[::2])
    current = loss(beta)
    for _ in range(MAX_NEWTON_STEPS):
        chance = _logistic(_apply(z, beta))
        residual = (weights * (chance - found))[:, None]
        gradient = REGULARIZATION_C * np.matmul(residual, z)[:, 0]
        gradient += penalty * beta
        curvature = REGULARIZATION_C * weights * chance * (1.0 - chance)
        hessian = np.matmul(z.transpose(0, 2, 1) * curvature[:, None], z) + np.diag(penalty)
        step = np.linalg.solve(hessian, gradient[..., None])[..., 0]
        beta, taken, current = _damped(beta, step, current, loss)
        if np.max(np.abs(taken)) < STEP_TOLERANCE:
            target_z = _with_intercept((target - mean) / spread)
            return _logistic(np.einsum("pq,pq->p", target_z, beta))
    raise NoConvergenceError(int(np.sum(np.max(np.abs(taken), axis=1) >= STEP_TOLERANCE)))


def _damped(
    beta: Array, step: Array, current: Array, loss: Callable[[Array], Array]
) -> tuple[Array, Array, Array]:
    """Halves each problem's step until its loss doesn't rise, so a full Newton step that
    overshoots can't diverge.

    @returns: the new coefficients, the step taken, and the new loss.
    """
    # Near the minimum, rounding alone can raise the loss by a few ulps.
    limit = current * (1 + LOSS_TOLERANCE)
    size = np.ones(len(beta))
    for _ in range(MAX_HALVINGS):
        after = loss(beta - size[:, None] * step)
        rose = after > limit
        if not rose.any():
            break
        size[rose] /= 2
    else:
        after = loss(beta - size[:, None] * step)
    taken = size[:, None] * step
    return beta - taken, taken, after


def _apply(z: Array, beta: Array) -> Array:
    return np.asarray(np.matmul(z, beta[..., None])[..., 0])


def _with_intercept(x: Array) -> Array:
    return np.concatenate([x, np.ones((*x.shape[:-1], 1))], axis=-1)


def _logistic(logit: Array) -> Array:
    return np.asarray(0.5 * (1.0 + np.tanh(0.5 * logit)))
