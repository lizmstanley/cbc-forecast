import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from statistics import fmean

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression

from cbc_forecast.model.candidates import LAKES_FROZEN
from cbc_forecast.pooled.iemre import BEFORE_TERMS
from cbc_forecast.pooled.solve import Array
from cbc_forecast.pooled.stand_ins import MIN_CHECKED_COUNTS
from cbc_forecast.pooled.table import SHARED_TERMS, RegionTable

COUNT_DAY_TERMS = ("low_f", "high_f", "snow_depth_in")
WEATHER_INPUTS = (*BEFORE_TERMS, *COUNT_DAY_TERMS)
USUAL_LEVEL = "usual_level"
ICE_INPUTS = (*WEATHER_INPUTS, USUAL_LEVEL)
FROZEN = 3.0
MIN_ICE_GAIN = 0.1
MAX_ITERATIONS = 1000


class IceForm(StrEnum):
    """How a water ice level is estimated from `ICE_INPUTS`.

    LINEAR: least squares on the level, clipped to the scale. LOGISTIC: a multinomial
    logistic fit over the levels, read as its expected level.
    """

    LINEAR = "linear"
    LOGISTIC = "logistic"


@dataclass(frozen=True)
class IceModel:
    """An `IceForm` fit on standardized `ICE_INPUTS`.

    @param coefficients: one row for LINEAR; one per level in `levels` for LOGISTIC.
    @param intercepts: one per row of `coefficients`.
    @param levels: LOGISTIC only: the level each row scores.
    """

    form: IceForm
    mean: tuple[float, ...]
    spread: tuple[float, ...]
    coefficients: tuple[tuple[float, ...], ...]
    intercepts: tuple[float, ...]
    levels: tuple[float, ...]

    def predict(self, inputs: Array) -> Array:
        """Each row's level, 0 open to 3 frozen; an unknown input (NaN) sits at its mean.

        @param inputs: rows of `ICE_INPUTS`.
        """
        z = np.nan_to_num((np.atleast_2d(inputs) - self.mean) / self.spread, nan=0.0)
        scores = z @ np.array(self.coefficients).T + self.intercepts
        if self.form is IceForm.LINEAR:
            return np.asarray(np.clip(scores[:, 0], 0.0, FROZEN))
        scores -= scores.max(axis=1, keepdims=True)
        chances = np.exp(scores)
        return np.asarray(chances @ self.levels / chances.sum(axis=1))


@dataclass(frozen=True)
class IceChoice:
    """An `IceForm` on the region's inputs, with or without the circle's own `LakesSlope`."""

    form: IceForm
    uses_lakes: bool

    @property
    def name(self) -> str:
        return f"{self.form}+{LAKES_FROZEN}" if self.uses_lakes else str(self.form)


CHOICES = tuple(IceChoice(form, uses_lakes) for uses_lakes in (False, True) for form in IceForm)


@dataclass(frozen=True)
class LakesSlope:
    """The circle's own change in level per unit of the share of its tracked lakes DNR reports
    frozen, beyond the region's estimate, around its mean share. The share stays an input of
    its own: only this circle has it, so the region's fit can't learn it, and it never stands
    in for the counters' level."""

    slope: float
    mean_share: float

    def adjust(self, level: float, share: float | None) -> float:
        """@param share: None when unknown, which leaves the level alone."""
        if share is None:
            return level
        return float(np.clip(level + self.slope * (share - self.mean_share), 0.0, FROZEN))


def lakes_slope(residuals: Mapping[int, float], shares: Mapping[int, float]) -> LakesSlope:
    """The least-squares slope of the residuals on the shares over the years with both; 0
    with too few years or no spread in the share.

    @param residuals: by year, recorded level less the region's estimate.
    """
    years = [y for y in residuals if y in shares]
    if len(years) < MIN_CHECKED_COUNTS:
        return LakesSlope(0.0, 0.0)
    share = np.array([shares[y] for y in years])
    residual = np.array([residuals[y] for y in years])
    centered = share - share.mean()
    spread = float((centered**2).sum())
    slope = float((centered * (residual - residual.mean())).sum() / spread) if spread > 0 else 0.0
    return LakesSlope(slope, float(share.mean()))


@dataclass(frozen=True)
class IceEstimate:
    """A circle's water ice estimate: the region's fit, the circle's usual level, and its own
    lakes slope when the estimate takes one."""

    model: IceModel
    usual_level: float
    lakes: LakesSlope | None

    def level(self, weather: Array, lakes_frozen: float | None) -> float:
        """@param weather: `WEATHER_INPUTS`, NaN where unknown.
        @param lakes_frozen: the share of the circle's tracked lakes frozen; None unknown.
        """
        level = float(self.model.predict(np.r_[weather, self.usual_level])[0])
        return level if self.lakes is None else self.lakes.adjust(level, lakes_frozen)


def fit_ice(form: IceForm, inputs: Array, levels: Array) -> IceModel:
    """@param inputs: rows of `ICE_INPUTS`, every value known; `levels` each row's level."""
    mean = inputs.mean(axis=0)
    spread = inputs.std(axis=0)
    spread[~(spread > 0)] = 1.0
    z = (inputs - mean) / spread
    if form is IceForm.LINEAR:
        design = np.column_stack([np.ones(len(z)), z])
        beta = np.linalg.lstsq(design, levels, rcond=None)[0]
        coefficients, intercepts, seen = beta[None, 1:], beta[:1], np.empty(0)
    else:
        fit = LogisticRegression(max_iter=MAX_ITERATIONS).fit(z, levels)
        seen = fit.classes_.astype(np.float64)
        coefficients, intercepts = fit.coef_, fit.intercept_
        if len(seen) == 2:
            # A two-level fit scores only the second level; the first scores 0.
            coefficients = np.vstack([np.zeros_like(coefficients), coefficients])
            intercepts = np.r_[0.0, intercepts]
    return IceModel(
        form,
        tuple(float(v) for v in mean),
        tuple(float(v) for v in spread),
        tuple(tuple(float(v) for v in row) for row in coefficients),
        tuple(float(v) for v in intercepts),
        tuple(float(v) for v in seen),
    )


@dataclass(frozen=True)
class IceRows:
    """The region's fitted counts with a recorded level and every weather input known.

    @param weather: count, then `WEATHER_INPUTS`: the weather before the count, and count-day
        weather as the counters recorded it.
    """

    circle: NDArray[np.intp]
    year: NDArray[np.intp]
    level: Array
    weather: Array


def ice_rows(
    table: RegionTable, before: Mapping[tuple[str, int], Mapping[str, float]], term: str
) -> IceRows:
    """@param before: `BEFORE_TERMS` values by circle code and count year."""
    level = table.shared[:, SHARED_TERMS.index(term)]
    count_day = table.shared[:, [SHARED_TERMS.index(t) for t in COUNT_DAY_TERMS]]
    weather = np.full((len(level), len(WEATHER_INPUTS)), np.nan)
    for row, (circle, year) in enumerate(zip(table.circle, table.year, strict=True)):
        values = before.get((table.codes[circle], int(year)))
        if values is not None:
            weather[row] = [*(values[t] for t in BEFORE_TERMS), *count_day[row]]
    kept = ~np.isnan(level) & ~np.isnan(weather).any(axis=1)
    return IceRows(table.circle[kept], table.year[kept], level[kept], weather[kept])


def _circle_sums(table: RegionTable, term: str, left_out: int | None) -> tuple[Array, Array]:
    """Each circle's total and number of recorded levels over its fitted counts, leaving out
    the year."""
    level = table.shared[:, SHARED_TERMS.index(term)]
    known = ~np.isnan(level) & (table.year != left_out)
    circles = len(table.codes)
    counts = np.bincount(table.circle[known], minlength=circles).astype(np.float64)
    totals = np.bincount(table.circle[known], weights=level[known], minlength=circles)
    return totals, counts


def usual_levels(table: RegionTable, term: str, left_out: int | None) -> Array:
    """Each circle's mean recorded level over its fitted counts, leaving out the year; a circle
    with none takes the mean over the circles with one."""
    totals, counts = _circle_sums(table, term, left_out)
    with np.errstate(invalid="ignore", divide="ignore"):
        usual = totals / counts
    return np.asarray(np.nan_to_num(usual, nan=float(np.nanmean(usual))))


def row_usual_levels(table: RegionTable, rows: IceRows, term: str, left_out: int | None) -> Array:
    """Each row's circle's mean recorded level over its other fitted counts, leaving out the
    year, so a row's own level never reaches its input, as a held-out count's doesn't; a row
    whose circle has no other takes the mean over the circles.

    @param rows: none in the year left out.
    """
    totals, counts = _circle_sums(table, term, left_out)
    others = counts[rows.circle] - 1
    with np.errstate(invalid="ignore", divide="ignore"):
        usual = (totals[rows.circle] - rows.level) / others
    region = float(np.nanmean(usual_levels(table, term, left_out)))
    return np.asarray(np.where(others > 0, usual, region))


def ice_inputs(weather: Array, usual: Array) -> Array:
    """`ICE_INPUTS` rows from `WEATHER_INPUTS` rows and each row's usual level."""
    return np.column_stack([weather, usual])


def gains_enough(error: float, mean_only: float) -> bool:
    """Whether an estimate's error cuts the mean's by `MIN_ICE_GAIN`. The best of several,
    picked after scoring them, runs optimistic, so a small gain doesn't count."""
    return error <= mean_only * (1 - MIN_ICE_GAIN)


@dataclass(frozen=True)
class IceCheck:
    """Leave-one-year-out mean absolute error of estimates of the circle's water ice level:
    the circle's other counts' mean level, and each `IceChoice` fit with the year left out of
    every circle.

    @param counts: the circle's counts scored: those with a recorded level.
    @param usual_only: the error of a straight line on the usual level alone, so the weather's
        part of an estimate's gain shows; never picked.
    @param estimates: the error by `IceChoice` name.
    @param best: the choice with the least error; None with too few counts.
    @param held_out: by count year, the estimate with that year left out, from the choice the
        other years pick, where it gains enough over the other years; a year absent takes the
        mean.
    """

    counts: int
    mean_only: float
    usual_only: float
    estimates: Mapping[str, float]
    best: IceChoice | None
    held_out: Mapping[int, float]

    @property
    def is_estimable(self) -> bool:
        """Whether the best estimate `gains_enough` over the mean."""
        return gains_enough(min(self.estimates.values(), default=math.inf), self.mean_only)


def check_ice(
    table: RegionTable,
    rows: IceRows,
    code: str,
    term: str,
    own_weather: Mapping[int, Array],
    own_lakes: Mapping[int, float],
) -> IceCheck:
    """Estimates each of the circle's counts in `own_weather`, fitting each form on the
    region's counts in the other years, and scores those with a recorded level. With
    `own_lakes`, each form also takes a `LakesSlope` on the circle's other years' misses
    under that same fit, so the year's level reaches neither part of its estimate.

    Each year's held-out estimate takes the choice, and passes the gain, by the other years'
    errors alone, with the year's miss left out of their lakes slopes too. Those errors come
    from region fits that kept the year, so it still reaches its pick, but only through its
    pull on the other years' region fits.

    @param own_weather: by count year, the circle's `WEATHER_INPUTS` as a forecast would have
        had them: count-day stand-ins in place of what the counters recorded, NaN where unknown.
    @param own_lakes: by count year, the share of the circle's tracked lakes frozen the day
        before; empty when it tracks none.
    """
    circle = table.code_index(code)
    level = table.shared[:, SHARED_TERMS.index(term)]
    own = (table.circle == circle) & ~np.isnan(level)
    recorded = dict(zip(table.year[own].tolist(), level[own].tolist(), strict=True))
    years = sorted(own_weather)
    scored = [y for y in years if y in recorded]
    if len(scored) < MIN_CHECKED_COUNTS:
        return IceCheck(len(scored), math.nan, math.nan, {}, None, {})
    regional: dict[IceForm, dict[int, float]] = {form: {} for form in IceForm}
    misses: dict[IceForm, dict[int, dict[int, float]]] = {form: {} for form in IceForm}
    usual_only = {}
    for year in years:
        kept = rows.year != year
        training = _rows_where(rows, kept)
        inputs = ice_inputs(training.weather, row_usual_levels(table, training, term, year))
        usual = usual_levels(table, term, year)[circle]
        held = ice_inputs(own_weather[year][None, :], np.array([usual]))
        others = [z for z in scored if z != year]
        for form in IceForm:
            model = fit_ice(form, inputs, training.level)
            regional[form][year] = float(model.predict(held)[0])
            if own_lakes:
                misses[form][year] = _misses(
                    table, model, circle, term, year, own_weather, recorded, others
                )
        usual_fit = fit_ice(IceForm.LINEAR, inputs[:, -1:], training.level)
        usual_only[year] = float(usual_fit.predict(held[:, -1:])[0])

    def mean_only(out: int | None) -> float:
        return fmean(
            abs(fmean(recorded[y] for y in scored if y not in (z, out)) - recorded[z])
            for z in scored
            if z != out
        )

    def estimate(choice: IceChoice, year: int, out: int | None) -> float:
        """The year's estimate, with the year `out` also left out of its lakes slope."""
        level = regional[choice.form][year]
        if not choice.uses_lakes:
            return level
        kept = {z: m for z, m in misses[choice.form][year].items() if z != out}
        return lakes_slope(kept, own_lakes).adjust(level, own_lakes.get(year))

    choices = [c for c in CHOICES if own_lakes or not c.uses_lakes]

    def errors(out: int | None) -> dict[IceChoice, float]:
        return {
            choice: fmean(abs(estimate(choice, z, out) - recorded[z]) for z in scored if z != out)
            for choice in choices
        }

    held_out = {}
    if len(scored) > MIN_CHECKED_COUNTS:
        for year in years:
            other_errors = errors(year)
            pick = min(other_errors, key=other_errors.__getitem__)
            if gains_enough(other_errors[pick], mean_only(year)):
                held_out[year] = estimate(pick, year, None)
    every = errors(None)
    return IceCheck(
        len(scored),
        mean_only(None),
        fmean(abs(usual_only[z] - recorded[z]) for z in scored),
        {choice.name: e for choice, e in every.items()},
        min(every, key=every.__getitem__),
        held_out,
    )


def final_ice_estimate(
    table: RegionTable,
    rows: IceRows,
    code: str,
    term: str,
    choice: IceChoice,
    own_weather: Mapping[int, Array],
    own_lakes: Mapping[int, float],
) -> IceEstimate:
    """The choice fit on every count, with the circle's usual level over all of its counts,
    and its lakes slope over every year with a recorded level when the choice takes one."""
    inputs = ice_inputs(rows.weather, row_usual_levels(table, rows, term, None))
    model = fit_ice(choice.form, inputs, rows.level)
    circle = table.code_index(code)
    lakes = None
    if choice.uses_lakes:
        level = table.shared[:, SHARED_TERMS.index(term)]
        own = (table.circle == circle) & ~np.isnan(level)
        recorded = dict(zip(table.year[own].tolist(), level[own].tolist(), strict=True))
        scored = [y for y in sorted(own_weather) if y in recorded]
        misses = _misses(table, model, circle, term, None, own_weather, recorded, scored)
        lakes = lakes_slope(misses, own_lakes)
    return IceEstimate(model, float(usual_levels(table, term, None)[circle]), lakes)


def _misses(
    table: RegionTable,
    model: IceModel,
    circle: int,
    term: str,
    left_out: int | None,
    own_weather: Mapping[int, Array],
    recorded: Mapping[int, float],
    years: list[int],
) -> dict[int, float]:
    """Each year's recorded level less the model's estimate from the forecast's weather, with
    the year's usual level over the circle's other counts, as the model was trained."""
    if not years:
        return {}
    own = IceRows(
        np.full(len(years), circle),
        np.array(years),
        np.array([recorded[y] for y in years]),
        np.array([own_weather[y] for y in years]),
    )
    estimate = model.predict(ice_inputs(own.weather, row_usual_levels(table, own, term, left_out)))
    return {y: recorded[y] - float(e) for y, e in zip(years, estimate, strict=True)}


def _rows_where(rows: IceRows, kept: NDArray[np.bool_]) -> IceRows:
    return IceRows(rows.circle[kept], rows.year[kept], rows.level[kept], rows.weather[kept])
