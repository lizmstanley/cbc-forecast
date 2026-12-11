import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cbc_forecast.model.fit import MIN_YEARS_FOUND, MIN_YEARS_MISSED
from cbc_forecast.model.numbers import MIN_YEARS_COUNTED
from cbc_forecast.pooled.fit import (
    PENALTY,
    CircleData,
    Fold,
    circle_data,
    circle_features,
    circle_fits,
    circle_predict,
    local_scale,
    make_fold,
    regional_circles,
    regional_fit,
    transferred_row,
    transferred_terms,
)
from cbc_forecast.pooled.solve import Array, Family
from cbc_forecast.pooled.table import RegionTable

logger = logging.getLogger(__name__)

WATER_GROUPS = frozenset({"waterfowl", "gulls"})
STRENGTHS = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
BORDERLINE_FOUND = (5, 25)
FALSE_DISCOVERY_RATE = 0.05
WITHOUT_WEATHER = "without_weather"
ALONE = "alone"
NESTED = "pooled_nested"


def pooled_version(strength: float) -> str:
    return f"pooled_{strength:g}"


def forecast_strength(result: FamilyResult) -> float:
    """The strength whose pooled fit, fed the weather the counters recorded, scores best over
    every held-out year: one strength for every year, so a forecast need not pick one."""
    return min(STRENGTHS, key=lambda s: result.scores(pooled_version(s)))


def stand_in_version(strength: float) -> str:
    """The pooled fit at the strength, its held-out count fed forecast stand-ins for weather
    and effort."""
    return f"stand_ins_{strength:g}"


@dataclass(frozen=True)
class FamilyResult:
    """One model's held-out predictions on the circle, and the regional effects behind them.

    @param actual: held-out year, then species: found (1 or 0) or log(number + 1); for the
        number when found, NaN on a year that didn't find the species.
    @param history: as `actual`, the circle's 10-count history before the year.
    @param versions: by version name, predictions shaped as `actual`.
    @param chosen: by held-out year, the strength `NESTED` took for it.
    @param terms: by species, the names of its regional effects.
    @param effects: by species, its regional effects fitted on every year.
    @param jackknife: by species, held-out count year, then term: effects with that year out.
    @param circles: by species, the circles in its regional fit on every year.
    @param rows: by species, the counts in its regional fit on every year.
    """

    family: Family
    species: tuple[str, ...]
    years: tuple[int, ...]
    actual: Array
    history: Array
    versions: Mapping[str, Array]
    chosen: tuple[float, ...]
    terms: tuple[tuple[str, ...], ...]
    effects: tuple[Array, ...]
    jackknife: tuple[Array, ...]
    circles: tuple[int, ...]
    rows: tuple[int, ...]

    def scores(self, version: str, species: NDArray[np.bool_] | None = None) -> float:
        """Mean over species of each one's mean squared error over the held-out years with an
        actual value: the Brier score for chances."""
        per_species = np.nanmean(self._squared_errors(version), axis=0)
        return float(per_species[species].mean() if species is not None else per_species.mean())

    def year_scores(self, version: str) -> dict[int, float]:
        """Each held-out year's mean over species of its squared error; their mean is
        `scores(version)`."""
        per_year = np.nanmean(self._squared_errors(version), axis=1)
        return dict(zip(self.years, per_year.tolist(), strict=True))

    def _squared_errors(self, version: str) -> Array:
        predicted = self.history if version == "history" else self.versions[version]
        return np.asarray((predicted - self.actual) ** 2)


@dataclass(frozen=True)
class PooledResult:
    circle: str
    chances: FamilyResult
    numbers: FamilyResult
    when_found: FamilyResult
    """The numbers' species fitted only to the counts that found each, scored on those."""
    found_counts: Mapping[str, int]
    """Each chance species' fitted counts with a history on which the circle found it."""
    spread: Mapping[str, float]
    """Each shared input's standard deviation over the region's fitted counts, in its units."""


def chance_species(table: RegionTable, rows: NDArray[np.bool_]) -> list[str]:
    """Species found on at least `MIN_YEARS_FOUND` and missed on at least `MIN_YEARS_MISSED`
    of the rows."""
    found = table.found[rows].sum(axis=0)
    missed = rows.sum() - found
    keep = (found >= MIN_YEARS_FOUND) & (missed >= MIN_YEARS_MISSED)
    return [s for s, k in zip(table.species, keep, strict=True) if k]


def number_species(table: RegionTable, rows: NDArray[np.bool_]) -> list[str]:
    """Species seen on at least `MIN_YEARS_COUNTED` of the rows."""
    seen = table.found[rows].sum(axis=0)
    return [s for s, n in zip(table.species, seen, strict=True) if n >= MIN_YEARS_COUNTED]


def circle_rows(table: RegionTable, code: str) -> NDArray[np.bool_]:
    """The circle's fitted counts with a history: the counts it can be scored on."""
    rates, _ = table.histories()
    return np.asarray((table.circle == table.code_index(code)) & ~np.isnan(rates[:, 0]))


def pooled_validation(
    table: RegionTable,
    code: str,
    chances: Sequence[str],
    numbers: Sequence[str],
    groups: Mapping[str, str],
    stand_ins: Mapping[int, Array],
) -> PooledResult:
    """Holds out each count year in turn, from every circle, and refits the region; then, for
    each of the circle's counts, fits the circle without that year and predicts it.

    `NESTED` picks the strength toward the regional effects for each held-out year from
    `STRENGTHS` by a leave-one-year-out over the circle's other counts, each predicted with
    both years left out, so the year it scores doesn't pick it. The regional effects with both
    years out are a first-order estimate (see `_inner_errors`), so the held-out year still
    reaches the pick, but only through its second-order pull on the regional effects.

    @param chances: the species to fit chances for; `chance_species` on `circle_rows`.
    @param numbers: the species to fit numbers for; `number_species` on `circle_rows`.
    @param groups: species group by species; waterfowl and gulls get the open-water terms.
    @param stand_ins: by count year, the table's shared term values a forecast would have had
        for the circle's count, NaN where unknown; a year not given has none known. Each pooled
        strength also predicts each held-out count from them, as `stand_in_version`.
    """
    own = circle_rows(table, code)
    circle = table.code_index(code)
    scored = sorted(set(table.year[own].tolist()))
    families = {
        name: _Accumulator(table, family, species, groups, scored, stand_ins, found_only=found_only)
        for name, family, species, found_only in (
            ("chances", Family.LOGISTIC, chances, False),
            ("numbers", Family.GAUSSIAN, numbers, False),
            ("when_found", Family.GAUSSIAN, numbers, True),
        )
    }
    spread: dict[str, float] = {}
    for held_out in (None, *sorted(set(table.year.tolist()))):
        fold = make_fold(table, held_out)
        if held_out is None:
            spread = dict(zip(table.terms, (float(v) for v in fold.spread), strict=True))
        for accumulator in families.values():
            accumulator.add_regional(fold)
        logger.info("pooled fit: region without %s", "no year" if held_out is None else held_out)
    for row, year in enumerate(scored):
        fold = make_fold(table, year)
        for accumulator in families.values():
            accumulator.add_circle(fold, circle, row, year)
        logger.info("pooled fit: %s without %d", code, year)
    found = table.found[own].sum(axis=0)
    return PooledResult(
        code,
        families["chances"].result(),
        families["numbers"].result(),
        families["when_found"].result(),
        {s: int(found[table.species.index(s)]) for s in chances},
        spread,
    )


class _Accumulator:
    """Collects one family's regional effects, then the circle's held-out predictions.

    @param found_only: fits each species, in the region and the circle, only to the counts that
        found it, and scores only the held-out counts that found it.
    """

    def __init__(
        self,
        table: RegionTable,
        family: Family,
        species: Sequence[str],
        groups: Mapping[str, str],
        scored: Sequence[int],
        stand_ins: Mapping[int, Array],
        *,
        found_only: bool,
    ) -> None:
        self.table = table
        self.family = family
        self.found_only = found_only
        self.species = tuple(species)
        self.scored = tuple(scored)
        self.stand_ins = stand_ins
        self.index = [table.species.index(s) for s in species]
        self.is_water = [groups.get(s) in WATER_GROUPS for s in species]
        shape = (len(scored), len(species))
        self.actual = np.zeros(shape)
        self.history = np.zeros(shape)
        names = (
            WITHOUT_WEATHER,
            ALONE,
            *(pooled_version(s) for s in STRENGTHS),
            NESTED,
            *(stand_in_version(s) for s in STRENGTHS),
        )
        self.versions = {name: np.zeros(shape) for name in names}
        self.chosen: list[float] = []
        self.regional: dict[int | None, list[Array]] = {}
        self.circles: list[int] = []
        self.rows: list[int] = []

    def add_regional(self, fold: Fold) -> None:
        self.regional[fold.held_out] = [
            regional_fit(self.table, fold, s, self.family, is_water, found_only=self.found_only)
            for s, is_water in zip(self.index, self.is_water, strict=True)
        ]
        if fold.held_out is None:
            for s in self.index:
                circles, rows = regional_circles(self.table, fold, s, found_only=self.found_only)
                self.circles.append(circles)
                self.rows.append(rows)

    def add_circle(self, fold: Fold, circle: int, row: int, year: int) -> None:
        """Predicts the circle's count in the held-out year with every version, and picks
        `NESTED`'s strength by the inner errors.

        @param fold: `make_fold` without the year.
        """
        outer = self._histories(circle, (year,))
        inner = [
            (other, self._histories(circle, (year, other)))
            for other in self.scored
            if other != year
        ]
        errors = np.zeros((len(self.species), len(STRENGTHS)))
        table_row = int(
            np.flatnonzero((self.table.circle == circle) & (self.table.year == year))[0]
        )
        stand_in = self.stand_ins.get(year, np.full(len(self.table.terms), np.nan))
        for i, (s, is_water) in enumerate(zip(self.index, self.is_water, strict=True)):
            data = circle_data(self.table, fold, circle, s, self.family, is_water)
            regional = self.regional[year][i]
            held = int(np.searchsorted(data.years, year))
            fitted = (data.years != year) & ~np.isnan(outer[:, s]) & self._kept(data)
            features = circle_features(data, outer[:, s], local_scale(data, outer[:, s], fitted))
            pulls = [None, (PENALTY, np.zeros_like(regional)), *((x, regional) for x in STRENGTHS)]
            fits = circle_fits(data, features, fitted, self.family, pulls)
            self.actual[row, i] = data.target[held] if self._kept(data)[held] else np.nan
            self.history[row, i] = outer[held, s]
            names = (WITHOUT_WEATHER, ALONE, *(pooled_version(x) for x in STRENGTHS))
            for name, f in zip(names, fits, strict=True):
                self.versions[name][row, i] = f.predict(features[held], self.family)
            forecast = np.r_[
                transferred_row(
                    stand_in,
                    fold.mean,
                    fold.spread,
                    fold.open_share[table_row],
                    is_water,
                    self.table.terms,
                    None if fold.country_share is None else fold.country_share[table_row],
                ),
                features[held, data.transferred.shape[1] :],
            ]
            for x, f in zip(STRENGTHS, fits[2:], strict=True):
                self.versions[stand_in_version(x)][row, i] = f.predict(forecast, self.family)
            errors[i] = self._inner_errors(data, inner, i, s, year)
        best = int(np.argmin(errors.mean(axis=0)))
        self.chosen.append(STRENGTHS[best])
        self.versions[NESTED][row] = self.versions[pooled_version(STRENGTHS[best])][row]

    def _inner_errors(
        self,
        data: CircleData,
        inner: Sequence[tuple[int, Array]],
        i: int,
        s: int,
        year: int,
    ) -> Array:
        """Mean squared error at each strength over the circle's other counts, each predicted
        with both it and `year` left out.

        The regional effects with both years out come from the one-year-out fits to first
        order: each year's own pull on the effects, added up.
        """
        everything = self.regional[None][i]
        both_out = {
            other: self.regional[year][i] + self.regional[other][i] - everything
            for other, _ in inner
        }
        errors, scored = np.zeros(len(STRENGTHS)), 0
        kept = self._kept(data)
        for other, history in inner:
            held = int(np.searchsorted(data.years, other))
            if np.isnan(history[held, s]) or not kept[held]:
                continue
            fitted = (data.years != year) & (data.years != other) & ~np.isnan(history[:, s]) & kept
            pulls = [(x, both_out[other]) for x in STRENGTHS]
            predicted = circle_predict(data, history[:, s], fitted, held, self.family, pulls)
            errors += (np.array(predicted) - data.target[held]) ** 2
            scored += 1
        return errors / scored

    def _kept(self, data: CircleData) -> NDArray[np.bool_]:
        """The circle's counts this family fits and scores."""
        return data.target > 0 if self.found_only else np.ones(len(data.target), dtype=np.bool_)

    def _histories(self, circle: int, left_out: tuple[int, ...]) -> Array:
        rates, log_numbers = self.table.circle_histories(circle, left_out)
        return rates if self.family is Family.LOGISTIC else log_numbers

    def result(self) -> FamilyResult:
        jackknife = [
            np.array([fits[i] for held_out, fits in self.regional.items() if held_out is not None])
            for i in range(len(self.species))
        ]
        return FamilyResult(
            family=self.family,
            species=self.species,
            years=self.scored,
            actual=self.actual,
            history=self.history,
            versions=self.versions,
            chosen=tuple(self.chosen),
            terms=tuple(
                transferred_terms(self.table.terms, w, self.table.open_country is not None)
                for w in self.is_water
            ),
            effects=tuple(self.regional[None]),
            jackknife=tuple(jackknife),
            circles=tuple(self.circles),
            rows=tuple(self.rows),
        )


@dataclass(frozen=True)
class Effect:
    """A regional effect per standard deviation of its input, in log-odds of being found or in
    log(number + 1), with its year-jackknife standard error.

    @param adjusted_p_value: Benjamini-Hochberg over every effect of the family.
    """

    species: str
    term: str
    effect: float
    standard_error: float
    p_value: float
    adjusted_p_value: float

    @property
    def is_clear(self) -> bool:
        return self.adjusted_p_value <= FALSE_DISCOVERY_RATE


def regional_effects(result: FamilyResult) -> list[Effect]:
    """Each species' regional effects, tested against 0 by their delete-one-year jackknife
    standard error, since counts in one year share its weather across circles."""
    raw = []
    for species, terms, effect, folds in zip(
        result.species, result.terms, result.effects, result.jackknife, strict=True
    ):
        error = jackknife_error(folds)
        for term, value, se in zip(terms, effect, error, strict=True):
            p = math.erfc(abs(value) / se / math.sqrt(2)) if se > 0 else 1.0
            raw.append((species, term, float(value), float(se), p))
    adjusted = benjamini_hochberg([p for *_, p in raw])
    return [Effect(*values, a) for values, a in zip(raw, adjusted, strict=True)]


def jackknife_error(folds: Array) -> Array:
    """Delete-one-group jackknife standard error of each column, one row per group left out."""
    groups = len(folds)
    return np.asarray(
        np.sqrt((groups - 1) / groups * ((folds - folds.mean(axis=0)) ** 2).sum(axis=0))
    )


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    order = np.argsort(p_values)
    tests = len(p_values)
    scaled = np.array(p_values)[order] * tests / np.arange(1, tests + 1)
    adjusted = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1.0)
    result = np.empty(tests)
    result[order] = adjusted
    return [float(p) for p in result]


def borderline(result: PooledResult) -> NDArray[np.bool_]:
    """Chance species the circle found on `BORDERLINE_FOUND` counts, inclusive."""
    low, high = BORDERLINE_FOUND
    return np.array([low <= result.found_counts[s] <= high for s in result.chances.species])
