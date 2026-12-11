import math
from collections.abc import Mapping
from dataclasses import dataclass
from statistics import fmean, quantiles

import numpy as np

from cbc_forecast.forecast.choose import TotalCheck
from cbc_forecast.model.numbers import error_range
from cbc_forecast.pooled.fit import (
    CircleFit,
    circle_data,
    circle_features,
    circle_fits,
    local_scale,
    make_fold,
    transferred_row,
)
from cbc_forecast.pooled.ice import COUNT_DAY_TERMS, IceEstimate
from cbc_forecast.pooled.iemre import BEFORE_TERMS
from cbc_forecast.pooled.solve import Array, Family
from cbc_forecast.pooled.stand_ins import stand_in_vector
from cbc_forecast.pooled.table import EFFORT_TERMS, HISTORY_COUNTS, RegionTable
from cbc_forecast.pooled.validate import (
    FALSE_DISCOVERY_RATE,
    WITHOUT_WEATHER,
    FamilyResult,
    PooledResult,
    forecast_strength,
    pooled_version,
    regional_effects,
    stand_in_version,
)


class OpenCountryModelError(ValueError):
    """The forecast has no snow depth by open country term, so a fit with it can't be stored."""

    def __init__(self) -> None:
        super().__init__("pooled model: the forecast has no snow depth by open country term")


@dataclass(frozen=True)
class PooledSpecies:
    """One species' pooled fit on every count of the circle.

    @param coefficients: on the transferred terms, then log(participants), count year, and
        history, each of the last three standardized by `local_mean` and `local_spread`.
    @param history: the species' found rate, or mean log(number + 1), over the circle's last
        `HISTORY_COUNTS` counts before the forecast year.
    @param adjusted_p_values: by transferred term, its regional effect's Benjamini-Hochberg
        adjusted p-value, as `regional_effects` gives it; empty in a model file from before
        they were kept.
    """

    coefficients: tuple[float, ...]
    intercept: float
    local_mean: tuple[float, ...]
    local_spread: tuple[float, ...]
    is_water: bool
    history: float
    adjusted_p_values: Mapping[str, float]


@dataclass(frozen=True)
class PooledFamily:
    """@param error_low: numbers only: by species, the 10th percentile of its held-out errors
        on log(number + 1) with forecast stand-ins; empty for chances.
    @param error_high: the 90th percentile.
    """

    strength: float
    species: Mapping[str, PooledSpecies]
    error_low: Mapping[str, float]
    error_high: Mapping[str, float]

    def adjusted_p_value(self, species: str, term: str) -> float | None:
        """The smallest adjusted p-value of the term's regional effects on the species: its
        own and any interaction of it, such as with open water; None when the species isn't
        in this family or the model file kept none."""
        fitted = self.species.get(species)
        if fitted is None:
            return None
        values = fitted.adjusted_p_values
        return min(
            (p for t, p in values.items() if t == term or t.startswith(f"{term}_x_")),
            default=None,
        )


@dataclass(frozen=True)
class WeatherPush:
    """One weather input's push on a pooled species: its chance and number with the input at
    the region's mean over the fitted counts and every other input as forecast.

    @param chance: the chance at the mean; None when the species' chance isn't the pooled fit's.
    @param log_number: log(number + 1) at the mean; None when its number isn't the pooled fit's.
    @param chance_p_value: as `PooledFamily.adjusted_p_value` gives it for chances.
    @param number_p_value: the same for numbers.
    """

    term: str
    chance: float | None
    log_number: float | None
    chance_p_value: float | None
    number_p_value: float | None

    @property
    def is_chance_clear(self) -> bool | None:
        return _is_clear(self.chance_p_value)

    @property
    def is_number_clear(self) -> bool | None:
        return _is_clear(self.number_p_value)


def _is_clear(p_value: float | None) -> bool | None:
    """The `Effect.is_clear` rule; None when the p-value is unknown."""
    return None if p_value is None else p_value <= FALSE_DISCOVERY_RATE


@dataclass(frozen=True)
class PooledModel:
    """The pooled fit's derived values a forecast needs.

    @param terms: the shared terms the fit learned, as `pooled_terms` gives them.
    @param term_mean: by `terms`, the region's mean over its fitted counts.
    @param term_spread: the same, standard deviations.
    @param open_share: the circle's open-water share less the mean over circles.
    @param offsets: by term, what is added to a forecast stand-in to put it on the counters'
        scale.
    @param effort: by effort term, log(1 + mean party hours) over the circle's recent counts.
    @param total: the species total's held-out errors with forecast stand-ins.
    @param ice: by water ice term, its estimate; a term absent did not beat the circle's mean
        level and sits at the region's mean.
    @param when_found: the numbers' species fitted only to the counts that found each, its
        range from held-out predictions raised as `raised_stand_ins` raises them; None in a
        model file from before it was kept.
    """

    terms: tuple[str, ...]
    term_mean: tuple[float, ...]
    term_spread: tuple[float, ...]
    open_share: float
    offsets: Mapping[str, float]
    effort: Mapping[str, float]
    chances: PooledFamily
    numbers: PooledFamily
    total: TotalCheck
    ice: Mapping[str, IceEstimate]
    when_found: PooledFamily | None

    def water_ice(
        self,
        weather: Mapping[str, float],
        before: Mapping[str, float],
        lakes_frozen: float | None,
    ) -> dict[str, float]:
        """Each estimated water ice term's level, 0 open to 3 frozen, by name.

        @param weather: the forecast stand-in for each weather term it has, by name.
        @param before: `BEFORE_TERMS` values over the days before the count.
        @param lakes_frozen: the share of the circle's tracked lakes frozen the day before;
            None when unknown or untracked.
        """
        values = stand_in_vector(weather, self.offsets, self.effort, self.terms)
        inputs = np.r_[
            [before[t] for t in BEFORE_TERMS],
            [values[self.terms.index(t)] for t in COUNT_DAY_TERMS],
        ]
        return {term: e.level(inputs, lakes_frozen) for term, e in self.ice.items()}

    def predict(
        self, weather: Mapping[str, float], participants: int, count_year: int
    ) -> tuple[dict[str, float], dict[str, tuple[float, float, float]]]:
        """Each pooled species' chance, and its log(number + 1) with its 80% range.

        @param weather: the forecast stand-in for each weather term it has, by name.
        """
        chances = self._predicted(self.chances, Family.LOGISTIC, weather, participants, count_year)
        logs = self._predicted(self.numbers, Family.GAUSSIAN, weather, participants, count_year)
        numbers = {
            s: (log, log + self.numbers.error_low[s], log + self.numbers.error_high[s])
            for s, log in logs.items()
        }
        return chances, numbers

    def when_found_numbers(
        self, weather: Mapping[str, float], participants: int, count_year: int
    ) -> dict[str, tuple[float, float, float]]:
        """Each pooled number species' log(number + 1) when found, with its 80% range: the
        found-only fit's, raised to the number over every count where it falls below; empty
        without a found-only fit.

        @param weather: as `predict` takes it.
        """
        found = self.when_found
        if found is None:
            return {}
        logs = self._predicted(self.numbers, Family.GAUSSIAN, weather, participants, count_year)
        found_logs = self._predicted(found, Family.GAUSSIAN, weather, participants, count_year)
        raised = {s: max(found_logs[s], logs[s]) for s in found_logs}
        return {
            s: (log, log + found.error_low[s], log + found.error_high[s])
            for s, log in raised.items()
        }

    def _predicted(
        self,
        fitted: PooledFamily,
        family: Family,
        weather: Mapping[str, float],
        participants: int,
        count_year: int,
    ) -> dict[str, float]:
        values = stand_in_vector(weather, self.offsets, self.effort, self.terms)
        mean, spread = np.array(self.term_mean), np.array(self.term_spread)

        def predicted(species: PooledSpecies) -> float:
            row = transferred_row(
                values, mean, spread, self.open_share, species.is_water, self.terms, None
            )
            local = (
                np.array([math.log(participants), count_year, species.history])
                - np.array(species.local_mean)
            ) / np.array(species.local_spread)
            fit = CircleFit(np.array(species.coefficients), species.intercept)
            return fit.predict(np.r_[row, local], family)

        return {s: predicted(p) for s, p in fitted.species.items()}

    def weather_pushes(
        self, weather: Mapping[str, float], participants: int, count_year: int
    ) -> dict[str, tuple[WeatherPush, ...]]:
        """By pooled species, each weather term's push, in `terms` order.

        @param weather: as `predict` takes it.
        """
        species = sorted({*self.chances.species, *self.numbers.species})
        pushes: dict[str, list[WeatherPush]] = {s: [] for s in species}
        for term in (t for t in self.terms if t not in EFFORT_TERMS):
            at_mean = {t: v for t, v in weather.items() if t != term}
            chances, numbers = self.predict(at_mean, participants, count_year)
            for s in species:
                pushes[s].append(
                    WeatherPush(
                        term,
                        chances.get(s),
                        numbers[s][0] if s in numbers else None,
                        self.chances.adjusted_p_value(s, term),
                        self.numbers.adjusted_p_value(s, term),
                    )
                )
        return {s: tuple(p) for s, p in pushes.items()}


def recent_histories(
    found: Mapping[int, frozenset[str]],
    numbers: Mapping[int, Mapping[str, int]],
    year: int,
) -> tuple[dict[str, float], dict[str, float]]:
    """Each species' found rate and mean log(number + 1) over the last `HISTORY_COUNTS` counts
    before the year, by species; a species none of them found is absent.

    @param found: species found on count day by count year, for every count.
    @param numbers: the number seen of each species found, by count year.
    """
    years = sorted(y for y in found if y < year)[-HISTORY_COUNTS:]
    species = {s for y in years for s in found[y]}
    rates = {s: fmean(s in found[y] for y in years) for s in species}
    logs = {s: fmean(math.log1p(numbers.get(y, {}).get(s, 0)) for y in years) for s in species}
    return rates, logs


def build_pooled_model(
    table: RegionTable,
    result: PooledResult,
    stand_ins: tuple[Mapping[str, float], Mapping[str, float]],
    histories: tuple[Mapping[str, float], Mapping[str, float]],
    ice: Mapping[str, IceEstimate],
) -> PooledModel:
    """Fits the circle on every count at each model's `forecast_strength`, toward the regional
    effects fitted on every year.


    @param stand_ins: the offsets and the recent effort the forecast adds to its weather.
    @param histories: found rates and mean log(number + 1) before the forecast year, from
        `recent_histories`.
    @param ice: by water ice term, its estimate, for the terms that beat the mean level.
    @raises OpenCountryModelError: the table has open-country shares.
    """
    if table.open_country is not None:
        raise OpenCountryModelError()
    fold = make_fold(table, None)
    circle = table.code_index(result.circle)
    own = np.flatnonzero(table.circle == circle)
    return PooledModel(
        terms=table.terms,
        term_mean=tuple(float(v) for v in fold.mean),
        term_spread=tuple(float(v) for v in fold.spread),
        open_share=float(fold.open_share[own[0]]),
        offsets=dict(stand_ins[0]),
        effort=dict(stand_ins[1]),
        chances=_family(table, result.chances, circle, histories[0]),
        numbers=_family(table, result.numbers, circle, histories[1]),
        total=stand_in_total(table, result),
        ice=dict(ice),
        when_found=_family(
            table, result.when_found, circle, histories[1], raised=raised_stand_ins(result)
        ),
    )


def raised_stand_ins(result: PooledResult) -> Array:
    """The number when found's held-out predictions with forecast stand-ins, each at its
    forecast strength, raised to the number over every count where it falls below, as a
    forecast raises it."""
    found, numbers = result.when_found, result.numbers
    return np.maximum(
        found.versions[stand_in_version(forecast_strength(found))],
        numbers.versions[stand_in_version(forecast_strength(numbers))],
    )


def _family(
    table: RegionTable,
    result: FamilyResult,
    circle: int,
    histories: Mapping[str, float],
    raised: Array | None = None,
) -> PooledFamily:
    """@param raised: for the number when found, its held-out predictions as
    `raised_stand_ins` gives them: the circle's fit then takes only the counts that found
    each species, and the range comes from these predictions' errors."""
    fold = make_fold(table, None)
    strength = forecast_strength(result)
    past = (fold.rates if result.family is Family.LOGISTIC else fold.log_numbers)[
        table.circle == circle
    ]
    adjusted: dict[str, dict[str, float]] = {}
    for effect in regional_effects(result):
        adjusted.setdefault(effect.species, {})[effect.term] = effect.adjusted_p_value
    species = {}
    for name, terms, effects in zip(result.species, result.terms, result.effects, strict=True):
        s = table.species.index(name)
        is_water = len(terms) > len(table.terms)
        data = circle_data(table, fold, circle, s, result.family, is_water)
        fitted = ~np.isnan(past[:, s])
        if raised is not None:
            fitted &= data.target > 0
        scale = local_scale(data, past[:, s], fitted)
        features = circle_features(data, past[:, s], scale)
        (fit,) = circle_fits(data, features, fitted, result.family, [(strength, effects)])
        species[name] = PooledSpecies(
            tuple(float(v) for v in fit.coefficients),
            fit.intercept,
            tuple(float(v) for v in scale.mean),
            tuple(float(v) for v in scale.spread),
            is_water,
            histories.get(name, 0.0),
            adjusted.get(name, {}),
        )
    if result.family is Family.LOGISTIC:
        return PooledFamily(strength, species, {}, {})
    predicted = result.versions[stand_in_version(strength)] if raised is None else raised
    low, high = error_range(result.actual - predicted)
    return PooledFamily(
        strength,
        species,
        dict(zip(result.species, (float(v) for v in low), strict=True)),
        dict(zip(result.species, (float(v) for v in high), strict=True)),
    )


def stand_in_total(table: RegionTable, result: PooledResult) -> TotalCheck:
    """The species total's held-out errors: each year's pooled chances with forecast stand-ins,
    plus the found rate of every other species the circle has found, against the species it
    found. History is every species' found rate."""
    chances = result.chances
    circle = table.code_index(result.circle)
    years = table.year[table.circle == circle]
    found = table.found[table.circle == circle]
    modeled = [table.species.index(s) for s in chances.species]
    predicted = chances.versions[stand_in_version(forecast_strength(chances))]
    errors, history_errors = [], []
    for row, year in enumerate(chances.years):
        rates, _ = table.circle_histories(circle, (year,))
        held = int(np.searchsorted(years, year))
        history = np.nan_to_num(rates[held])
        actual = float(found[held].sum())
        others = history.sum() - history[modeled].sum()
        errors.append(actual - (predicted[row].sum() + others))
        history_errors.append(abs(actual - history.sum()))
    deciles = quantiles(errors, n=10, method="inclusive")
    return TotalCheck(
        years=len(errors),
        error_low=deciles[0],
        error_high=deciles[-1],
        mae=fmean(abs(e) for e in errors),
        mae_history=fmean(history_errors),
    )


def ships(result: PooledResult) -> bool:
    """Whether the pooled fit fed forecast stand-ins beats the version without weather on both
    models' held-out scores."""
    return all(
        family.scores(stand_in_version(forecast_strength(family))) < family.scores(WITHOUT_WEATHER)
        for family in (result.chances, result.numbers)
    )


def scores(family: FamilyResult) -> dict[str, float]:
    """The held-out scores a forecast weighs: history, without weather, the pooled fit at its
    forecast strength on recorded weather, and the same fed forecast stand-ins."""
    strength = forecast_strength(family)
    return {
        "history": family.scores("history"),
        WITHOUT_WEATHER: family.scores(WITHOUT_WEATHER),
        "pooled": family.scores(pooled_version(strength)),
        "stand_ins": family.scores(stand_in_version(strength)),
    }
