from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cbc_forecast.pooled.solve import Array, Design, Family, Penalty, fit, fit_one, mean_response
from cbc_forecast.pooled.table import EFFORT_TERMS, RegionTable

# The current model's strengths on standardized inputs: C = 0.1 and ridge alpha = 10.
PENALTY = 10.0
# Weak, so a circle that found a species on every count still has a finite baseline.
INTERCEPT_PENALTY = 0.1
MIN_CIRCLE_COUNTS = 10
SNOW_TERM = "snow_depth_in"
OPEN_COUNTRY_TERM = f"{SNOW_TERM}_x_open_country"


def transferred_terms(
    terms: Sequence[str], is_water: bool, has_open_country: bool
) -> tuple[str, ...]:
    """The inputs whose regional effects a circle's fit shrinks toward: weather and effort;
    for a water species, each weather input times the circle's open-water share; and with
    `has_open_country`, snow depth times the circle's open-country share.

    @param terms: the shared terms, weather first, as `pooled_terms` gives them.
    """
    weather = terms[: _weather_count(terms)]
    water = tuple(f"{t}_x_open_water" for t in weather) if is_water else ()
    country = (OPEN_COUNTRY_TERM,) if has_open_country else ()
    return (*terms, *water, *country)


def _weather_count(terms: Sequence[str]) -> int:
    return sum(t not in EFFORT_TERMS for t in terms)


@dataclass(frozen=True)
class Fold:
    """The region with one count year left out of everything fitted: the rows, their
    histories, the inputs' standardization, and each circle's open-water share.

    @param terms: the table's shared terms.
    @param fitted: rows fitted in this fold: not in the held-out year, with a history.
    @param z: row, then `terms`: standardized on the fitted rows, unknown values at 0,
        the fitted rows' mean.
    @param open_share: each row's circle's share of fitted counts with moving water open or
        partly open, less the mean over circles.
    @param country_share: each row's circle's open-country share less the mean over circles
        with one, 0 when unknown; None when the table has no open-country shares.
    """

    held_out: int | None
    terms: tuple[str, ...]
    fitted: NDArray[np.bool_]
    z: Array
    open_share: Array
    country_share: Array | None
    rates: Array
    log_numbers: Array
    mean: Array
    spread: Array


def make_fold(table: RegionTable, held_out: int | None) -> Fold:
    rates, log_numbers = table.histories(() if held_out is None else (held_out,))
    fitted = (table.year != held_out) & ~np.isnan(rates[:, 0])
    values = table.shared[fitted]
    mean = _known_mean(values)
    spread = np.sqrt(_known_mean((values - mean) ** 2))
    spread[~(spread > 0)] = 1.0
    z = np.nan_to_num((table.shared - mean) / spread, nan=0.0)
    return Fold(
        held_out,
        table.terms,
        fitted,
        z,
        _open_share(table, fitted),
        _country_share(table),
        rates,
        log_numbers,
        mean,
        spread,
    )


def _open_share(table: RegionTable, fitted: NDArray[np.bool_]) -> Array:
    known = fitted & ~np.isnan(table.open_water)
    circles = len(table.codes)
    counts = np.bincount(table.circle[known], minlength=circles)
    opens = np.bincount(table.circle[known], weights=table.open_water[known], minlength=circles)
    with np.errstate(invalid="ignore"):
        share = opens / counts
    share = np.nan_to_num(share, nan=float(_known_mean(share[:, None])[0]))
    return np.asarray((share - share.mean())[table.circle])


def _country_share(table: RegionTable) -> Array | None:
    if table.open_country is None:
        return None
    share = table.open_country
    centered = np.nan_to_num(share - np.nanmean(share), nan=0.0)
    return np.asarray(centered[table.circle])


def _known_mean(values: Array) -> Array:
    """Each column's mean over its known values; 0 for a column with none."""
    known = ~np.isnan(values)
    return np.asarray(np.where(known, values, 0).sum(axis=0) / np.maximum(known.sum(axis=0), 1))


def regional_fit(
    table: RegionTable,
    fold: Fold,
    species: int,
    family: Family,
    is_water: bool,
    *,
    found_only: bool = False,
) -> Array:
    """The species' regional effects of `transferred_terms`, per standard deviation.

    Fits the fold's rows of each circle that found the species on one of them and has at least
    `MIN_CIRCLE_COUNTS`; each circle has its own baseline and its own log(participants) effect.
    With no such circle, every effect is 0, so a circle's fit shrinks toward 0 as if alone.

    @param found_only: fits only the rows that found the species.
    """
    rows = _regional_rows(table, fold, species, found_only=found_only)
    if not rows.any():
        return np.zeros(
            len(transferred_terms(table.terms, is_water, fold.country_share is not None))
        )
    circles = table.circle[rows]
    group = np.cumsum(np.r_[0, circles[1:] != circles[:-1]]).astype(np.intp)
    participants = table.log_participants[rows]
    centered = participants - (np.bincount(group, weights=participants) / np.bincount(group))[group]
    transferred = _transferred(fold, rows, is_water)
    history = _history(fold, family)[rows, species]
    design = Design(
        shared=np.column_stack(
            [
                transferred,
                _standardized(table.year[rows].astype(np.float64)),
                _standardized(history),
            ]
        ),
        local=np.column_stack([np.ones(rows.sum()), centered]),
        group=group,
        target=_target(table, family)[rows, species],
    )
    terms = transferred.shape[1]
    groups = design.groups
    penalty = Penalty(
        shared=np.full(terms + 2, PENALTY),
        shared_prior=np.zeros(terms + 2),
        local=np.array([INTERCEPT_PENALTY, PENALTY]),
        local_prior=np.zeros((groups, 2)),
    )
    return fit(design, penalty, family).shared[:terms]


def regional_circles(
    table: RegionTable, fold: Fold, species: int, *, found_only: bool = False
) -> tuple[int, int]:
    """The number of circles and of counts in the species' regional fit."""
    rows = _regional_rows(table, fold, species, found_only=found_only)
    return len(np.unique(table.circle[rows])), int(rows.sum())


def _regional_rows(
    table: RegionTable, fold: Fold, species: int, *, found_only: bool
) -> NDArray[np.bool_]:
    circles = len(table.codes)
    rows_per_circle = np.bincount(table.circle[fold.fitted], minlength=circles)
    found_per_circle = np.bincount(
        table.circle[fold.fitted], weights=table.found[fold.fitted, species], minlength=circles
    )
    eligible = (rows_per_circle >= MIN_CIRCLE_COUNTS) & (found_per_circle > 0)
    rows = fold.fitted & eligible[table.circle]
    return np.asarray(rows & table.found[:, species] if found_only else rows)


@dataclass(frozen=True)
class CircleData:
    """One circle's fitted counts for one species and model, in year order.

    @param transferred: count, then `transferred_terms`, standardized as the region's fold.
    @param target: found (1 or 0) or log(number + 1).
    """

    years: NDArray[np.intp]
    transferred: Array
    log_participants: Array
    target: Array


def circle_data(
    table: RegionTable, fold: Fold, circle: int, species: int, family: Family, is_water: bool
) -> CircleData:
    own = table.circle == circle
    return CircleData(
        years=table.year[own],
        transferred=_transferred(fold, own, is_water),
        log_participants=table.log_participants[own],
        target=_target(table, family)[own, species],
    )


@dataclass(frozen=True)
class LocalScale:
    """The standardization of a circle's own inputs on its fitted counts: log(participants),
    count year, and the species' history."""

    mean: Array
    spread: Array

    def apply(self, values: Array) -> Array:
        return np.asarray((values - self.mean) / self.spread)


def local_scale(data: CircleData, history: Array, fitted: NDArray[np.bool_]) -> LocalScale:
    """A constant input is only centered."""
    values = _local_values(data, history)[fitted]
    spread = values.std(axis=0)
    spread[~(spread > 0)] = 1.0
    return LocalScale(values.mean(axis=0), spread)


@dataclass(frozen=True)
class CircleFit:
    """A circle's fit for one pull: coefficients on the transferred terms, then on its own
    standardized inputs, and the intercept. A version without weather or effort has 0 on every
    transferred term."""

    coefficients: Array
    intercept: float

    def predict(self, features: Array, family: Family) -> float:
        """@param features: transferred terms, then the circle's own standardized inputs."""
        link = np.array([features @ self.coefficients + self.intercept])
        return float(mean_response(link, family)[0])


def circle_features(data: CircleData, history: Array, scale: LocalScale) -> Array:
    """Count, then the transferred terms and the circle's own standardized inputs."""
    return np.column_stack([data.transferred, scale.apply(_local_values(data, history))])


def circle_fits(
    data: CircleData,
    features: Array,
    fitted: NDArray[np.bool_],
    family: Family,
    pulls: Sequence[tuple[float, Array] | None],
) -> list[CircleFit]:
    """Fits the circle's `fitted` counts alone, once per pull.

    Participants, count year, and the species' history always enter, shrunk toward 0 at
    `PENALTY`. With a pull, weather and effort enter too, shrunk at its strength toward its
    prior: 0 for the circle alone, the regional effects for the pooled fit. With None, the
    version has no weather or effort.

    @param features: as `circle_features` gives them.
    """
    terms = data.transferred.shape[1]
    fits = []
    for pull in pulls:
        if pull is None:
            coefficients, intercept = fit_one(
                features[fitted, terms:],
                data.target[fitted],
                np.full(3, PENALTY),
                np.zeros(3),
                family,
            )
            fits.append(CircleFit(np.r_[np.zeros(terms), coefficients], intercept))
            continue
        strength = np.r_[np.full(terms, pull[0]), np.full(3, PENALTY)]
        prior = np.r_[pull[1], np.zeros(3)]
        coefficients, intercept = fit_one(
            features[fitted], data.target[fitted], strength, prior, family
        )
        fits.append(CircleFit(coefficients, intercept))
    return fits


def circle_predict(
    data: CircleData,
    history: Array,
    fitted: NDArray[np.bool_],
    held: int,
    family: Family,
    pulls: Sequence[tuple[float, Array] | None],
) -> list[float]:
    """`circle_fits`, then each fit's prediction of count `held`: found chance or
    log(number + 1).

    @param history: the species' history, by count.
    """
    features = circle_features(data, history, local_scale(data, history, fitted))
    return [
        f.predict(features[held], family)
        for f in circle_fits(data, features, fitted, family, pulls)
    ]


def transferred_row(
    values: Array,
    mean: Array,
    spread: Array,
    open_share: float,
    is_water: bool,
    terms: Sequence[str],
    country_share: float | None,
) -> Array:
    """Shared term values as transferred terms, standardized by `mean` and `spread`; an
    unknown value (NaN) sits at the mean.

    @param values: by `terms`, as `pooled_terms` gives them.
    @param open_share: the circle's open-water share less the mean over circles, as `Fold`
        gives it.
    @param country_share: the circle's open-country share less the mean over circles, as
        `Fold` gives it; None without the interaction.
    """
    z = np.nan_to_num((values - mean) / spread, nan=0.0)
    return np.asarray(_with_interactions(z[None, :], terms, is_water, open_share, country_share)[0])


def _local_values(data: CircleData, history: Array) -> Array:
    return np.column_stack([data.log_participants, data.years.astype(np.float64), history])


def _transferred(fold: Fold, rows: NDArray[np.bool_], is_water: bool) -> Array:
    return _with_interactions(
        fold.z[rows],
        fold.terms,
        is_water,
        fold.open_share[rows],
        None if fold.country_share is None else fold.country_share[rows],
    )


def _with_interactions(
    z: Array,
    terms: Sequence[str],
    is_water: bool,
    open_share: Array | float,
    country_share: Array | float | None,
) -> Array:
    """Rows of standardized shared terms with the `transferred_terms` interactions after them.

    @param open_share: by row, or one for every row.
    @param country_share: the same; None without the interaction.
    """
    columns = [z]
    if is_water:
        columns.append(z[:, : _weather_count(terms)] * np.reshape(open_share, (-1, 1)))
    if country_share is not None:
        snow = z[:, [terms.index(SNOW_TERM)]]
        columns.append(snow * np.reshape(country_share, (-1, 1)))
    return np.column_stack(columns)


def _history(fold: Fold, family: Family) -> Array:
    return fold.rates if family is Family.LOGISTIC else fold.log_numbers


def _target(table: RegionTable, family: Family) -> Array:
    if family is Family.LOGISTIC:
        return table.found.astype(np.float64)
    return table.log_numbers


def _standardized(values: Array) -> Array:
    """A constant is only centered."""
    spread = float(values.std())
    return np.asarray((values - values.mean()) / (spread if spread > 0 else 1.0))
