from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cbc_forecast.pooled.solve import Array, Design, Family, Penalty, fit, fit_one, mean_response
from cbc_forecast.pooled.table import SHARED_TERMS, WEATHER_TERMS, RegionTable

# The current model's strengths on standardized inputs: C = 0.1 and ridge alpha = 10.
PENALTY = 10.0
# Weak, so a circle that found a species on every count still has a finite baseline.
INTERCEPT_PENALTY = 0.1
MIN_CIRCLE_COUNTS = 10
WEATHER = len(WEATHER_TERMS)


def transferred_terms(is_water: bool) -> tuple[str, ...]:
    """The inputs whose regional effects a circle's fit shrinks toward: weather and effort,
    and for a water species, each weather input times the circle's open-water share."""
    interactions = tuple(f"{t}_x_open_water" for t in WEATHER_TERMS) if is_water else ()
    return (*SHARED_TERMS, *interactions)


@dataclass(frozen=True)
class Fold:
    """The region with one count year left out of everything fitted: the rows, their
    histories, the inputs' standardization, and each circle's open-water share.

    @param fitted: rows fitted in this fold: not in the held-out year, with a history.
    @param z: row, then `SHARED_TERMS`: standardized on the fitted rows, unknown values at 0,
        the fitted rows' mean.
    @param open_share: each row's circle's share of fitted counts with moving water open or
        partly open, less the mean over circles.
    """

    held_out: int | None
    fitted: NDArray[np.bool_]
    z: Array
    open_share: Array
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
        fitted,
        z,
        _open_share(table, fitted),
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


def _known_mean(values: Array) -> Array:
    """Each column's mean over its known values; 0 for a column with none."""
    known = ~np.isnan(values)
    return np.asarray(np.where(known, values, 0).sum(axis=0) / np.maximum(known.sum(axis=0), 1))


def regional_fit(
    table: RegionTable, fold: Fold, species: int, family: Family, is_water: bool
) -> Array:
    """The species' regional effects of `transferred_terms(is_water)`, per standard deviation.

    Fits the fold's rows of each circle that found the species on one of them and has at least
    `MIN_CIRCLE_COUNTS`; each circle has its own baseline and its own log(participants) effect.
    With no such circle, every effect is 0, so a circle's fit shrinks toward 0 as if alone.
    """
    rows = _regional_rows(table, fold, species)
    if not rows.any():
        return np.zeros(len(transferred_terms(is_water)))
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


def regional_circles(table: RegionTable, fold: Fold, species: int) -> tuple[int, int]:
    """The number of circles and of counts in the species' regional fit."""
    rows = _regional_rows(table, fold, species)
    return len(np.unique(table.circle[rows])), int(rows.sum())


def _regional_rows(table: RegionTable, fold: Fold, species: int) -> NDArray[np.bool_]:
    circles = len(table.codes)
    rows_per_circle = np.bincount(table.circle[fold.fitted], minlength=circles)
    found_per_circle = np.bincount(
        table.circle[fold.fitted], weights=table.found[fold.fitted, species], minlength=circles
    )
    eligible = (rows_per_circle >= MIN_CIRCLE_COUNTS) & (found_per_circle > 0)
    return np.asarray(fold.fitted & eligible[table.circle])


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


def circle_predict(
    data: CircleData,
    history: Array,
    fitted: NDArray[np.bool_],
    held: int,
    family: Family,
    pulls: Sequence[tuple[float, Array] | None],
) -> list[float]:
    """Fits the circle's `fitted` counts alone and predicts count `held`, once per pull: found
    chance or log(number + 1).

    Participants, count year, and the species' history (`history`, by count) always enter,
    shrunk toward 0 at `PENALTY`. With a pull, weather and effort enter too, shrunk at its
    strength toward its prior: 0 for the circle alone, the regional effects for the pooled fit.
    With None, the version has no weather or effort.
    """
    local = np.column_stack(
        [
            _standardized(data.log_participants, fitted),
            _standardized(data.years.astype(np.float64), fitted),
            _standardized(history, fitted),
        ]
    )
    terms = data.transferred.shape[1]
    both = np.column_stack([data.transferred, local])
    predictions = []
    for pull in pulls:
        features, strength, prior = local, np.full(3, PENALTY), np.zeros(3)
        if pull is not None:
            features = both
            strength = np.r_[np.full(terms, pull[0]), strength]
            prior = np.r_[pull[1], prior]
        coefficients, intercept = fit_one(
            features[fitted], data.target[fitted], strength, prior, family
        )
        link = np.array([features[held] @ coefficients + intercept])
        predictions.append(float(mean_response(link, family)[0]))
    return predictions


def _transferred(fold: Fold, rows: NDArray[np.bool_], is_water: bool) -> Array:
    z = fold.z[rows]
    if not is_water:
        return z
    return np.column_stack([z, z[:, :WEATHER] * fold.open_share[rows, None]])


def _history(fold: Fold, family: Family) -> Array:
    return fold.rates if family is Family.LOGISTIC else fold.log_numbers


def _target(table: RegionTable, family: Family) -> Array:
    if family is Family.LOGISTIC:
        return table.found.astype(np.float64)
    return table.log_numbers


def _standardized(values: Array, rows: NDArray[np.bool_] | None = None) -> Array:
    """Standardized on `rows`, or on every value; a constant is only centered."""
    basis = values if rows is None else values[rows]
    spread = float(basis.std())
    return np.asarray((values - basis.mean()) / (spread if spread > 0 else 1.0))
