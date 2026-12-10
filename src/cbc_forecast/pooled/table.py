import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal

import numpy as np
from numpy.typing import NDArray

from cbc_forecast.cbc_results.download import RegionCircle, RegionCount
from cbc_forecast.pooled.solve import Array

WEATHER_TERMS = (
    "low_f",
    "high_f",
    "max_wind_mph",
    "snow_depth_in",
    "still_water_frozen",
    "moving_water_frozen",
    "snow_falling",
    "rain_falling",
    "fog",
)
EFFORT_TERMS = ("log_foot_hours", "log_car_hours", "log_feeder_hours", "log_owling_hours")
SHARED_TERMS = (*WEATHER_TERMS, *EFFORT_TERMS)
FREEZE_LEVEL = {"open": 0.0, "partly_open": 1.0, "partly_frozen": 2.0, "frozen": 3.0}
FALL_LEVEL = {"none": 0.0, "light": 1.0, "heavy": 2.0}
OPEN_WATER = ("open", "partly_open")
HISTORY_COUNTS = 10


@dataclass(frozen=True)
class RegionTable:
    """The region's fitted counts as arrays, and every count's species values for histories.

    A count is fitted when it has field counters, both temperatures, the strongest wind, and
    snow depth; any other input it lacks is NaN. Every count, fitted or not, counts in the
    history of the counts after it.

    @param circle: each fitted count's circle, as an index into `codes`, in circle order.
    @param shared: fitted count, then `SHARED_TERMS`.
    @param open_water: 1 when moving water was open or partly open, 0 when not, NaN unknown.
    @param found: fitted count, then species: seen on count day.
    @param log_numbers: fitted count, then species: log(number seen + 1).
    @param history_years: by circle, the year of each of its counts.
    @param history_found: by circle, each count, then species, as `found`.
    @param history_log_numbers: by circle, each count, then species, as `log_numbers`.
    """

    codes: tuple[str, ...]
    regions: tuple[str, ...]
    species: tuple[str, ...]
    circle: NDArray[np.intp]
    year: NDArray[np.intp]
    log_participants: Array
    shared: Array
    open_water: Array
    found: NDArray[np.bool_]
    log_numbers: Array
    history_years: tuple[NDArray[np.intp], ...]
    history_found: tuple[NDArray[np.bool_], ...]
    history_log_numbers: tuple[Array, ...]

    def code_index(self, code: str) -> int:
        return self.codes.index(code)

    def histories(self, left_out: Collection[int] = ()) -> tuple[Array, Array]:
        """Each fitted count's found rate and mean log(number + 1) over its circle's last
        `HISTORY_COUNTS` counts before it, leaving out the given years; NaN with none."""
        both = [self.circle_histories(c, left_out) for c in range(len(self.codes))]
        return np.concatenate([r for r, _ in both]), np.concatenate([n for _, n in both])

    def circle_histories(self, circle: int, left_out: Collection[int] = ()) -> tuple[Array, Array]:
        """`histories` for one circle's fitted counts."""
        years = self.year[self.circle == circle]
        kept = ~np.isin(self.history_years[circle], list(left_out))
        counted = self.history_years[circle][kept]
        return (
            _history(counted, self.history_found[circle][kept], years),
            _history(counted, self.history_log_numbers[circle][kept], years),
        )


def region_table(circles: Sequence[RegionCircle], species: Sequence[str]) -> RegionTable:
    """@param species: the species to give values for; any other is left out."""
    names = tuple(species)
    fitted = [
        (c, count, inputs)
        for c, circle in enumerate(circles)
        for count in circle.counts
        if (inputs := _inputs(count)) is not None
    ]
    return RegionTable(
        codes=tuple(circle.code for circle in circles),
        regions=tuple(circle.region for circle in circles),
        species=names,
        circle=np.array([c for c, _, _ in fitted], dtype=np.intp),
        year=np.array([count.year for _, count, _ in fitted], dtype=np.intp),
        log_participants=np.array([inputs.log_participants for _, _, inputs in fitted]),
        shared=np.array([inputs.shared for _, _, inputs in fitted]).reshape(-1, len(SHARED_TERMS)),
        open_water=np.array([inputs.open_water for _, _, inputs in fitted]),
        found=_found([count for _, count, _ in fitted], names),
        log_numbers=_log_numbers([count for _, count, _ in fitted], names),
        history_years=tuple(
            np.array([count.year for count in circle.counts], dtype=np.intp) for circle in circles
        ),
        history_found=tuple(_found(circle.counts, names) for circle in circles),
        history_log_numbers=tuple(_log_numbers(circle.counts, names) for circle in circles),
    )


@dataclass(frozen=True)
class _Inputs:
    log_participants: float
    shared: tuple[float, ...]
    open_water: float


def _inputs(count: RegionCount) -> _Inputs | None:
    """The count's inputs, or None when it lacks one every fitted count needs."""
    weather = count.weather
    if count.participants is None or weather is None:
        return None
    required = (weather.low_f, weather.high_f, weather.max_wind_mph, weather.snow_depth_in)
    if None in required:
        return None
    hours = (count.foot_hours, count.car_hours, count.feeder_hours, count.owling_hours)
    return _Inputs(
        log_participants=math.log(count.participants),
        shared=(
            *(_value(v) for v in required),
            _level(weather.still_water, FREEZE_LEVEL),
            _level(weather.moving_water, FREEZE_LEVEL),
            _level(weather.snow_falling, FALL_LEVEL),
            _level(weather.rain_falling, FALL_LEVEL),
            math.nan if weather.fog is None else float(weather.fog),
            *(math.nan if h is None else math.log1p(float(h)) for h in hours),
        ),
        open_water=math.nan
        if weather.moving_water is None
        else float(weather.moving_water in OPEN_WATER),
    )


def _value(value: int | Decimal | None) -> float:
    return math.nan if value is None else float(value)


def _level(value: str | None, levels: Mapping[str, float]) -> float:
    return math.nan if value is None else levels[value]


def _found(counts: Sequence[RegionCount], species: Sequence[str]) -> NDArray[np.bool_]:
    return np.array(
        [[s in count.numbers for s in species] for count in counts], dtype=np.bool_
    ).reshape(len(counts), len(species))


def _log_numbers(counts: Sequence[RegionCount], species: Sequence[str]) -> Array:
    return np.array(
        [[math.log1p(count.numbers.get(s, 0)) for s in species] for count in counts],
        dtype=np.float64,
    ).reshape(len(counts), len(species))


def _history(
    years: NDArray[np.intp], values: Array | NDArray[np.bool_], at: NDArray[np.intp]
) -> Array:
    """Each year's mean of `values` over the last `HISTORY_COUNTS` counts before it."""
    totals = np.vstack([np.zeros((1, values.shape[1])), np.cumsum(values, axis=0)])
    end = np.searchsorted(years, at, side="left")
    start = np.maximum(end - HISTORY_COUNTS, 0)
    size = (end - start)[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.asarray((totals[end] - totals[start]) / size)
