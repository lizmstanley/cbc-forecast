from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from statistics import fmean

import numpy as np
import psycopg
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from cbc_forecast.circle import CircleSettings
from cbc_forecast.model.data import FEATURES, WEATHER_TERMS, CountYear, Inputs, load_counts

HISTORY_YEARS = 10
RECENT_RATE = "recent_found_rate"
MIN_YEARS_FOUND = 5
MIN_YEARS_MISSED = 5
# Inverse L2 strength on standardized inputs. Picked from 0.03, 0.1, 0.3, and 1 by the
# leave-one-year-out mean Brier score, so that score is slightly optimistic.
REGULARIZATION_C = 0.1
TOTAL_INTERVAL = 0.8


class SpeciesStatus(StrEnum):
    MODELED = "modeled"
    NEAR_CERTAIN = "near_certain"
    RARE = "rare"


class NoCountsError(ValueError):
    def __init__(self) -> None:
        super().__init__("model: no two counts with every input to fit")


class NoHistoryError(ValueError):
    def __init__(self, count_year: int) -> None:
        super().__init__(f"model: no count before {count_year} to give recent found rates")
        self.count_year = count_year


@dataclass(frozen=True)
class Prediction:
    """Per-species chances of being found on count day, and the species total they imply.

    `total_low` and `total_high` bound the central 80% of the species total.
    """

    chances: Mapping[str, float]
    expected_total: float
    total_low: int
    total_high: int


class NoCandidateValuesError(ValueError):
    def __init__(self, candidate: str) -> None:
        super().__init__(f"model: no fitted count has a value for {candidate}")
        self.candidate = candidate


class Model:
    """Per-species chance of being found on count day, fitted to the counts it was given.

    Each species' inputs add its found rate over the counts before, so the fit follows
    a species' rise or fall that a straight-line year trend cannot. A count missing weather
    is not fitted, but still counts in the history of the counts after it.

    @param use_weather: False leaves out the weather inputs, to measure what they add.
    @param candidate: a candidate measure to add as an input. A count without its value gets
        the mean of the fitted counts that have one.
    @param species: the species to fit, of those the model would fit; None for all of them.
    @throws NoCandidateValuesError: no fitted count has the candidate's value.
    """

    def __init__(
        self,
        counts: Sequence[CountYear],
        *,
        use_weather: bool = True,
        candidate: str | None = None,
        species: Collection[str] | None = None,
    ) -> None:
        self._counts = tuple(sorted(counts, key=lambda c: c.year))
        self._first_input = 0 if use_weather else len(WEATHER_TERMS)
        self.candidate = candidate
        self.terms = (
            *FEATURES[self._first_input :],
            *((candidate,) if candidate else ()),
            RECENT_RATE,
        )
        rows = [
            (c, inputs, history)
            for c in self._counts
            if (inputs := c.inputs) is not None and (history := self.history(c.year))
        ]
        if not rows:
            raise NoCountsError()
        self._fill = _candidate_mean(candidate, [c for c, _, _ in rows])
        found_sets = [c.found for c, _, _ in rows]
        names = sorted(set().union(*found_sets))
        self.years = len(rows)
        self.years_found = {s: sum(s in found for found in found_sets) for s in names}
        self.frequencies: dict[str, float] = {}
        self._fits: dict[str, Pipeline] = {}
        features = np.array([self._features(inputs, c.candidates) for c, inputs, _ in rows])
        # Each fit is a few dozen rows, so threaded linear algebra only adds contention:
        # on a busy machine one thread fits four times faster.
        with threadpool_limits(limits=1):
            for s in names:
                if self.status(s) is not SpeciesStatus.MODELED:
                    self.frequencies[s] = self.years_found[s] / self.years
                    continue
                if species is not None and s not in species:
                    continue
                rates = [recent_found_rate(history, s) for _, _, history in rows]
                found = np.array([s in found for found in found_sets])
                self._fits[s] = _fit_species(np.column_stack([features, rates]), found)

    @property
    def modeled(self) -> list[str]:
        return list(self._fits)

    def history(self, count_year: int) -> tuple[CountYear, ...]:
        """The model's counts from the last `HISTORY_YEARS` counts before the year."""
        return history(self._counts, count_year)

    def status(self, species: str) -> SpeciesStatus:
        return species_status(self.years_found[species], self.years)

    def coefficients(self, species: str) -> dict[str, float]:
        """Change in log-odds of being found per standard deviation of each input."""
        regression = self._fits[species][-1]
        return dict(zip(self.terms, (float(c) for c in regression.coef_[0]), strict=True))

    def predict(self, inputs: Inputs, candidates: Mapping[str, float] | None = None) -> Prediction:
        """@param candidates: candidate values by name; the model's candidate, when missing,
            takes the fitted mean.
        @throws NoHistoryError: the model has no count before `inputs.count_year`.
        """
        history = self.history(inputs.count_year)
        if not history:
            raise NoHistoryError(inputs.count_year)
        known = self._features(inputs, candidates or {})
        chances = dict(self.frequencies)
        for s, pipeline in self._fits.items():
            features = np.array([[*known, recent_found_rate(history, s)]])
            chances[s] = float(pipeline.predict_proba(features)[0, 1])
        chances = dict(sorted(chances.items()))
        low, high = central_interval(total_distribution(chances.values()), TOTAL_INTERVAL)
        return Prediction(chances, sum(chances.values()), low, high)

    def _features(self, inputs: Inputs, candidates: Mapping[str, float]) -> tuple[float, ...]:
        weather = inputs.vector()[self._first_input :]
        if self.candidate is None:
            return weather
        return (*weather, candidates.get(self.candidate, self._fill))


def build_model(conn: psycopg.Connection, circle_id: int, circle: CircleSettings) -> Model:
    """Fits the model to every count of the circle."""
    return Model(load_counts(conn, circle_id, circle))


def history(counts: Sequence[CountYear], count_year: int) -> tuple[CountYear, ...]:
    """The last `HISTORY_YEARS` of `counts`, in year order, before the year."""
    before = [c for c in counts if c.year < count_year]
    return tuple(before[-HISTORY_YEARS:])


def species_status(years_found: int, years: int) -> SpeciesStatus:
    if years_found < MIN_YEARS_FOUND:
        return SpeciesStatus.RARE
    if years - years_found < MIN_YEARS_MISSED:
        return SpeciesStatus.NEAR_CERTAIN
    return SpeciesStatus.MODELED


def recent_found_rate(history: Sequence[CountYear], species: str) -> float:
    return fmean(species in c.found for c in history)


def total_distribution(chances: Iterable[float]) -> NDArray[np.float64]:
    """Chance of each species total, 0 up to the number of species, for independent chances."""
    distribution = np.array([1.0])
    for p in chances:
        distribution = np.convolve(distribution, [1.0 - p, p])
    return distribution


def central_interval(distribution: NDArray[np.float64], coverage: float) -> tuple[int, int]:
    """Smallest and largest totals that leave at most (1 - coverage) / 2 in each tail."""
    cumulative = np.cumsum(distribution)
    tail = (1.0 - coverage) / 2
    return int(np.searchsorted(cumulative, tail)), int(np.searchsorted(cumulative, 1.0 - tail))


def _candidate_mean(candidate: str | None, counts: Sequence[CountYear]) -> float:
    if candidate is None:
        return 0.0
    values = [c.candidates[candidate] for c in counts if candidate in c.candidates]
    if not values:
        raise NoCandidateValuesError(candidate)
    return fmean(values)


def _fit_species(features: NDArray[np.float64], found: NDArray[np.bool_]) -> Pipeline:
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(C=REGULARIZATION_C))
    pipeline.fit(features, found)
    return pipeline
