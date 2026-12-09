from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from statistics import fmean

from cbc_forecast.model.data import CountYear, Inputs
from cbc_forecast.model.fit import Model, Prediction, recent_found_rate

# A candidate fills a missing value with the mean, so one missing from most counts would test
# little more than a constant.
MIN_CANDIDATE_SHARE = 0.5


@dataclass(frozen=True)
class HeldOutYear:
    """One year's prediction from a model fitted without it, and the counts before it."""

    count: CountYear
    prediction: Prediction
    without_weather: Prediction
    prior: tuple[CountYear, ...]
    with_candidates: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    """Chances from each tested candidate's versions, by candidate, then species."""

    @property
    def actual_total(self) -> int:
        return len(self.count.found)

    @property
    def baseline_total(self) -> float:
        return fmean(len(c.found) for c in self.prior)

    def baseline_rate(self, species: str) -> float:
        return recent_found_rate(self.prior, species)

    def chance(self, species: str) -> float:
        return self.prediction.chances.get(species, 0.0)

    def chance_without_weather(self, species: str) -> float:
        return self.without_weather.chances.get(species, 0.0)


@dataclass(frozen=True)
class SpeciesScore:
    species: str
    brier_model: float
    brier_without_weather: float
    brier_baseline: float


@dataclass(frozen=True)
class Validation:
    years_scored: int
    total_mae_model: float
    total_mae_without_weather: float
    total_mae_baseline: float
    total_interval_coverage: float
    species: tuple[SpeciesScore, ...]

    @property
    def brier_model(self) -> float:
        return fmean(s.brier_model for s in self.species)

    @property
    def brier_without_weather(self) -> float:
        return fmean(s.brier_without_weather for s in self.species)

    @property
    def brier_baseline(self) -> float:
        return fmean(s.brier_baseline for s in self.species)

    @property
    def species_beating_baseline(self) -> int:
        return sum(s.brier_model < s.brier_baseline for s in self.species)

    @property
    def species_helped_by_weather(self) -> int:
        return sum(s.brier_model < s.brier_without_weather for s in self.species)


def leave_one_year_out(counts: Sequence[CountYear]) -> list[HeldOutYear]:
    """Predicts each year with inputs and a count before it, fitted to every other year.

    Each year is predicted twice: by the model, and by the same model without weather.
    """
    held_out = []
    for count, inputs, others in _folds(counts):
        model = Model(others)
        without_weather = Model(others, use_weather=False)
        held_out.append(
            HeldOutYear(
                count,
                model.predict(inputs),
                without_weather.predict(inputs),
                model.history(count.year),
            )
        )
    return held_out


def has_enough_values(counts: Sequence[CountYear], candidate: str) -> bool:
    """Whether at least `MIN_CANDIDATE_SHARE` of the counts with inputs have the candidate."""
    with_inputs = [c for c in counts if c.inputs is not None]
    having = sum(candidate in c.candidates for c in with_inputs)
    return bool(with_inputs) and having >= MIN_CANDIDATE_SHARE * len(with_inputs)


def add_candidate(
    held_out: Sequence[HeldOutYear],
    counts: Sequence[CountYear],
    candidate: str,
    weather_species: Collection[str],
    without_weather_species: Collection[str],
) -> list[HeldOutYear]:
    """Adds each held-out year's chances from the candidate added to the weather version, for
    `weather_species`, and to the version without weather, for `without_weather_species`. A
    year without the candidate's value keeps each version's chance, as a forecast without one
    would.

    @param held_out: `leave_one_year_out(counts)`.
    """
    with_candidate = []
    for year, (count, inputs, others) in zip(held_out, _folds(counts), strict=True):
        versions = (
            (True, weather_species, year.prediction),
            (False, without_weather_species, year.without_weather),
        )
        chances: dict[str, float] = {}
        for use_weather, species, without_candidate in versions:
            if not species:
                continue
            prediction = without_candidate
            if candidate in count.candidates:
                model = Model(others, use_weather=use_weather, candidate=candidate, species=species)
                prediction = model.predict(inputs, count.candidates)
            # A species can fall under the model's thresholds without the held-out year, so
            # it takes its found rate, or 0 when the other years never found it.
            chances |= {s: prediction.chances.get(s, 0.0) for s in species}
        with_candidate.append(
            replace(year, with_candidates={**year.with_candidates, candidate: chances})
        )
    return with_candidate


def score(held_out: Sequence[HeldOutYear], species: Sequence[str]) -> Validation:
    """Scores the model against the same model without weather and against the baseline.

    The baseline predicts the mean species total, and each species' found rate, over the
    counts before.

    @param species: the species whose Brier scores are reported.
    """
    return Validation(
        years_scored=len(held_out),
        total_mae_model=fmean(abs(h.prediction.expected_total - h.actual_total) for h in held_out),
        total_mae_without_weather=fmean(
            abs(h.without_weather.expected_total - h.actual_total) for h in held_out
        ),
        total_mae_baseline=fmean(abs(h.baseline_total - h.actual_total) for h in held_out),
        total_interval_coverage=fmean(
            h.prediction.total_low <= h.actual_total <= h.prediction.total_high for h in held_out
        ),
        species=tuple(
            SpeciesScore(
                s,
                brier_model=brier(held_out, s, HeldOutYear.chance),
                brier_without_weather=brier(held_out, s, HeldOutYear.chance_without_weather),
                brier_baseline=brier(held_out, s, HeldOutYear.baseline_rate),
            )
            for s in species
        ),
    )


def brier(
    held_out: Sequence[HeldOutYear], species: str, chance: Callable[[HeldOutYear, str], float]
) -> float:
    return fmean((chance(h, species) - (species in h.count.found)) ** 2 for h in held_out)


def _folds(counts: Sequence[CountYear]) -> Iterator[tuple[CountYear, Inputs, list[CountYear]]]:
    """Each count with inputs and a count before it, its inputs, and every other count."""
    ordered = sorted(counts, key=lambda c: c.year)
    for i, count in enumerate(ordered[1:], start=1):
        if count.inputs is not None:
            yield count, count.inputs, ordered[:i] + ordered[i + 1 :]
