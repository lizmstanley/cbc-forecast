from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import fmean

from cbc_forecast.model.data import CountYear
from cbc_forecast.model.fit import Model, Prediction, recent_found_rate


@dataclass(frozen=True)
class HeldOutYear:
    """One year's prediction from a model fitted without it, and the counts before it."""

    count: CountYear
    prediction: Prediction
    without_weather: Prediction
    prior: tuple[CountYear, ...]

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
    ordered = sorted(counts, key=lambda c: c.year)
    held_out = []
    for i, count in enumerate(ordered[1:], start=1):
        if count.inputs is None:
            continue
        others = ordered[:i] + ordered[i + 1 :]
        model = Model(others)
        without_weather = Model(others, use_weather=False)
        held_out.append(
            HeldOutYear(
                count,
                model.predict(count.inputs),
                without_weather.predict(count.inputs),
                model.history(count.year),
            )
        )
    return held_out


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
                brier_model=_brier(held_out, s, HeldOutYear.chance),
                brier_without_weather=_brier(held_out, s, HeldOutYear.chance_without_weather),
                brier_baseline=_brier(held_out, s, HeldOutYear.baseline_rate),
            )
            for s in species
        ),
    )


def _brier(
    held_out: Sequence[HeldOutYear], species: str, chance: Callable[[HeldOutYear, str], float]
) -> float:
    return fmean((chance(h, species) - (species in h.count.found)) ** 2 for h in held_out)
