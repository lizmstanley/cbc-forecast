from collections.abc import Collection, Sequence
from dataclasses import dataclass
from enum import StrEnum
from statistics import fmean, quantiles

from cbc_forecast.model.fit import Prediction
from cbc_forecast.model.validate import HeldOutYear, Validation


class ChanceSource(StrEnum):
    WEATHER = "weather"
    WITHOUT_WEATHER = "without_weather"
    FOUND_RATE = "found_rate"


@dataclass(frozen=True)
class Selection:
    """Which chance each species takes: the weather model's where weather improved the
    species' held-out Brier score, else the model without weather's. Species the model does
    not fit keep their found rate, which both models share."""

    helped: frozenset[str]
    modeled: frozenset[str]

    def source(self, species: str) -> ChanceSource:
        if species in self.helped:
            return ChanceSource.WEATHER
        if species in self.modeled:
            return ChanceSource.WITHOUT_WEATHER
        return ChanceSource.FOUND_RATE

    def chance(self, weather: Prediction, without_weather: Prediction, species: str) -> float:
        if species in self.helped:
            return weather.chances[species]
        return without_weather.chances[species]

    def total(self, weather: Prediction, without_weather: Prediction) -> float:
        return sum(self.chance(weather, without_weather, s) for s in weather.chances)


@dataclass(frozen=True)
class TotalCheck:
    """How the selected chances' species total did on held-out years.

    `error_low` and `error_high` are the 10th and 90th percentiles of actual minus predicted.
    """

    years: int
    error_low: float
    error_high: float
    mae: float
    mae_history: float


def select(validation: Validation, modeled: Collection[str]) -> Selection:
    helped = {s.species for s in validation.species if s.brier_model < s.brier_without_weather}
    return Selection(frozenset(helped), frozenset(modeled))


def check_total(held_out: Sequence[HeldOutYear], selection: Selection) -> TotalCheck:
    """The weather-helped species are picked on these same years, so the errors run slightly
    small."""
    predicted = [selection.total(h.prediction, h.without_weather) for h in held_out]
    errors = [h.actual_total - p for h, p in zip(held_out, predicted, strict=True)]
    deciles = quantiles(errors, n=10, method="inclusive")
    return TotalCheck(
        years=len(held_out),
        error_low=deciles[0],
        error_high=deciles[-1],
        mae=fmean(abs(e) for e in errors),
        mae_history=fmean(abs(h.baseline_total - h.actual_total) for h in held_out),
    )
