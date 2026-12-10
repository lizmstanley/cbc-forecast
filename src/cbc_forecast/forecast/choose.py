from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from statistics import fmean, quantiles

from cbc_forecast.model.fit import Prediction
from cbc_forecast.model.permutation import WEATHER, MeasureTest
from cbc_forecast.model.validate import HeldOutYear


class ChanceSource(StrEnum):
    WEATHER = "weather"
    WITHOUT_WEATHER = "without_weather"
    FOUND_RATE = "found_rate"
    POOLED = "pooled"


@dataclass(frozen=True)
class Selection:
    """Which chance each species takes: the weather model's where weather passed its group's
    permutation test, else the model without weather's. Species the model does not fit keep
    their found rate, which both models share.

    @param added: the candidate measure added to the species' version, for species whose group
        passed that measure's test.
    """

    helped: frozenset[str]
    modeled: frozenset[str]
    added: Mapping[str, str] = field(default_factory=dict)

    def source(self, species: str) -> ChanceSource:
        if species in self.helped:
            return ChanceSource.WEATHER
        if species in self.modeled:
            return ChanceSource.WITHOUT_WEATHER
        return ChanceSource.FOUND_RATE

    def added_input(
        self, species: str, with_candidates: Mapping[str, Mapping[str, float]]
    ) -> str | None:
        """The species' added candidate, when `with_candidates` has its chance."""
        candidate = self.added.get(species)
        if candidate is None or species not in with_candidates.get(candidate, {}):
            return None
        return candidate

    def chance(
        self,
        weather: Mapping[str, float],
        without_weather: Mapping[str, float],
        species: str,
        with_candidates: Mapping[str, Mapping[str, float]] | None = None,
    ) -> float:
        """@param weather: the weather version's chances by species; `without_weather` the same.
        @param with_candidates: chances by candidate, then species; a species whose added
            candidate is missing takes its version's chance without it.
        """
        candidates = with_candidates or {}
        added = self.added_input(species, candidates)
        if added is not None:
            return candidates[added][species]
        if species in self.helped:
            return weather[species]
        return without_weather[species]

    def total(
        self,
        weather: Prediction,
        without_weather: Prediction,
        with_candidates: Mapping[str, Mapping[str, float]] | None = None,
    ) -> float:
        return sum(
            self.chance(weather.chances, without_weather.chances, s, with_candidates)
            for s in weather.chances
        )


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


def select(
    tests: Sequence[MeasureTest], groups: Mapping[str, str], modeled: Collection[str]
) -> Selection:
    """Gives the weather version to each species whose group passed the weather test, and adds
    to each the candidate or weather detail with the lowest change in squared error among those
    its group passed, ties going to the first name. A weather detail was tested against the
    version without weather, so it isn't added to a group that takes weather.

    @param tests: the tests for the modeled species, on chances or on numbers.
    """
    passed = [t for t in tests if t.passes]
    weather = {t.group for t in passed if t.measure == WEATHER}
    best: dict[str, str] = {}
    for t in sorted(passed, key=lambda t: (t.change, t.measure)):
        if t.measure == WEATHER or (t.is_weather_detail and t.group in weather):
            continue
        best.setdefault(t.group, t.measure)
    helped = {s for s in modeled if groups[s] in weather}
    added = {s: best[groups[s]] for s in sorted(modeled) if groups[s] in best}
    return Selection(frozenset(helped), frozenset(modeled), added)


def check_total(held_out: Sequence[HeldOutYear], selection: Selection) -> TotalCheck:
    """Weather and added candidates are picked on these same years, so the errors run slightly
    small."""
    predicted = [
        selection.total(h.prediction, h.without_weather, h.with_candidates) for h in held_out
    ]
    errors = [h.actual_total - p for h, p in zip(held_out, predicted, strict=True)]
    deciles = quantiles(errors, n=10, method="inclusive")
    return TotalCheck(
        years=len(held_out),
        error_low=deciles[0],
        error_high=deciles[-1],
        mae=fmean(abs(e) for e in errors),
        mae_history=fmean(abs(h.baseline_total - h.actual_total) for h in held_out),
    )
