from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from statistics import fmean, quantiles

from cbc_forecast.model.fit import Prediction
from cbc_forecast.model.validate import HeldOutYear, Validation, brier


class ChanceSource(StrEnum):
    WEATHER = "weather"
    WITHOUT_WEATHER = "without_weather"
    FOUND_RATE = "found_rate"


@dataclass(frozen=True)
class Selection:
    """Which chance each species takes: the weather model's where weather improved the
    species' held-out Brier score, else the model without weather's. Species the model does
    not fit keep their found rate, which both models share.

    @param added: the candidate measure added to the species' version, for species where one
        improved its held-out Brier score further.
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
        weather: Prediction,
        without_weather: Prediction,
        species: str,
        with_candidates: Mapping[str, Mapping[str, float]] | None = None,
    ) -> float:
        """@param with_candidates: chances by candidate, then species; a species whose added
        candidate is missing takes its version's chance without it."""
        candidates = with_candidates or {}
        added = self.added_input(species, candidates)
        if added is not None:
            return candidates[added][species]
        if species in self.helped:
            return weather.chances[species]
        return without_weather.chances[species]

    def total(
        self,
        weather: Prediction,
        without_weather: Prediction,
        with_candidates: Mapping[str, Mapping[str, float]] | None = None,
    ) -> float:
        return sum(
            self.chance(weather, without_weather, s, with_candidates) for s in weather.chances
        )


@dataclass(frozen=True)
class CandidateScore:
    """A modeled species' held-out Brier score in its selected version, and with a candidate
    measure added to that version."""

    species: str
    candidate: str
    uses_weather: bool
    brier_before: float
    brier_with: float

    @property
    def improves(self) -> bool:
        return self.brier_with < self.brier_before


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
    validation: Validation,
    modeled: Collection[str],
    candidate_scores: Sequence[CandidateScore] = (),
) -> Selection:
    """Adds to a species the candidate with its lowest Brier score among those that improve
    it, ties going to the first name."""
    helped = {s.species for s in validation.species if s.brier_model < s.brier_without_weather}
    best: dict[str, CandidateScore] = {}
    for s in sorted(candidate_scores, key=lambda s: (s.brier_with, s.candidate)):
        if s.improves:
            best.setdefault(s.species, s)
    added = {species: score.candidate for species, score in sorted(best.items())}
    return Selection(frozenset(helped), frozenset(modeled), added)


def score_candidate(
    held_out: Sequence[HeldOutYear], validation: Validation, selection: Selection, candidate: str
) -> tuple[CandidateScore, ...]:
    """Scores each modeled species with the candidate against its selected version.

    @param held_out: years carrying the candidate's chances for every modeled species.
    """
    return tuple(
        CandidateScore(
            s.species,
            candidate,
            uses_weather=s.species in selection.helped,
            brier_before=(
                s.brier_model if s.species in selection.helped else s.brier_without_weather
            ),
            brier_with=brier(
                held_out, s.species, lambda h, name: h.with_candidates[candidate][name]
            ),
        )
        for s in validation.species
    )


def check_total(held_out: Sequence[HeldOutYear], selection: Selection) -> TotalCheck:
    """The weather-helped species and added candidates are picked on these same years, so the
    errors run slightly small."""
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
