import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from cbc_forecast.forecast.choose import ChanceSource, Selection, select
from cbc_forecast.model.candidates import Candidate
from cbc_forecast.model.data import CountYear, Inputs
from cbc_forecast.model.numbers import (
    NumberModel,
    NumberTests,
    NumberVersion,
    error_range,
    group_total_tests,
    number_species,
    number_tests,
)
from cbc_forecast.model.permutation import MeasureTest


@dataclass(frozen=True)
class NumberForecast:
    """A species' typical number seen on count day and its 80% range.

    @param typical: exp of the predicted log(number + 1), minus 1: a typical count rather than
        a mean, which a few big flocks would drag up.
    @param source: the version it came from, weather or without weather.
    @param added_input: the candidate measure added to that version, when its value was
        available.
    """

    typical: float
    low: float
    high: float
    source: ChanceSource
    added_input: str | None = None


@dataclass(frozen=True)
class NumberModels:
    """Both number model versions fitted to every count, each added candidate's versions, and
    how the permutation tests say to combine them.

    @param error_low: by species, the 10th percentile of its selected version's held-out errors
        on log(number + 1).
    @param error_high: the 90th percentile.
    @param group_totals: each group total's tests.
    """

    weather: NumberModel
    without_weather: NumberModel
    with_candidates: Mapping[str, tuple[NumberModel, ...]]
    selection: Selection
    held_out: NumberTests
    error_low: Mapping[str, float]
    error_high: Mapping[str, float]
    group_totals: tuple[MeasureTest, ...]


def fit_numbers(
    counts: Sequence[CountYear],
    candidates: Sequence[Candidate],
    groups: Mapping[str, str],
    details: Sequence[Candidate] = (),
) -> NumberModels:
    """Tests weather, each candidate, and each weather detail on numbers by species group, picks
    each species' version the way the chances are picked, and fits the picked versions to every
    count.

    @param candidates: candidate measures with enough values to test.
    @param details: weather details with enough values to test.
    @throws UngroupedSpeciesError: a species has no group.
    """
    species = number_species(counts)
    held_out = number_tests(counts, species, groups, candidates, details)
    selection = select(held_out.tests, groups, species)
    low, high = error_range(held_out.actual - held_out.selected(selection.added))
    models: dict[str, tuple[NumberModel, ...]] = {}
    for candidate in sorted(set(selection.added.values())):
        names = {s for s, c in selection.added.items() if c == candidate}
        versions = ((True, names & selection.helped), (False, names - selection.helped))
        models[candidate] = tuple(
            NumberModel(counts, sorted(names), use_weather=use_weather, candidate=candidate)
            for use_weather, names in versions
            if names
        )
    return NumberModels(
        NumberModel(counts, species),
        NumberModel(counts, species, use_weather=False),
        models,
        selection,
        held_out,
        dict(zip(species, (float(v) for v in low), strict=True)),
        dict(zip(species, (float(v) for v in high), strict=True)),
        group_total_tests(counts, groups, candidates),
    )


@dataclass(frozen=True)
class StoredNumbers:
    """The number models' values the forecast needs, without the counts.

    @param recent: each species' mean log(number + 1) over the counts before the year.
    """

    weather: NumberVersion
    without_weather: NumberVersion
    with_candidates: Mapping[str, tuple[NumberVersion, ...]]
    selection: Selection
    error_low: Mapping[str, float]
    error_high: Mapping[str, float]
    recent: Mapping[str, float]

    @classmethod
    def of(cls, models: NumberModels, count_year: int) -> StoredNumbers:
        """@throws NoHistoryError: no count is before the year."""
        return cls(
            models.weather.version(),
            models.without_weather.version(),
            {
                name: tuple(m.version() for m in versions)
                for name, versions in models.with_candidates.items()
            },
            models.selection,
            models.error_low,
            models.error_high,
            models.weather.recent_log_numbers(count_year),
        )


def forecast_numbers(
    models: StoredNumbers, inputs: Inputs, candidate_values: Mapping[str, float]
) -> dict[str, NumberForecast]:
    """Each number-modeled species' forecast.

    @param candidate_values: each candidate's latest value before the count, by name; a species
        whose added candidate has none takes its version's number without it.
    """
    recent = models.recent
    weather = models.weather.predict(inputs, recent)
    without_weather = models.without_weather.predict(inputs, recent)
    with_candidates = {
        name: {
            s: v
            for model in versions
            for s, v in model.predict(inputs, recent, candidate_values).items()
        }
        for name, versions in models.with_candidates.items()
        if name in candidate_values
    }
    selection = models.selection
    forecasts = {}
    for s in models.weather.species:
        added = selection.added_input(s, with_candidates)
        source = selection.source(s)
        log = weather[s] if source is ChanceSource.WEATHER else without_weather[s]
        if added is not None:
            log = with_candidates[added][s]
        forecasts[s] = NumberForecast(
            typical_number(log),
            typical_number(log + models.error_low[s]),
            typical_number(log + models.error_high[s]),
            source,
            added,
        )
    return forecasts


def pooled_number(log: float, low: float, high: float) -> NumberForecast:
    """@param log: the pooled fit's log(number + 1), with its 80% range from `low` to `high`."""
    return NumberForecast(
        typical_number(log), typical_number(low), typical_number(high), ChanceSource.POOLED
    )


def typical_number(log: float) -> float:
    """The typical number from a predicted log(number + 1)."""
    return max(0.0, math.expm1(log))
