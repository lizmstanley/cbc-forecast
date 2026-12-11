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
    found_errors,
    found_held_out,
    group_total_tests,
    number_species,
    number_tests,
)
from cbc_forecast.model.permutation import Array, MeasureTest


@dataclass(frozen=True)
class WhenFound:
    """A species' typical number on a count that finds it, and its 80% range. Each is at least
    1, since a count that finds a species sees at least 1."""

    typical: float
    low: float
    high: float


@dataclass(frozen=True)
class NumberForecast:
    """A species' typical number seen on count day and its 80% range.

    @param typical: exp of the predicted log(number + 1), minus 1: a typical count rather than
        a mean, which a few big flocks would drag up. Counts that miss the species count as 0.
    @param source: the version it came from, weather or without weather.
    @param added_input: the candidate measure added to that version, when its value was
        available.
    @param when_found: the number on a count that finds the species; None from a model file
        fitted before it was kept.
    """

    typical: float
    low: float
    high: float
    source: ChanceSource
    added_input: str | None = None
    when_found: WhenFound | None = None


@dataclass(frozen=True)
class FoundModels:
    """The number model versions fitted only to the counts that found each species, picked as
    the number models are.

    @param held_out: each held-out year's log(number + 1) from the picked versions, by fold,
        then species, as `NumberTests` holds them.
    @param error_low: by species, the 10th percentile of its held-out errors on the years that
        found it.
    @param error_high: the 90th percentile.
    @param error_low_without_added: the 10th percentile for the picked version without its added
        measure, which a pooled species takes.
    @param error_high_without_added: its 90th percentile.
    """

    weather: NumberModel
    without_weather: NumberModel
    with_candidates: Mapping[str, tuple[NumberModel, ...]]
    held_out: Array
    error_low: Mapping[str, float]
    error_high: Mapping[str, float]
    error_low_without_added: Mapping[str, float]
    error_high_without_added: Mapping[str, float]


@dataclass(frozen=True)
class NumberModels:
    """Both number model versions fitted to every count, each added candidate's versions, and
    how the permutation tests say to combine them.

    @param error_low: by species, the 10th percentile of its selected version's held-out errors
        on log(number + 1).
    @param error_high: the 90th percentile.
    @param group_totals: each group total's tests.
    @param when_found: the same versions fitted to the counts that found each species.
    """

    weather: NumberModel
    without_weather: NumberModel
    with_candidates: Mapping[str, tuple[NumberModel, ...]]
    selection: Selection
    held_out: NumberTests
    error_low: Mapping[str, float]
    error_high: Mapping[str, float]
    group_totals: tuple[MeasureTest, ...]
    when_found: FoundModels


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
    found = found_held_out(counts, species, selection.helped, selection.added)
    found_low, found_high = error_range(found_errors(held_out.actual, found))
    without_added = found_held_out(counts, species, selection.helped, {})
    plain_low, plain_high = error_range(found_errors(held_out.actual, without_added))
    return NumberModels(
        NumberModel(counts, species),
        NumberModel(counts, species, use_weather=False),
        _candidate_models(counts, selection, found_only=False),
        selection,
        held_out,
        _by_species(species, low),
        _by_species(species, high),
        group_total_tests(counts, groups, candidates),
        FoundModels(
            NumberModel(counts, species, found_only=True),
            NumberModel(counts, species, use_weather=False, found_only=True),
            _candidate_models(counts, selection, found_only=True),
            found,
            _by_species(species, found_low),
            _by_species(species, found_high),
            _by_species(species, plain_low),
            _by_species(species, plain_high),
        ),
    )


def _candidate_models(
    counts: Sequence[CountYear], selection: Selection, *, found_only: bool
) -> dict[str, tuple[NumberModel, ...]]:
    models: dict[str, tuple[NumberModel, ...]] = {}
    for candidate in sorted(set(selection.added.values())):
        names = {s for s, c in selection.added.items() if c == candidate}
        versions = ((True, names & selection.helped), (False, names - selection.helped))
        models[candidate] = tuple(
            NumberModel(
                counts,
                sorted(names),
                use_weather=use_weather,
                candidate=candidate,
                found_only=found_only,
            )
            for use_weather, names in versions
            if names
        )
    return models


def _by_species(species: Sequence[str], values: Array) -> dict[str, float]:
    return dict(zip(species, (float(v) for v in values), strict=True))


@dataclass(frozen=True)
class StoredWhenFound:
    """The found-only number model versions' values the forecast needs, and their error
    percentiles, as `FoundModels` has them."""

    weather: NumberVersion
    without_weather: NumberVersion
    with_candidates: Mapping[str, tuple[NumberVersion, ...]]
    error_low: Mapping[str, float]
    error_high: Mapping[str, float]
    error_low_without_added: Mapping[str, float]
    error_high_without_added: Mapping[str, float]

    @classmethod
    def of(cls, models: FoundModels) -> StoredWhenFound:
        return cls(
            models.weather.version(),
            models.without_weather.version(),
            _versions(models.with_candidates),
            models.error_low,
            models.error_high,
            models.error_low_without_added,
            models.error_high_without_added,
        )


def _versions(
    models: Mapping[str, tuple[NumberModel, ...]],
) -> dict[str, tuple[NumberVersion, ...]]:
    return {name: tuple(m.version() for m in versions) for name, versions in models.items()}


@dataclass(frozen=True)
class StoredNumbers:
    """The number models' values the forecast needs, without the counts.

    @param recent: each species' mean log(number + 1) over the counts before the year.
    @param when_found: None in a model file fitted before it was kept.
    """

    weather: NumberVersion
    without_weather: NumberVersion
    with_candidates: Mapping[str, tuple[NumberVersion, ...]]
    selection: Selection
    error_low: Mapping[str, float]
    error_high: Mapping[str, float]
    recent: Mapping[str, float]
    when_found: StoredWhenFound | None

    @classmethod
    def of(cls, models: NumberModels, count_year: int) -> StoredNumbers:
        """@throws NoHistoryError: no count is before the year."""
        return cls(
            models.weather.version(),
            models.without_weather.version(),
            _versions(models.with_candidates),
            models.selection,
            models.error_low,
            models.error_high,
            models.weather.recent_log_numbers(count_year),
            StoredWhenFound.of(models.when_found),
        )


def forecast_numbers(
    models: StoredNumbers, inputs: Inputs, candidate_values: Mapping[str, float]
) -> dict[str, NumberForecast]:
    """Each number-modeled species' forecast.

    @param candidate_values: each candidate's latest value before the count, by name; a species
        whose added candidate has none takes its version's number without it.
    """
    selection = models.selection
    picked = _picked(models, models, inputs, candidate_values)
    stored = models.when_found
    found = {} if stored is None else _picked(models, stored, inputs, candidate_values)
    forecasts = {}
    for s, (log, added) in picked.items():
        forecasts[s] = NumberForecast(
            typical_number(log),
            typical_number(log + models.error_low[s]),
            typical_number(log + models.error_high[s]),
            selection.source(s),
            added,
            None
            if stored is None
            else when_found(
                found[s][0],
                found[s][0] + stored.error_low[s],
                found[s][0] + stored.error_high[s],
            ),
        )
    return forecasts


def _picked(
    models: StoredNumbers,
    versions: StoredNumbers | StoredWhenFound,
    inputs: Inputs,
    candidate_values: Mapping[str, float],
) -> dict[str, tuple[float, str | None]]:
    """Each species' log(number + 1) from its picked version of `versions`, and the measure
    added to it, if any."""
    recent = models.recent
    weather = versions.weather.predict(inputs, recent)
    without_weather = versions.without_weather.predict(inputs, recent)
    with_candidates = {
        name: {
            s: v
            for model in candidate_versions
            for s, v in model.predict(inputs, recent, candidate_values).items()
        }
        for name, candidate_versions in versions.with_candidates.items()
        if name in candidate_values
    }
    selection = models.selection
    picked = {}
    for s in models.weather.species:
        added = selection.added_input(s, with_candidates)
        log = weather[s] if selection.source(s) is ChanceSource.WEATHER else without_weather[s]
        picked[s] = (log if added is None else with_candidates[added][s], added)
    return picked


def pooled_numbers(
    models: StoredNumbers,
    inputs: Inputs,
    pooled: Mapping[str, tuple[float, float, float]],
) -> dict[str, NumberForecast]:
    """Each pooled species' number from the pooled fit, and its number when found from this
    circle's found-only versions without their added measure, as the pooled fit takes none.
    This circle's found-only fit scored better on its held-out counts that found a species
    than a pooled one.

    @param pooled: by species, the pooled fit's log(number + 1) and its 80% range.
    """
    found = _found_without_added(models, inputs)
    return {
        s: NumberForecast(
            typical_number(log),
            typical_number(low),
            typical_number(high),
            ChanceSource.POOLED,
            when_found=found.get(s),
        )
        for s, (log, low, high) in pooled.items()
    }


def _found_without_added(models: StoredNumbers, inputs: Inputs) -> dict[str, WhenFound]:
    stored = models.when_found
    if stored is None:
        return {}
    return {
        s: when_found(
            log,
            log + stored.error_low_without_added[s],
            log + stored.error_high_without_added[s],
        )
        for s, (log, _) in _picked(models, stored, inputs, {}).items()
    }


def typical_number(log: float) -> float:
    """The typical number from a predicted log(number + 1)."""
    return max(0.0, math.expm1(log))


def when_found(log: float, low: float, high: float) -> WhenFound:
    """The number on a count that finds the species, from a found-only log(number + 1) and its
    80% range."""
    return WhenFound(found_number(log), found_number(low), found_number(high))


def found_number(log: float) -> float:
    """The typical number on a count that finds the species, from a found-only
    log(number + 1)."""
    return max(1.0, math.expm1(log))
