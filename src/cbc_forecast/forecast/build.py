from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime
from statistics import fmean

from cbc_forecast.cbc_results.pages import MouStatus
from cbc_forecast.forecast.choose import ChanceSource, Selection, TotalCheck, check_total, select
from cbc_forecast.forecast.count_day import CountDayWeather, Observed, count_year
from cbc_forecast.forecast.data import Circle
from cbc_forecast.forecast.discussion import FoundHistory, PastCounts, discuss_weather, note
from cbc_forecast.forecast.ebird import Sighting, match
from cbc_forecast.forecast.model_file import (
    AddedCandidate,
    Counters,
    ForecastModel,
    StoredChances,
)
from cbc_forecast.forecast.numbers import (
    NumberModels,
    StoredNumbers,
    fit_numbers,
    forecast_numbers,
    pooled_numbers,
)
from cbc_forecast.forecast.outlook import IrruptionOutlook
from cbc_forecast.forecast.report import AddedInput, Forecast, PooledInputs
from cbc_forecast.forecast.species import SpeciesForecast
from cbc_forecast.forecast.turnout import EXTRA_COUNTERS, Turnout
from cbc_forecast.model.candidates import Candidate
from cbc_forecast.model.data import CountYear, Inputs
from cbc_forecast.model.fit import Model, candidate_ranges, limited
from cbc_forecast.model.permutation import WEATHER, MeasureTest, measure_tests
from cbc_forecast.model.validate import (
    HeldOutYear,
    Validation,
    add_candidate,
    has_enough_values,
    leave_one_year_out,
    score,
)
from cbc_forecast.rivers.load import LatestDischarge


@dataclass(frozen=True)
class Models:
    """Both model versions fitted to every count, each added candidate's versions, and how
    the permutation tests say to combine them.

    @param with_candidates: per added candidate, its versions fitted for the species it was
        added to.
    @param before_candidates: the selection with no candidate added.
    @param tests: weather's, each tested candidate's, and each tested weather detail's test, by
        species group.
    @param tested: the candidates with enough values to test, in the order given.
    @param untested: the candidates without.
    @param numbers: the number models, tested and picked the same way.
    @param tested_details: the weather details with enough values to test, in the order given.
    """

    weather: Model
    without_weather: Model
    with_candidates: Mapping[str, tuple[Model, ...]]
    selection: Selection
    total_check: TotalCheck
    held_out: Sequence[HeldOutYear]
    validation: Validation
    before_candidates: Selection
    tests: tuple[MeasureTest, ...]
    tested: tuple[Candidate, ...]
    untested: tuple[Candidate, ...]
    numbers: NumberModels
    tested_details: tuple[Candidate, ...]


@dataclass(frozen=True)
class Participants:
    count: int
    is_set_by_user: bool


def fit_models(
    counts: Sequence[CountYear],
    candidates: Sequence[Candidate],
    groups: Mapping[str, str],
    details: Sequence[Candidate] = (),
) -> Models:
    """Fits both versions and runs leave-one-year-out validation, then tests weather, each
    candidate, and each weather detail by species group against shuffles of its values. Takes
    about an hour on Bloomington's counts.

    @param groups: species group by species.
    @param details: weather details, each tested alone against the version without weather.
    @throws UngroupedSpeciesError: a modeled species has no group.
    """
    weather = Model(counts)
    held_out = leave_one_year_out(counts)
    validation = score(held_out, weather.modeled)
    tested = tuple(c for c in candidates if has_enough_values(counts, c.name))
    tested_details = tuple(c for c in details if has_enough_values(counts, c.name))
    tests = measure_tests(counts, weather.modeled, groups, tested, tested_details)
    before = select([t for t in tests if t.measure == WEATHER], groups, weather.modeled)
    selection = select(tests, groups, weather.modeled)
    for name in sorted(set(selection.added.values())):
        species = {s for s, c in selection.added.items() if c == name}
        held_out = add_candidate(
            held_out, counts, name, species & selection.helped, species - selection.helped
        )
    return Models(
        weather,
        Model(counts, use_weather=False),
        _candidate_models(counts, selection),
        selection,
        check_total(held_out, selection),
        held_out,
        validation,
        before,
        tests,
        tested,
        tuple(c for c in candidates if c not in tested),
        fit_numbers(counts, tested, groups, tested_details),
        tested_details,
    )


def _candidate_models(
    counts: Sequence[CountYear], selection: Selection
) -> dict[str, tuple[Model, ...]]:
    models: dict[str, tuple[Model, ...]] = {}
    for candidate in sorted(set(selection.added.values())):
        species = {s for s, c in selection.added.items() if c == candidate}
        versions = ((True, species & selection.helped), (False, species - selection.helped))
        models[candidate] = tuple(
            Model(counts, use_weather=use_weather, candidate=candidate, species=names)
            for use_weather, names in versions
            if names
        )
    return models


@dataclass(frozen=True)
class CountRecords:
    """What the stored model takes from the circle's count records besides the fitted counts.

    @param last_count_year: the circle's latest count.
    @param found: species found by count year, for every count of the circle.
    @param recent_participants: the mean counters of the last 5 counts before the year, rounded;
        None when none has counters.
    @param past_discharges: each gauge's discharge on count days before the year, by site.
    @param mou_statuses: each species' latest MOU mark before the year; empty when the circle's
        results have none.
    @param recent_effort: each effort measure's mean over the last 5 counts before the year
        with a value, by name.
    """

    last_count_year: int
    found: Mapping[int, frozenset[str]]
    recent_participants: int | None
    past_discharges: Mapping[str, tuple[float, ...]]
    mou_statuses: Mapping[str, MouStatus]
    recent_effort: Mapping[str, float]


def store_models(
    models: Models,
    counts: Sequence[CountYear],
    groups: Mapping[str, str],
    records: CountRecords,
    count_year: int,
) -> ForecastModel:
    """The fitted models and the past counts before the year, reduced to derived values.

    @param counts: the counts the models were fitted to, in year order.
    @param groups: species group by species, as `species_groups.csv` gives it.
    @throws NoHistoryError: no fitted count is before the year.
    """
    past = [c for c in counts if c.year < count_year]
    counters = [c.inputs.participants for c in past if c.inputs is not None]
    numbers = models.numbers
    return ForecastModel(
        for_year=count_year,
        last_count_year=records.last_count_year,
        chances=StoredChances(
            models.weather.version(),
            models.without_weather.version(),
            {
                name: tuple(m.version() for m in versions)
                for name, versions in models.with_candidates.items()
            },
            models.selection,
            models.total_check,
            models.weather.recent_found_rates(count_year),
        ),
        numbers=StoredNumbers.of(numbers, count_year),
        group_totals=numbers.group_totals,
        labels={
            c.name: c.label for c in (*models.tested, *models.untested, *models.tested_details)
        },
        added=tuple(
            AddedCandidate(
                c,
                sum(name == c.name for name in models.selection.added.values()),
                sum(name == c.name for name in numbers.selection.added.values()),
            )
            for c in (*models.tested, *models.tested_details)
            if c.name in models.with_candidates or c.name in numbers.with_candidates
        ),
        history_average=fmean(len(c.found) for c in models.weather.history(count_year)),
        counters=Counters(
            len(counters),
            min(counters),
            max(counters),
            fmean(counters),
            records.recent_participants,
        ),
        past=PastCounts.of(past, models.selection.modeled, groups),
        found=FoundHistory.of({y: f for y, f in records.found.items() if y < count_year}),
        past_discharges=records.past_discharges,
        mou_statuses=records.mou_statuses,
        recent_effort=records.recent_effort,
        candidate_ranges=candidate_ranges(
            sorted({*models.with_candidates, *numbers.with_candidates}),
            [c for c in counts[1:] if c.inputs is not None],
        ),
    )


def build_forecast(
    model: ForecastModel,
    groups: Mapping[str, str],
    circle: Circle,
    count_date: date,
    generated_at: datetime,
    lead_days: int,
    weather: CountDayWeather,
    observed: Observed,
    participants: Participants,
    inside_circle: Sequence[Sighting] | None,
    outlook: IrruptionOutlook | None,
    rivers: Sequence[LatestDischarge],
    candidate_values: Mapping[str, float],
    pooled: PooledInputs | None = None,
) -> Forecast:
    """@param lead_days: days from the run's local day to the count.
    @param groups: species group by species, as `species_groups.csv` gives it.
    @param inside_circle: eBird sightings inside the circle; None without an eBird key.
    @param outlook: the season's irruption outlook; None when the season has none.
    @param rivers: each gauge's latest discharge in the count's window.
    @param candidate_values: each candidate's latest value before the count, by name; a
        species whose added candidate has none takes its version's chance without it.
    @param pooled: the pooled fit's stand-ins, given only when the model has a pooled fit.
    """
    year = count_year(count_date)
    inputs = Inputs(
        low_f=weather.low_f,
        high_f=weather.high_f,
        mean_wind_mph=weather.mean_wind_mph,
        precip_in=weather.precip_in,
        snow_depth_in=weather.snow_depth_in,
        freezing_degree_days=weather.freezing_degree_days,
        participants=participants.count,
        count_year=year,
    )
    pooled_weather = None if pooled is None else {**pooled.weather, **pooled.water_ice}
    species = forecast_species(model, inputs, candidate_values, pooled_weather)
    pushes = (
        {}
        if model.pooled is None or pooled_weather is None
        else model.pooled.weather_pushes(pooled_weather, inputs.participants, inputs.count_year)
    )
    expected_total = sum(s.chance for s in species)
    sightings = (
        None if inside_circle is None else match(inside_circle, [s.species for s in species])
    )
    return Forecast(
        circle_name=circle.name,
        count_sources=circle.count_sources,
        audubon_accessed_on=circle.audubon_accessed_on,
        count_date=count_date,
        generated_at=generated_at,
        lead_days=lead_days,
        weather=weather,
        snow_depth_observed_in=observed.snow_depth_in,
        snow_depth_observed_on=observed.snow_depth_on,
        count_year=year,
        species=species,
        mou_statuses=model.mou_statuses,
        added_inputs=tuple(
            AddedInput(
                a.candidate,
                candidate_values.get(a.candidate.name),
                a.chance_species,
                a.number_species,
            )
            for a in model.added
        ),
        expected_total=expected_total,
        total_check=model.chances.total_check
        if model.pooled is None or pooled is None
        else model.pooled.total,
        turnout=turnout(model, inputs, candidate_values, species, participants, pooled_weather),
        history_average=model.history_average,
        sightings=sightings,
        discussion=discuss_weather(
            inputs, model.past, species, groups, rivers, model.group_totals, model.labels
        ),
        outlook=outlook,
        worth_noting=note(
            species, sightings, model.found, expected_total, outlook, model.mou_statuses
        ),
        pooled=pooled,
        weather_pushes=pushes,
    )


def forecast_species(
    model: ForecastModel,
    inputs: Inputs,
    candidate_values: Mapping[str, float],
    pooled_weather: Mapping[str, float] | None = None,
) -> list[SpeciesForecast]:
    """Each species' chance and number, highest chance first. With the model's pooled fit, each
    species it fits takes the pooled chance or number in place of its version's.

    @param candidate_values: each candidate's latest value before the count, by name; a
        species whose added candidate has none takes its version's chance without it. A value
        outside the candidate's fitted range takes the nearer end.
    @param pooled_weather: the pooled fit's weather stand-ins; None leaves the pooled fit out.
    """
    candidate_values = limited(candidate_values, model.candidate_ranges)
    chances = model.chances
    recent = chances.recent
    with_weather = chances.weather.predict(inputs, recent)
    without_weather = chances.without_weather.predict(inputs, recent)
    with_candidates = {
        name: {
            s: chance
            for version in versions
            for s, chance in version.predict(inputs, recent, candidate_values).items()
            if s in version.fits
        }
        for name, versions in chances.with_candidates.items()
        if name in candidate_values
    }
    selection = chances.selection
    numbers = forecast_numbers(model.numbers, inputs, candidate_values)
    pooled_chances: dict[str, float] = {}
    if model.pooled is not None and pooled_weather is not None:
        pooled_chances, pooled_logs = model.pooled.predict(
            pooled_weather, inputs.participants, inputs.count_year
        )
        found_logs = model.pooled.when_found_numbers(
            pooled_weather, inputs.participants, inputs.count_year
        )
        numbers |= pooled_numbers(pooled_logs, found_logs)
    species = []
    for s in with_weather:
        if s in pooled_chances:
            chance = pooled_chances[s]
            species.append(
                SpeciesForecast(
                    s, chance, ChanceSource.POOLED, chance, without_weather[s], None, numbers.get(s)
                )
            )
            continue
        species.append(
            SpeciesForecast(
                s,
                selection.chance(with_weather, without_weather, s, with_candidates),
                selection.source(s),
                selection.chance(with_weather, without_weather, s),
                without_weather[s],
                selection.added_input(s, with_candidates),
                numbers.get(s),
            )
        )
    return sorted(species, key=lambda s: (-s.chance, s.species))


def turnout(
    model: ForecastModel,
    inputs: Inputs,
    candidate_values: Mapping[str, float],
    species: Sequence[SpeciesForecast],
    participants: Participants,
    pooled_weather: Mapping[str, float] | None = None,
) -> Turnout:
    """Predicts the forecast again with only the counters changed: 10 more, and the past
    counts' average.

    @param species: this year's forecast species.
    @param pooled_weather: as `forecast_species` takes it.
    """
    counters = model.counters
    more = forecast_species(
        model,
        replace(inputs, participants=inputs.participants + EXTRA_COUNTERS),
        candidate_values,
        pooled_weather,
    )
    at_average = forecast_species(
        model,
        replace(inputs, participants=round(counters.past_average)),
        candidate_values,
        pooled_weather,
    )
    return Turnout(
        counters=participants.count,
        counters_set=participants.is_set_by_user,
        past_counts=counters.past_counts,
        past_low=counters.past_low,
        past_high=counters.past_high,
        past_average=counters.past_average,
        extra_species=_total(more) - _total(species),
        extra_birds=_birds(more) - _birds(species),
        species_above_average_turnout=_total(species) - _total(at_average),
    )


def _total(species: Sequence[SpeciesForecast]) -> float:
    return sum(s.chance for s in species)


def _birds(species: Sequence[SpeciesForecast]) -> float:
    return sum(s.number.typical for s in species if s.number is not None)
