from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime
from statistics import fmean

from cbc_forecast.cbc_results.pages import MouStatus
from cbc_forecast.forecast.choose import Selection, TotalCheck, check_total, select
from cbc_forecast.forecast.count_day import CountDayWeather, Observed, count_year
from cbc_forecast.forecast.data import Circle
from cbc_forecast.forecast.discussion import discuss_weather, note
from cbc_forecast.forecast.ebird import Sighting, match
from cbc_forecast.forecast.numbers import NumberModels, fit_numbers, forecast_numbers
from cbc_forecast.forecast.outlook import IrruptionOutlook
from cbc_forecast.forecast.report import AddedInput, Forecast
from cbc_forecast.forecast.species import SpeciesForecast
from cbc_forecast.forecast.turnout import EXTRA_COUNTERS, Turnout
from cbc_forecast.model.candidates import Candidate
from cbc_forecast.model.data import CountYear, Inputs
from cbc_forecast.model.fit import Model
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
    @param tests: weather's and each tested candidate's test, by species group.
    @param tested: the candidates with enough values to test, in the order given.
    @param untested: the candidates without.
    @param numbers: the number models, tested and picked the same way.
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


@dataclass(frozen=True)
class Participants:
    count: int
    is_set_by_user: bool


def fit_models(
    counts: Sequence[CountYear], candidates: Sequence[Candidate], groups: Mapping[str, str]
) -> Models:
    """Fits both versions and runs leave-one-year-out validation, then tests weather and each
    candidate by species group against shuffles of its values. Takes several minutes.

    @param groups: species group by species.
    @throws UngroupedSpeciesError: a modeled species has no group.
    """
    weather = Model(counts)
    held_out = leave_one_year_out(counts)
    validation = score(held_out, weather.modeled)
    tested = tuple(c for c in candidates if has_enough_values(counts, c.name))
    tests = measure_tests(counts, weather.modeled, groups, [c.name for c in tested])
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
        fit_numbers(counts, [c.name for c in tested], groups),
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


def build_forecast(
    models: Models,
    counts: Sequence[CountYear],
    found: Mapping[int, frozenset[str]],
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
    mou_statuses: Mapping[str, MouStatus],
) -> Forecast:
    """@param counts: the counts the models were fitted to, in year order.
    @param lead_days: days from the run's local day to the count.
    @param found: species found by count year, for every count of the circle.
    @param groups: species group by species, as `species_groups.csv` gives it.
    @param inside_circle: eBird sightings inside the circle; None without an eBird key.
    @param outlook: the season's irruption outlook; None when the season has none.
    @param rivers: each gauge's latest discharge in the count's window.
    @param candidate_values: each candidate's latest value before the count, by name; a
        species whose added candidate has none takes its version's chance without it.
    @param mou_statuses: each species' latest MOU mark before the count; empty when the
        circle's results have none.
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
    species = forecast_species(models, inputs, candidate_values)
    expected_total = sum(s.chance for s in species)
    past = [c for c in counts if c.year < year]
    sightings = (
        None if inside_circle is None else match(inside_circle, [s.species for s in species])
    )
    return Forecast(
        circle_name=circle.name,
        results_source=circle.results_source,
        count_date=count_date,
        generated_at=generated_at,
        lead_days=lead_days,
        weather=weather,
        snow_depth_observed_in=observed.snow_depth_in,
        snow_depth_observed_on=observed.snow_depth_on,
        count_year=year,
        species=species,
        mou_statuses=mou_statuses,
        added_inputs=tuple(
            AddedInput(
                c,
                candidate_values.get(c.name),
                sum(name == c.name for name in models.selection.added.values()),
                sum(name == c.name for name in models.numbers.selection.added.values()),
            )
            for c in models.tested
            if c.name in models.with_candidates or c.name in models.numbers.with_candidates
        ),
        expected_total=expected_total,
        total_check=models.total_check,
        turnout=turnout(models, inputs, candidate_values, species, past, participants),
        history_average=fmean(len(c.found) for c in models.weather.history(year)),
        sightings=sightings,
        discussion=discuss_weather(
            inputs,
            past,
            species,
            groups,
            rivers,
            models.numbers.group_totals,
            {c.name: c.label for c in (*models.tested, *models.untested)},
        ),
        outlook=outlook,
        worth_noting=note(
            species,
            sightings,
            {y: names for y, names in found.items() if y < year},
            expected_total,
            outlook,
            mou_statuses,
        ),
    )


def forecast_species(
    models: Models, inputs: Inputs, candidate_values: Mapping[str, float]
) -> list[SpeciesForecast]:
    """Each species' chance and number, highest chance first.

    @param candidate_values: each candidate's latest value before the count, by name; a
        species whose added candidate has none takes its version's chance without it.
    """
    with_weather = models.weather.predict(inputs)
    without_weather = models.without_weather.predict(inputs)
    with_candidates = {
        name: {
            s: chance
            for model in versions
            for s, chance in model.predict(inputs, candidate_values).chances.items()
            if s in model.modeled
        }
        for name, versions in models.with_candidates.items()
        if name in candidate_values
    }
    selection = models.selection
    numbers = forecast_numbers(models.numbers, inputs, candidate_values)
    return sorted(
        (
            SpeciesForecast(
                s,
                selection.chance(with_weather, without_weather, s, with_candidates),
                selection.source(s),
                selection.chance(with_weather, without_weather, s),
                without_weather.chances[s],
                selection.added_input(s, with_candidates),
                numbers.get(s),
            )
            for s in with_weather.chances
        ),
        key=lambda s: (-s.chance, s.species),
    )


def turnout(
    models: Models,
    inputs: Inputs,
    candidate_values: Mapping[str, float],
    species: Sequence[SpeciesForecast],
    past: Sequence[CountYear],
    participants: Participants,
) -> Turnout:
    """Predicts the forecast again with only the counters changed: 10 more, and the past
    counts' average.

    @param species: this year's forecast species.
    @param past: the fitted counts before this year; the ones with inputs give the counters.
    """
    counters = [c.inputs.participants for c in past if c.inputs is not None]
    average = fmean(counters)
    more = forecast_species(
        models,
        replace(inputs, participants=inputs.participants + EXTRA_COUNTERS),
        candidate_values,
    )
    at_average = forecast_species(
        models, replace(inputs, participants=round(average)), candidate_values
    )
    return Turnout(
        counters=participants.count,
        counters_set=participants.is_set_by_user,
        past_counts=len(counters),
        past_low=min(counters),
        past_high=max(counters),
        past_average=average,
        extra_species=_total(more) - _total(species),
        extra_birds=_birds(more) - _birds(species),
        against_average_species=_total(species) - _total(at_average),
    )


def _total(species: Sequence[SpeciesForecast]) -> float:
    return sum(s.chance for s in species)


def _birds(species: Sequence[SpeciesForecast]) -> float:
    return sum(s.number.typical for s in species if s.number is not None)
