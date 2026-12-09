from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from statistics import fmean

from cbc_forecast.forecast.choose import Selection, TotalCheck, check_total, select
from cbc_forecast.forecast.count_day import CountDayWeather, Observed, count_year
from cbc_forecast.forecast.data import Circle
from cbc_forecast.forecast.discussion import discuss_weather, note
from cbc_forecast.forecast.ebird import Sighting, match
from cbc_forecast.forecast.outlook import IrruptionOutlook
from cbc_forecast.forecast.report import Forecast
from cbc_forecast.forecast.species import SpeciesForecast
from cbc_forecast.model.data import CountYear, Inputs
from cbc_forecast.model.fit import Model
from cbc_forecast.model.validate import leave_one_year_out, score
from cbc_forecast.rivers.load import LatestDischarge


@dataclass(frozen=True)
class Models:
    """Both model versions fitted to every count, and how validation says to combine them."""

    weather: Model
    without_weather: Model
    selection: Selection
    total_check: TotalCheck


@dataclass(frozen=True)
class Participants:
    count: int
    is_set_by_user: bool


def fit_models(counts: Sequence[CountYear]) -> Models:
    """Fits both versions and runs leave-one-year-out validation, which takes a few minutes."""
    weather = Model(counts)
    held_out = leave_one_year_out(counts)
    selection = select(score(held_out, weather.modeled), weather.modeled)
    return Models(
        weather,
        Model(counts, use_weather=False),
        selection,
        check_total(held_out, selection),
    )


def build_forecast(
    models: Models,
    counts: Sequence[CountYear],
    found: Mapping[int, frozenset[str]],
    groups: Mapping[str, str],
    circle: Circle,
    count_date: date,
    generated_at: datetime,
    weather: CountDayWeather,
    observed: Observed,
    participants: Participants,
    inside_circle: Sequence[Sighting] | None,
    outlook: IrruptionOutlook | None,
    rivers: Sequence[LatestDischarge],
) -> Forecast:
    """@param counts: the counts the models were fitted to, in year order.
    @param found: species found by count year, for every count of the circle.
    @param groups: species group by species, as `species_groups.csv` gives it.
    @param inside_circle: eBird sightings inside the circle; None without an eBird key.
    @param outlook: the season's irruption outlook; None when the season has none.
    @param rivers: each gauge's latest discharge in the count's window.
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
    with_weather = models.weather.predict(inputs)
    without_weather = models.without_weather.predict(inputs)
    selection = models.selection
    species = sorted(
        (
            SpeciesForecast(
                s,
                selection.chance(with_weather, without_weather, s),
                selection.source(s),
                without_weather.chances[s],
            )
            for s in with_weather.chances
        ),
        key=lambda s: (-s.chance, s.species),
    )
    expected_total = sum(s.chance for s in species)
    past = [c for c in counts if c.year < year]
    sightings = None if inside_circle is None else match(inside_circle, with_weather.chances)
    return Forecast(
        circle_name=circle.name,
        results_source=circle.results_source,
        count_date=count_date,
        generated_at=generated_at,
        weather=weather,
        snow_depth_observed_in=observed.snow_depth_in,
        snow_depth_observed_on=observed.snow_depth_on,
        participants=participants.count,
        participants_set=participants.is_set_by_user,
        count_year=year,
        species=species,
        expected_total=expected_total,
        total_check=models.total_check,
        history_average=fmean(len(c.found) for c in models.weather.history(year)),
        sightings=sightings,
        discussion=discuss_weather(inputs, past, species, groups, rivers),
        outlook=outlook,
        worth_noting=note(
            species,
            sightings,
            {y: names for y, names in found.items() if y < year},
            expected_total,
            outlook,
        ),
    )
