from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date, datetime

from cbc_forecast.airport_weather.iem import DAYS_BEFORE
from cbc_forecast.cbc_results.load import ResultsSource
from cbc_forecast.cbc_results.pages import MouStatus
from cbc_forecast.effort import EFFORT_MEASURES
from cbc_forecast.forecast.choose import ChanceSource, TotalCheck
from cbc_forecast.forecast.count_day import CountDayWeather, Provider
from cbc_forecast.forecast.discussion import NO_SNOW_IN, WeatherDiscussion, WorthNoting, snow_amount
from cbc_forecast.forecast.ebird import CREDIT as EBIRD_CREDIT
from cbc_forecast.forecast.ebird import RecentSightings
from cbc_forecast.forecast.numbers import NumberForecast, WhenFound, typical_number
from cbc_forecast.forecast.open_meteo import CREDIT as OPEN_METEO_CREDIT
from cbc_forecast.forecast.outlook import CREDIT as OUTLOOK_CREDIT
from cbc_forecast.forecast.outlook import SOURCE as OUTLOOK_SOURCE
from cbc_forecast.forecast.outlook import IrruptionOutlook
from cbc_forecast.forecast.species import Band, SpeciesForecast
from cbc_forecast.forecast.turnout import EXTRA_COUNTERS, Turnout
from cbc_forecast.model.candidates import (
    GAUGES_ICED,
    LAKES_FROZEN,
    REGIONAL_LAKES_FROZEN,
    Candidate,
    display,
)
from cbc_forecast.model.numbers import MIN_YEARS_COUNTED
from cbc_forecast.pooled.forecast_model import WeatherPush
from cbc_forecast.pooled.iemre import CREDIT as IEMRE_CREDIT
from cbc_forecast.pooled.iemre import DAYS_BEFORE_COUNT
from cbc_forecast.pooled.validate import FALSE_DISCOVERY_RATE

AUDUBON_SOURCE = (
    "Bird data: the National Audubon Society's Christmas Bird Count"
    " (https://www.audubon.org, https://www.christmasbirdcount.org)"
)
# Audubon's terms of use require this line, word for word, wherever its CBC data is published.
AUDUBON_CREDIT = (
    "CBC data assets are provided by the National Audubon Society and through the generous"
    " efforts of Birds Canada and countless volunteers across the Western Hemisphere."
)
MOU_RESULTS = "the MOU's published CBC results (https://moumn.org/CBC/)"
NWS_CREDIT = "Forecast: National Weather Service (https://www.weather.gov)"
IEM_CREDIT = (
    "Observed weather courtesy of the Iowa Environmental Mesonet, Iowa State University"
    " (https://mesonet.agron.iastate.edu)"
)
USGS_CREDIT = "River data: U.S. Geological Survey (https://waterdata.usgs.gov)"
DNR_CREDIT = (
    "Lake ice data: Minnesota Department of Natural Resources, State Climatology Office"
    " (https://www.dnr.state.mn.us/ice_in/index.html)"
)
METHOD_PATH = "docs/method.md"
METHOD_URL = f"https://github.com/lizmstanley/cbc-forecast/blob/main/{METHOD_PATH}"
WATER_INPUTS = (("Still water", "still_water_frozen"), ("Moving water", "moving_water_frozen"))
WATER_LEVELS = ("open", "partly open", "partly frozen", "frozen")
SOURCE_LABELS = {
    ChanceSource.WEATHER: "weather",
    ChanceSource.WITHOUT_WEATHER: "without weather",
    ChanceSource.FOUND_RATE: "found rate",
    ChanceSource.POOLED: "pooled weather fit",
}
PUSH_HEADING = "How this year's weather moves each species"
PUSH_NOTE = (
    "For each weather input, a species' chance and typical number with this year's forecast,"
    ' then, after "not", the same with that input at the region\'s average and the rest as'
    ' forecast. "Clear" marks an input that the region\'s past counts clearly tie to finding or'
    " counting more or fewer of the species. An input is left out when it changes neither the"
    " chance nor the number as shown. Species in the tables but not listed here take their"
    " chance and number from this circle's counts alone."
)
PUSH_NOTE_WHEN_FOUND = (
    "For each weather input, a species' chance with this year's forecast, then, after \"not\","
    ' the same with that input at the region\'s average and the rest as forecast. "Clear"'
    " marks an input that the region's past counts clearly tie to finding more or fewer of the"
    " species. An input is left out when it doesn't change the chance as shown. The number"
    " when found comes from this circle's counts alone, which forecast it better than the"
    " region did, so these inputs don't move it. Species in the tables but not listed here take"
    " their chance from this circle's counts alone."
)
TERM_LABELS = {
    "low_f": "low",
    "high_f": "high",
    "max_wind_mph": "strongest wind",
    "min_wind_mph": "weakest wind",
    "snow_depth_in": "snow depth",
    "still_water_frozen": "still water ice",
    "moving_water_frozen": "moving water ice",
    "snow_falling": "snow falling",
    "rain_falling": "rain falling",
    "fog": "fog",
    "cloud_cover": "cloud cover",
    "wind_from_north": "wind from the north",
    "wind_from_east": "wind from the east",
}


FREEZING_NOTE = (
    f"Freezing degree-days add up how far each day's average temperature fell below 32 °F"
    f" over the {DAYS_BEFORE} days before the count, so a higher number means a colder stretch."
)
NUMBER_NOTE = (
    "About how many of the species the count should see, with the range that about 8 in 10"
    " past counts landed in when forecast the same way. A species seen on fewer"
    f" than {MIN_YEARS_COUNTED} past counts gets no number."
)
NUMBER_NOTE_WHEN_FOUND = (
    "About how many of the species the count should see when it finds the species, with the"
    " range that about 8 in 10 past counts that found it landed in when forecast the same way."
    " A species found on half the counts shows the number those counts saw, not half of it."
    f" A species seen on fewer than {MIN_YEARS_COUNTED} past counts gets no number."
)


BAND_HEADINGS = {
    Band.LIKELY: "Likely (70% or more)",
    Band.POSSIBLE: "Possible (30% to 70%)",
    Band.LONG_SHOT: "Long shots (5% to 30%)",
}


@dataclass(frozen=True)
class AddedInput:
    """A candidate measure the group tests added to some species' versions, for chances or
    numbers.

    @param value: its latest value before the count, or an effort measure's expected value;
        None when there was none, so those species take their version's chance and number
        without it.
    @param species: how many species' chances it was added to.
    @param number_species: how many species' numbers it was added to.
    """

    candidate: Candidate
    value: float | None
    species: int
    number_species: int


@dataclass(frozen=True)
class PooledInputs:
    """What the pooled fit took for the count.

    @param terms: the weather terms the pooled fit learned.
    @param weather: each weather term's forecast stand-in, by name, before any offset; a term
        absent had too few hours and sat at the region's mean.
    @param conditions_from: the forecast snow, rain, fog, cloud cover, and wind direction came
        from.
    @param water_ice: each water ice term's estimated level, 0 open to 3 frozen, by name; a
        term absent sat at the region's mean.
    @param lakes_frozen: by water ice term, the share of the circle's tracked lakes DNR
        reported frozen the day before, for the terms whose estimate took it.
    """

    terms: tuple[str, ...]
    weather: Mapping[str, float]
    conditions_from: tuple[Provider, ...]
    chance_strength: float
    number_strength: float
    water_ice: Mapping[str, float]
    lakes_frozen: Mapping[str, float]


@dataclass(frozen=True)
class Forecast:
    """A count's forecast, everything the JSON, markdown, and HTML files say.

    `lead_days` counts from the run's local day to the count. `sightings` is None when no
    eBird key was set; `outlook` is None when the season has no
    irruption outlook; `mou_statuses` is empty when the circle's results have no MOU marks.
    `count_sources` lists where the past counts came from, the circle's results source first.
    `audubon_accessed_on` is the date of the Audubon data, None when the counts are the MOU's.
    `weather_pushes` holds each pooled species' weather pushes; empty without the pooled fit.
    """

    circle_name: str
    count_sources: Sequence[ResultsSource]
    audubon_accessed_on: date | None
    count_date: date
    generated_at: datetime
    lead_days: int
    weather: CountDayWeather
    snow_depth_observed_in: float
    snow_depth_observed_on: date
    count_year: int
    species: Sequence[SpeciesForecast]
    mou_statuses: Mapping[str, MouStatus]
    added_inputs: Sequence[AddedInput]
    expected_total: float
    total_check: TotalCheck
    turnout: Turnout
    history_average: float
    sightings: RecentSightings | None
    discussion: WeatherDiscussion
    outlook: IrruptionOutlook | None
    worth_noting: WorthNoting
    pooled: PooledInputs | None = None
    weather_pushes: Mapping[str, tuple[WeatherPush, ...]] = field(default_factory=dict)

    @property
    def total_low(self) -> int:
        return max(0, round(self.expected_total + self.total_check.error_low))

    @property
    def total_high(self) -> int:
        return round(self.expected_total + self.total_check.error_high)

    @property
    def uses_long_range(self) -> bool:
        """Whether any weather input took hours from Open-Meteo in place of the NWS forecast."""
        conditions = () if self.pooled is None else (self.pooled.conditions_from,)
        providers = (*self.weather.forecast_from.values(), *conditions)
        return any(Provider.OPEN_METEO in p for p in providers)

    @property
    def attribution(self) -> tuple[str, ...]:
        long_range = (OPEN_METEO_CREDIT,) if self.uses_long_range else ()
        credits = (*self._bird_credits(), NWS_CREDIT, *long_range, IEM_CREDIT)
        used = {a.candidate.name for a in self.added_inputs if a.value is not None}
        river = (USGS_CREDIT,) if self.discussion.rivers or GAUGES_ICED in used else ()
        ice = self.pooled.water_ice if self.pooled else {}
        before = (IEMRE_CREDIT,) if ice else ()
        dnr_ice = self.pooled.lakes_frozen if self.pooled else {}
        lakes = (DNR_CREDIT,) if used & {LAKES_FROZEN, REGIONAL_LAKES_FROZEN} or dnr_ice else ()
        ebird = () if self.sightings is None else (EBIRD_CREDIT,)
        outlook = () if self.outlook is None else (OUTLOOK_CREDIT,)
        return (*credits, *before, *river, *lakes, *ebird, *outlook)

    def _bird_credits(self) -> tuple[str, ...]:
        """Audubon's source, credit line, and citation, then the MOU as a supplement; or the
        MOU alone for a circle loaded from its results. The compiler's own count files need no
        credit."""
        accessed_on = self.audubon_accessed_on
        if accessed_on is None:
            return (f"Bird data: {MOU_RESULTS}",)
        mou = (
            (f"Supplement, for counts newer than the Audubon download: {MOU_RESULTS}",)
            if ResultsSource.MOU in self.count_sources
            else ()
        )
        return (AUDUBON_SOURCE, AUDUBON_CREDIT, audubon_citation(accessed_on), *mou)


def audubon_citation(accessed_on: date) -> str:
    """The citation Audubon asks for with its CBC raw data, dated the day the data was
    accessed."""
    return (
        f"National Audubon Society ({accessed_on.year}). The Christmas Bird Count Historical"
        " Results [Online]. Available https://www.christmasbirdcount.org"
        f" [{accessed_on:%B} {accessed_on.day}, {accessed_on.year}]"
    )


def to_json(forecast: Forecast) -> dict[str, object]:
    sightings = forecast.sightings
    return {
        "circle": forecast.circle_name,
        "date": forecast.count_date.isoformat(),
        "generated_at": forecast.generated_at.isoformat(timespec="seconds"),
        "long_range": {"lead_days": forecast.lead_days, "note": long_range_note(forecast)}
        if forecast.uses_long_range
        else None,
        "inputs": _inputs_json(forecast),
        "pooled": None if forecast.pooled is None else _pooled_json(forecast.pooled),
        "added_inputs": [
            {
                "name": a.candidate.name,
                "label": a.candidate.label,
                "value": None if a.value is None else round(a.value, 4),
                "species": a.species,
                "number_species": a.number_species,
            }
            for a in forecast.added_inputs
        ],
        "species": [
            _species_json(
                s, sightings, forecast.mou_statuses, forecast.weather_pushes.get(s.species)
            )
            for s in forecast.species
        ],
        "total": _total_json(forecast),
        "turnout": _turnout_json(forecast),
        "weather_discussion": _discussion_json(forecast.discussion),
        "irruption_outlook": None if forecast.outlook is None else _outlook_json(forecast.outlook),
        "worth_noting": _worth_noting_json(forecast.worth_noting),
        "ebird": None if sightings is None else {"unmatched_names": list(sightings.unmatched)},
        "attribution": list(forecast.attribution),
        "method_url": METHOD_URL,
    }


def _pooled_json(pooled: PooledInputs) -> dict[str, object]:
    return {
        "inputs": {
            term: None if term not in pooled.weather else round(pooled.weather[term], 1)
            for term in pooled.terms
        },
        "conditions_from": list(pooled.conditions_from),
        "strength": {"chances": pooled.chance_strength, "numbers": pooled.number_strength},
        "water_ice": {term: round(level, 1) for term, level in pooled.water_ice.items()},
    }


def to_markdown(forecast: Forecast) -> str:
    lines = [
        f"# CBC Forecast: {forecast.circle_name}, {forecast.count_date}",
        "",
        f"Generated {forecast.generated_at:%Y-%m-%d %H:%M %Z}.",
        "",
        *([f"**{long_range_note(forecast)}**", ""] if forecast.uses_long_range else []),
        *_total_markdown(forecast),
        "",
        "## Count-day inputs",
        "",
        "| Input | Value | Source |",
        "|---|---|---|",
        *(f"| {name} | {value} | {source} |" for name, value, source in input_rows(forecast)),
        "",
        FREEZING_NOTE,
        "",
        *_discussion_markdown(forecast.discussion),
        "",
        *_outlook_markdown(forecast.outlook),
        "## Turnout",
        "",
        forecast.turnout.text(forecast.count_sources),
        "",
        "## Worth noting",
        "",
        *(f"- {item}" for item in forecast.worth_noting.items),
    ]
    for band, heading in BAND_HEADINGS.items():
        lines += ["", f"## {heading}", "", *_species_table(forecast, band)]
    if forecast.weather_pushes:
        lines += [
            "",
            f"## {PUSH_HEADING}",
            "",
            push_note(forecast),
            "",
            *(f"- {p}" for p in push_lines(forecast)),
        ]
    lines += [
        "",
        f"Chances under 5% are in the JSON file. Typical number (range): {number_note(forecast)}",
        "",
        *_details_markdown(forecast),
        "",
        "---",
        "",
        *(f"{line}  " for line in forecast.attribution),
    ]
    return "\n".join(lines).rstrip() + "\n"


def _inputs_json(forecast: Forecast) -> dict[str, object]:
    weather = forecast.weather
    forecast_days = weather.forecast_freezing_days
    return {
        "low_f": {"value": round(weather.low_f, 1), "source": _count_day_source(forecast, "low_f")},
        "high_f": {
            "value": round(weather.high_f, 1),
            "source": _count_day_source(forecast, "high_f"),
        },
        "mean_wind_mph": {
            "value": round(weather.mean_wind_mph, 1),
            "source": _count_day_source(forecast, "mean_wind_mph"),
        },
        "precip_in": {
            "value": round(weather.precip_in, 2),
            "source": _count_day_source(forecast, "precip_in"),
        },
        "snow_depth_in": {
            "value": round(weather.snow_depth_in, 1),
            "source": f"observed and {_forecast_label(forecast, 'snow_depth_in')}",
            "observed_in": forecast.snow_depth_observed_in,
            "observed_on": forecast.snow_depth_observed_on.isoformat(),
            "forecast_snowfall_in": round(weather.forecast_snowfall_in, 1),
        },
        "freezing_degree_days": {
            "value": round(weather.freezing_degree_days, 1),
            "source": _freezing_source(forecast),
            "forecast_days": forecast_days,
        },
        "participants": {
            "value": forecast.turnout.counters,
            "source": _participants_source(forecast.turnout),
        },
        "count_year": forecast.count_year,
    }


def _species_json(
    species: SpeciesForecast,
    sightings: RecentSightings | None,
    mou_statuses: Mapping[str, MouStatus],
    pushes: Sequence[WeatherPush] | None,
) -> dict[str, object]:
    """@param pushes: the species' weather pushes; None when neither its chance nor its number
    is the pooled fit's."""
    entry: dict[str, object] = {
        "species": species.species,
        "chance": round(species.chance, 3),
        "band": species.band,
        "model": species.source,
        "added_input": species.added_input,
        "number": None if species.number is None else _number_json(species.number),
        "mou_status": mou_statuses.get(species.species),
        "weather_pushes": None if pushes is None else [_push_json(species, p) for p in pushes],
    }
    if sightings is not None:
        entry["seen_recently"] = species.species in sightings.species
    return entry


def _push_json(species: SpeciesForecast, push: WeatherPush) -> dict[str, object]:
    number = species.number
    return {
        "input": push.term,
        "chance": None
        if push.chance is None
        else {
            "forecast": round(species.chance, 3),
            "at_mean": round(push.chance, 3),
            **_clear_json(push.chance_p_value, push.is_chance_clear),
        },
        "number": None
        if push.log_number is None or number is None
        else {
            "forecast": round(number.typical, 1),
            "at_mean": round(typical_number(push.log_number), 1),
            **_clear_json(push.number_p_value, push.is_number_clear),
        },
    }


def _clear_json(p_value: float | None, is_clear: bool | None) -> dict[str, object]:
    return {"adjusted_p_value": None if p_value is None else round(p_value, 6), "clear": is_clear}


def push_lines(forecast: Forecast) -> list[str]:
    """One line per species shown in the tables whose chance or number is the pooled fit's:
    the inputs that move it, clear ones first."""
    lines = []
    for s in by_chance([s for s in forecast.species if s.band is not Band.UNLIKELY]):
        pushes = forecast.weather_pushes.get(s.species)
        if pushes is None or not _shows_a_push(s, pushes):
            continue
        texts = sorted(
            (t for t in (_push_text(s, p) for p in pushes) if t is not None),
            key=lambda t: not t[0],
        )
        moved = "; ".join(text for _, text in texts)
        lines.append(f"{s.species}: {moved or 'no input changes its chance or number as shown'}.")
    return lines


def push_note(forecast: Forecast) -> str:
    """The pushes' note: chances alone once the tables show numbers when found, which the
    pooled fit doesn't give."""
    return PUSH_NOTE_WHEN_FOUND if _shows_when_found(forecast) else PUSH_NOTE


def number_note(forecast: Forecast) -> str:
    """The numbers' note: when found, unless the model file was fitted before it was kept."""
    return NUMBER_NOTE_WHEN_FOUND if _shows_when_found(forecast) else NUMBER_NOTE


def _shows_when_found(forecast: Forecast) -> bool:
    return any(s.number is not None and s.number.when_found is not None for s in forecast.species)


def _shows_a_push(species: SpeciesForecast, pushes: Sequence[WeatherPush]) -> bool:
    """Whether the pooled fit gives what the tables show for the species: its chance, or its
    typical number when the tables show no number when found."""
    number = species.number
    shows_typical = number is not None and number.when_found is None
    return any(p.chance is not None or (shows_typical and p.log_number is not None) for p in pushes)


def _push_text(species: SpeciesForecast, push: WeatherPush) -> tuple[bool, str] | None:
    """Whether any part shown is clear, and the push in words; None when it changes neither
    the chance nor the number as shown."""
    parts = []
    if push.chance is not None and f"{species.chance:.0%}" != f"{push.chance:.0%}":
        parts.append((push.is_chance_clear, f"{species.chance:.0%} not {push.chance:.0%}"))
    number = species.number
    if push.log_number is not None and number is not None and number.when_found is None:
        at_mean = typical_number(push.log_number)
        if f"{number.typical:,.0f}" != f"{at_mean:,.0f}":
            parts.append((push.is_number_clear, f"about {number.typical:,.0f} not {at_mean:,.0f}"))
    if not parts:
        return None
    words = ", ".join(text + (" (clear)" if is_clear else "") for is_clear, text in parts)
    label = TERM_LABELS.get(push.term, push.term)
    return any(is_clear for is_clear, _ in parts), f"{label} {words}"


def _number_json(number: NumberForecast) -> dict[str, object]:
    return {
        "typical": round(number.typical, 1),
        "range_80": [round(number.low, 1), round(number.high, 1)],
        "when_found": None if number.when_found is None else _when_found_json(number.when_found),
        "model": number.source,
        "added_input": number.added_input,
    }


def _when_found_json(found: WhenFound) -> dict[str, object]:
    return {
        "typical": round(found.typical, 1),
        "range_80": [round(found.low, 1), round(found.high, 1)],
    }


def _total_json(forecast: Forecast) -> dict[str, object]:
    check = forecast.total_check
    return {
        "expected": round(forecast.expected_total, 1),
        "range_80": [forecast.total_low, forecast.total_high],
        "history_average": round(forecast.history_average, 1),
        "held_out_years": check.years,
        "mean_absolute_error": {
            "forecast": round(check.mae, 2),
            "history": round(check.mae_history, 2),
        },
    }


def _turnout_json(forecast: Forecast) -> dict[str, object]:
    turnout = forecast.turnout
    return {
        "counters": turnout.counters,
        "past_counts": turnout.past_counts,
        "past_range": [turnout.past_low, turnout.past_high],
        "past_average": round(turnout.past_average, 1),
        "extra_counters": EXTRA_COUNTERS,
        "extra_species": round(turnout.extra_species, 2),
        "extra_birds": round(turnout.extra_birds, 1),
        "species_against_average_turnout": round(turnout.species_above_average_turnout, 2),
        "text": turnout.text(forecast.count_sources),
    }


def _discussion_json(discussion: WeatherDiscussion) -> dict[str, object]:
    freeze = discussion.freeze
    return {
        "conditions": [asdict(r) for r in discussion.ranks],
        "rivers": [
            {**asdict(r), "observed_on": r.observed_on.isoformat()} for r in discussion.rivers
        ],
        "what_the_counts_show": None if freeze is None else asdict(freeze),
        "what_the_numbers_show": [asdict(n) for n in discussion.numbers],
        "general_context": [asdict(c) for c in discussion.general_context],
    }


def _outlook_json(outlook: IrruptionOutlook) -> dict[str, object]:
    return {
        "source": OUTLOOK_SOURCE,
        "links": [asdict(link) for link in outlook.links],
        "summary": outlook.summary,
        "species": dict(outlook.directions),
    }


def _worth_noting_json(worth_noting: WorthNoting) -> dict[str, object]:
    seen = worth_noting.seen_but_unlikely
    marks = worth_noting.outlook_marks
    mou_marks = worth_noting.mou_marks
    return {
        "items": list(worth_noting.items),
        "seen_but_unlikely": None
        if seen is None
        else [{"species": s.species, "chance": round(s.chance, 3), "band": s.band} for s in seen],
        "not_on_past_counts": None
        if worth_noting.not_on_past_counts is None
        else list(worth_noting.not_on_past_counts),
        "mou_marks": None
        if mou_marks is None
        else [
            {
                "species": m.species.species,
                "chance": round(m.species.chance, 3),
                "status": m.status,
                "found_on": m.found_on,
                "past_counts": worth_noting.past_counts,
            }
            for m in mou_marks
        ],
        "weather_moved": [
            {
                "species": s.species,
                "chance": round(s.version_chance, 3),
                "chance_without_weather": round(s.chance_without_weather, 3),
            }
            for s in worth_noting.weather_moved
        ],
        "irruption_outlook": None
        if marks is None
        else [
            {
                "species": m.species.species,
                "chance": round(m.species.chance, 3),
                "direction": m.direction,
            }
            for m in marks
        ],
        "total": {
            "expected": round(worth_noting.expected_total, 1),
            "record": asdict(worth_noting.record),
            "last_count": asdict(worth_noting.last_count),
        },
    }


def _discussion_markdown(discussion: WeatherDiscussion) -> list[str]:
    lines = [
        "## This year's weather",
        "",
        *(f"- {r.text}" for r in discussion.ranks),
        *(f"- {r.text}" for r in discussion.rivers),
    ]
    if discussion.freeze is not None:
        lines += ["", f"**What the counts show.** {discussion.freeze.text}"]
    if discussion.numbers:
        lines += [
            "",
            "**What the numbers show.**",
            "",
            *(f"- {n.text}" for n in discussion.numbers),
        ]
    if discussion.general_context:
        lines += [
            "",
            "**General birding knowledge**, not from this circle's counts:",
            "",
            *(f"- {c.text}" for c in discussion.general_context),
        ]
    return lines


def _outlook_markdown(outlook: IrruptionOutlook | None) -> list[str]:
    if outlook is None:
        return []
    links = " and ".join(f"[{link.title}]({link.url})" for link in outlook.links)
    return [
        "## Irruption outlook",
        "",
        outlook.summary,
        "",
        f"Our summary of the {OUTLOOK_SOURCE}'s {links}.",
        "",
    ]


def _total_markdown(forecast: Forecast) -> list[str]:
    return [
        f"**Expected species total: {forecast.expected_total:.0f}**, likely"
        f" {forecast.total_low} to {forecast.total_high}."
        f" The average of the last 10 counts is {forecast.history_average:.0f}.",
        "",
        total_check_text(forecast.total_check),
    ]


def total_check_text(check: TotalCheck) -> str:
    return (
        f"Tried on {check.years} past counts, forecasting each from the others, this forecast"
        f" missed the species total by {check.mae:.1f} species on average, and the average of"
        f" the 10 counts before each by {check.mae_history:.1f}. The likely range is where about"
        " 8 in 10 of those totals landed."
    )


def input_rows(forecast: Forecast) -> list[tuple[str, str, str]]:
    weather = forecast.weather
    return [
        ("Low", f"{weather.low_f:.0f} °F", _count_day_source(forecast, "low_f")),
        ("High", f"{weather.high_f:.0f} °F", _count_day_source(forecast, "high_f")),
        (
            "Mean wind",
            f"{weather.mean_wind_mph:.0f} mph",
            _count_day_source(forecast, "mean_wind_mph"),
        ),
        ("Precipitation", f"{weather.precip_in:.2f} in", _count_day_source(forecast, "precip_in")),
        (
            "Snow depth",
            _snow_value(weather.snow_depth_in),
            f"{forecast.snow_depth_observed_in:.1f} in observed"
            f" {forecast.snow_depth_observed_on}, plus {weather.forecast_snowfall_in:.1f} in"
            f" {_forecast_label(forecast, 'snow_depth_in')} snowfall",
        ),
        (
            f"Freezing degree-days, {DAYS_BEFORE} days before",
            f"{weather.freezing_degree_days:.0f}",
            f"{_freezing_source(forecast)}"
            f" ({weather.forecast_freezing_days} of {DAYS_BEFORE} days used a forecast hour)",
        ),
        *_water_rows(forecast.pooled),
        ("Counters", str(forecast.turnout.counters), _participants_source(forecast.turnout)),
        *(
            (
                a.candidate.label[:1].upper() + a.candidate.label[1:],
                "not available" if a.value is None else display(a.candidate.name, a.value),
                f"{_value_source(a)}; added for {_added_for(a)}"
                if a.value is not None
                else f"no reading, so its {_added_for(a)} go without it",
            )
            for a in forecast.added_inputs
        ),
    ]


def _water_rows(pooled: PooledInputs | None) -> list[tuple[str, str, str]]:
    if pooled is None:
        return []
    rows = []
    for name, term in WATER_INPUTS:
        level = pooled.water_ice.get(term)
        if level is None:
            rows.append((name, "the region's average", "not estimated"))
            continue
        share = pooled.lakes_frozen.get(term)
        lakes = "" if share is None else f", and the {share:.0%} of tracked lakes DNR has frozen"
        rows.append(
            (
                name,
                f"{WATER_LEVELS[round(level)]} ({level:.1f} of 3)",
                f"estimated from the {DAYS_BEFORE_COUNT} days before and count-day weather,"
                f" learned from the region's counts{lakes}",
            )
        )
    return rows


def _value_source(added: AddedInput) -> str:
    if added.candidate.name in EFFORT_MEASURES:
        return "expected effort, set or the mean of the last 5 counts"
    return "latest before the count"


def _added_for(added: AddedInput) -> str:
    parts = [
        f"{count} species' {what}"
        for count, what in ((added.species, "chances"), (added.number_species, "numbers"))
        if count
    ]
    return " and ".join(parts)


def _species_table(forecast: Forecast, band: Band) -> list[str]:
    members = [s for s in forecast.species if s.band is band]
    if not members:
        return ["None."]
    flagged = forecast.sightings
    header = ["Species", "Chance", "Typical number (range)"] + (
        [] if flagged is None else ["Seen last 7 days"]
    )
    rows = [
        [s.species, f"{s.chance:.0%}", number_cell(s.number)]
        + ([] if flagged is None else ["yes" if s.species in flagged.species else ""])
        for s in by_chance(members)
    ]
    return [_row(header), _row(["---"] * len(header)), *map(_row, rows)]


def _details_markdown(forecast: Forecast) -> list[str]:
    shown = [s for s in forecast.species if s.band is not Band.UNLIKELY]
    labels = {a.candidate.name: a.candidate.label for a in forecast.added_inputs}
    header = ["Species", "Chance model", "Number model"]
    rows = [
        [
            s.species,
            _model_label(s.source, s.added_input, labels),
            "" if s.number is None else _model_label(s.number.source, s.number.added_input, labels),
        ]
        for s in by_chance(shown)
    ]
    return [
        "## Details",
        "",
        "For readers who want the statistics. Chance model: *weather* where weather beat chance"
        " for the species' group on held-out years, *without weather* for other modeled species,"
        " *found rate* for species found nearly every year or rarely. A measure after *+* was"
        " added to that version where it beat chance for the species' group. Number model: the"
        " same, from the same tests run on numbers.",
        "",
        *_pooled_markdown(forecast.pooled),
        _row(header),
        _row(["---"] * len(header)),
        *map(_row, rows),
    ]


def _pooled_markdown(pooled: PooledInputs | None) -> list[str]:
    if pooled is None:
        return []
    known = ", ".join(
        f"{term} {pooled.weather[term]:.1f}" for term in pooled.terms if term in pooled.weather
    )
    return [
        "*Pooled weather fit*: weather and effort effects learned from nearby circles, with this"
        f" circle's own fit held close to them (strength {pooled.chance_strength:g} for chances,"
        f" {pooled.number_strength:g} for numbers). It took the count-hour forecast as counters"
        f" would record it: {known or 'none'}. Any of these with too few forecast hours sit at"
        " the region's average, and so does water ice when it isn't estimated. *Clear* under"
        f" *{PUSH_HEADING}* means the regional effect of the input on the species, or of its"
        " interaction with open water, has a Benjamini-Hochberg adjusted p-value of"
        f" {FALSE_DISCOVERY_RATE:g} or less.",
        "",
    ]


def by_chance(species: Sequence[SpeciesForecast]) -> list[SpeciesForecast]:
    return sorted(species, key=lambda s: (-s.chance, s.species))


def number_cell(number: NumberForecast | None) -> str:
    if number is None:
        return "too few past counts for a number"
    found = number.when_found
    if found is None:
        return f"{number.typical:,.0f} ({number.low:,.0f} to {number.high:,.0f})"
    return f"{found.typical:,.0f} ({found.low:,.0f} to {found.high:,.0f}) when found"


def _snow_value(depth_in: float) -> str:
    if round(depth_in, 1) > NO_SNOW_IN:
        return f"{depth_in:.1f} in"
    return f"No snow on the ground{snow_amount(depth_in)}"


def _model_label(source: ChanceSource, added_input: str | None, labels: Mapping[str, str]) -> str:
    if added_input is None:
        return SOURCE_LABELS[source]
    return f"{SOURCE_LABELS[source]} + {labels[added_input]}"


def _row(cells: Sequence[str]) -> str:
    return f"| {' | '.join(cells)} |"


def _freezing_source(forecast: Forecast) -> str:
    weather = forecast.weather
    if weather.forecast_freezing_days == 0:
        return "observed"
    label = _forecast_label(forecast, "freezing_degree_days")
    return f"observed and {label}" if weather.observed_freezing_days else label


def _count_day_source(forecast: Forecast, name: str) -> str:
    """`observed`, the forecast label, or both, for an input taken over count day's hours."""
    if not forecast.weather.forecast_from[name]:
        return "observed"
    label = _forecast_label(forecast, name)
    return f"observed and {label}" if name in forecast.weather.observed_inputs else label


def _forecast_label(forecast: Forecast, name: str) -> str:
    """`forecast`, or when Open-Meteo filled in for the NWS forecast, the forecasts the input
    came from, by name."""
    providers = forecast.weather.forecast_from[name]
    if not forecast.uses_long_range or not providers:
        return "forecast"
    return f"{' and '.join(providers)} forecast"


def long_range_note(forecast: Forecast) -> str:
    if forecast.lead_days == 0:
        return (
            "The NWS forecast doesn't cover all of today's hours, so inputs marked"
            " Open-Meteo come from its forecast."
        )
    return (
        f"This count is {forecast.lead_days} days out, past the end of the NWS forecast, so"
        " inputs marked Open-Meteo come from its longer-range forecast. Forecasts more than a"
        " week out are much less reliable: treat the weather inputs, and the chances and"
        " numbers they move, as rough."
    )


def _participants_source(turnout: Turnout) -> str:
    return "set by --participants" if turnout.counters_set else "mean of the last 5 counts"
