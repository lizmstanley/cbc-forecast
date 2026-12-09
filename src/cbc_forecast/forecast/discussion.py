from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from enum import StrEnum
from statistics import fmean, median

from cbc_forecast.airport_weather.iem import DAYS_BEFORE
from cbc_forecast.cbc_results.pages import MouStatus
from cbc_forecast.forecast.choose import ChanceSource
from cbc_forecast.forecast.ebird import DAYS_BACK, RecentSightings
from cbc_forecast.forecast.outlook import Direction, IrruptionOutlook
from cbc_forecast.forecast.species import Band, SpeciesForecast
from cbc_forecast.model.data import CountYear, Inputs
from cbc_forecast.model.numbers import FREEZING
from cbc_forecast.model.permutation import WEATHER, MeasureTest
from cbc_forecast.rivers.load import LatestDischarge

# Validation backs weather only for these groups, through freezing degree-days.
WATER_GROUPS = frozenset({"waterfowl", "gulls"})
SNOW_COVER_IN = 1.0
# Half an inch or less doesn't cover the ground for birds, so it reads as no snow.
NO_SNOW_IN = 0.5
TRACE_IN = 0.05
# "The mildest since" a count only a few counts back says little.
SINCE_MIN_COUNTS_AFTER = 5
MOVED_MIN = 0.05
MOVED_TOP = 5
LOW_BANDS = frozenset({Band.LONG_SHOT, Band.UNLIKELY})
NOT_ONE_SPECIES = ("sp.", "/", " x ", "(")
MEASURE_WORDS = {WEATHER: "weather", FREEZING: "freezing degree-days"}
LISTED_MOU_STATUS_TEXT = {
    MouStatus.RARE: "rare",
    MouStatus.FIRST: "first county winter record",
}


class Third(StrEnum):
    LOW = "low"
    MIDDLE = "middle"
    HIGH = "high"


@dataclass(frozen=True)
class Condition:
    """How one weather input reads in a sentence.

    `label` is a format string for the value; `zero` opens the sentence when the value is at
    most `none_up_to`.
    """

    name: str
    read: Callable[[Inputs], float]
    digits: int
    label: str
    zero: str | None
    lower: str
    higher: str
    lowest: str
    highest: str
    none_up_to: float = 0.0


CONDITIONS = (
    Condition(
        "low_f",
        lambda i: i.low_f,
        1,
        "Low {:.0f} °F",
        None,
        "colder than",
        "milder than",
        "the coldest",
        "the mildest",
    ),
    Condition(
        "high_f",
        lambda i: i.high_f,
        1,
        "High {:.0f} °F",
        None,
        "colder than",
        "warmer than",
        "the coldest",
        "the warmest",
    ),
    Condition(
        "mean_wind_mph",
        lambda i: i.mean_wind_mph,
        1,
        "Mean wind {:.0f} mph",
        None,
        "calmer than",
        "windier than",
        "the calmest",
        "the windiest",
    ),
    Condition(
        "precip_in",
        lambda i: i.precip_in,
        2,
        "Precipitation {:.2f} in",
        "No precipitation forecast",
        "drier than",
        "wetter than",
        "the driest",
        "the wettest",
    ),
    Condition(
        "snow_depth_in",
        lambda i: i.snow_depth_in,
        1,
        "Snow depth {:.1f} in",
        "No snow on the ground",
        "less snow than",
        "more snow than",
        "the least snow",
        "the most snow",
        NO_SNOW_IN,
    ),
    Condition(
        "freezing_degree_days",
        lambda i: i.freezing_degree_days,
        1,
        f"Freezing degree-days {{:.0f}} over the {DAYS_BEFORE} days before",
        f"No freezing degree-days in the {DAYS_BEFORE} days before",
        "milder than",
        "colder than",
        "the mildest",
        "the coldest",
    ),
)


@dataclass(frozen=True)
class Rank:
    """This year's value of one input against the past counts.

    `as_extreme_since` is the latest past count at least as extreme on this year's side of the
    middle; None when no past count was. `counts_with_none` is how many past counts read as
    none: at most the condition's `none_up_to`.
    """

    input: str
    value: float
    past_counts: int
    below: int
    same: int
    above: int
    as_extreme_since: int | None
    counts_with_none: int
    third: Third
    text: str


@dataclass(frozen=True)
class FreezeFinding:
    """How many of the waterfowl and gull species the model fits were found on past counts in
    this year's third for freezing degree-days, against the other past counts, and how many of
    them take the weather model's chance.

    @param groups_using_weather: the groups whose weather test passed.
    """

    similar_counts: int
    similar_low: float
    similar_high: float
    found_similar: float
    other_counts: int
    found_other: float
    species_fitted: int
    species_using_weather: int
    groups_using_weather: tuple[str, ...]
    text: str


@dataclass(frozen=True)
class GeneralContext:
    input: str
    direction: str
    text: str


@dataclass(frozen=True)
class ContextRule:
    context: GeneralContext
    applies: Callable[[Rank], bool]


GENERAL_CONTEXT = (
    ContextRule(
        GeneralContext(
            "snow_depth_in",
            "none",
            "With little or no snow on the ground, ground-feeding birds such as juncos,"
            " sparrows, and Wild Turkeys can find food almost anywhere, so they spread out"
            " and fewer come to feeders.",
        ),
        lambda r: r.value < SNOW_COVER_IN,
    ),
    ContextRule(
        GeneralContext(
            "snow_depth_in",
            "cover",
            "Snow on the ground covers seeds and other food, so ground-feeding birds such as"
            " juncos, sparrows, and Wild Turkeys gather at feeders and bare patches, where"
            " they're easier to find.",
        ),
        lambda r: r.value >= SNOW_COVER_IN,
    ),
    ContextRule(
        GeneralContext(
            "freezing_degree_days",
            "low",
            "After a mild stretch, lakes and rivers stay open, so waterfowl and gulls can stay"
            " spread across many lakes, and some that usually leave may still be around.",
        ),
        lambda r: r.third is Third.LOW,
    ),
    ContextRule(
        GeneralContext(
            "freezing_degree_days",
            "high",
            "After a cold stretch, most lakes freeze, pushing waterfowl and gulls onto the last"
            " open water, such as rivers and power plant outflows, or out of the area.",
        ),
        lambda r: r.third is Third.HIGH,
    ),
    ContextRule(
        GeneralContext(
            "low_f",
            "low",
            "Cold cuts how many birds counters find: small birds stay in cover and move less,"
            " and counters spend less time on foot.",
        ),
        lambda r: r.third is Third.LOW,
    ),
    ContextRule(
        GeneralContext(
            "mean_wind_mph",
            "high",
            "Wind cuts how many birds counters find: small birds stay low in cover, and calls"
            " are hard to hear.",
        ),
        lambda r: r.third is Third.HIGH,
    ),
)


@dataclass(frozen=True)
class RiverRank:
    """A gauge's latest discharge before the count against its discharge on past count days."""

    gauge: str
    observed_on: date
    discharge_cfs: int
    past_counts: int
    below: int
    same: int
    above: int
    text: str


@dataclass(frozen=True)
class NumbersFinding:
    """A water group's total individuals on past counts in this year's freezing third, against
    the other counts, and the measures that beat chance for that total.

    @param passed: the names of the measures whose group-total test passed.
    """

    group: str
    similar_counts: int
    freezing_degree_days_low: float
    freezing_degree_days_high: float
    median_similar: float
    other_counts: int
    median_other: float
    passed: tuple[str, ...]
    text: str


@dataclass(frozen=True)
class WeatherDiscussion:
    ranks: tuple[Rank, ...]
    rivers: tuple[RiverRank, ...]
    freeze: FreezeFinding | None
    general_context: tuple[GeneralContext, ...]
    numbers: tuple[NumbersFinding, ...]


@dataclass(frozen=True)
class PastTotal:
    year: int
    species: int


@dataclass(frozen=True)
class OutlookMark:
    species: SpeciesForecast
    direction: Direction


@dataclass(frozen=True)
class MouMark:
    """A forecast species the MOU marks for the circle, and how many past counts found it."""

    species: SpeciesForecast
    status: MouStatus
    found_on: int


@dataclass(frozen=True)
class WorthNoting:
    """`seen_but_unlikely` and `not_on_past_counts` are None without eBird sightings;
    `mou_marks` is None when the circle's results have no MOU marks; `outlook_marks` is None
    when the season has no irruption outlook."""

    seen_but_unlikely: tuple[SpeciesForecast, ...] | None
    not_on_past_counts: tuple[str, ...] | None
    mou_marks: tuple[MouMark, ...] | None
    past_counts: int
    weather_moved: tuple[SpeciesForecast, ...]
    outlook_marks: tuple[OutlookMark, ...] | None
    expected_total: float
    record: PastTotal
    last_count: PastTotal

    @property
    def items(self) -> tuple[str, ...]:
        items = []
        if self.seen_but_unlikely:
            names = ", ".join(f"{s.species} ({s.chance:.0%})" for s in self.seen_but_unlikely)
            items.append(
                f"Seen in the circle in the last {DAYS_BACK} days but a long shot or unlikely"
                f" on count day: {names}."
            )
        if self.not_on_past_counts:
            items.append(
                f"Seen in the circle in the last {DAYS_BACK} days under a name not found on"
                f" any past count day: {', '.join(self.not_on_past_counts)}."
            )
        if self.mou_marks:
            mou_marked = ", ".join(
                f"{m.species.species} ({LISTED_MOU_STATUS_TEXT[m.status]}, found on {m.found_on} of"
                f" {self.past_counts} past counts)"
                for m in self.mou_marks
            )
            items.append(f"Marked by the MOU for this circle: {mou_marked}.")
        if self.weather_moved:
            moved = ", ".join(
                f"{s.species} {s.version_chance:.0%}"
                f" ({s.chance_without_weather:.0%} without weather)"
                for s in self.weather_moved
            )
            items.append(f"Chances that change most when weather is left out: {moved}.")
        for direction in Direction:
            marked = [m.species for m in self.outlook_marks or () if m.direction is direction]
            if marked:
                names = ", ".join(f"{s.species} ({s.chance:.0%})" for s in marked)
                items.append(f"Irruption outlook for Minnesota, {direction}: {names}.")
        items.append(
            f"Expected species total {self.expected_total:.0f}, against the record of"
            f" {self.record.species} in {self.record.year} and {self.last_count.species} on"
            f" the last count, in {self.last_count.year}."
        )
        return tuple(items)


def discuss_weather(
    this_year: Inputs,
    past: Sequence[CountYear],
    species: Sequence[SpeciesForecast],
    groups: Mapping[str, str],
    rivers: Sequence[LatestDischarge],
    group_totals: Sequence[MeasureTest],
    labels: Mapping[str, str],
) -> WeatherDiscussion:
    """@param past: counts before this year with complete weather, in year order.
    @param rivers: each gauge's latest discharge in the count's window; a gauge with no past
        count day to compare is left out.
    @param group_totals: the group-total tests.
    @param labels: each measure's words, by name.
    """
    weather = [c.inputs for c in past if c.inputs is not None]
    ranks = tuple(rank(condition, this_year, weather) for condition in CONDITIONS)
    by_input = {r.input: r for r in ranks}
    return WeatherDiscussion(
        ranks,
        tuple(river_rank(r) for r in rivers if r.past_discharges),
        freeze_finding(this_year.freezing_degree_days, past, species, groups),
        tuple(
            rule.context for rule in GENERAL_CONTEXT if rule.applies(by_input[rule.context.input])
        ),
        tuple(
            finding
            for group in sorted(WATER_GROUPS)
            if (
                finding := numbers_finding(
                    group,
                    this_year.freezing_degree_days,
                    past,
                    groups,
                    group_totals,
                    labels,
                )
            )
            is not None
        ),
    )


def rank(condition: Condition, this_year: Inputs, past: Sequence[Inputs]) -> Rank:
    """Values are compared as the JSON rounds them, so a tie reads as a tie."""
    value = round(condition.read(this_year), condition.digits)
    values = [(p.count_year, round(condition.read(p), condition.digits)) for p in past]
    below = sum(v < value for _, v in values)
    above = sum(v > value for _, v in values)
    is_low = above > below
    as_extreme = [year for year, v in values if (v <= value if is_low else v >= value)]
    since = max(as_extreme, default=None)
    ranked = Rank(
        condition.name,
        value,
        len(values),
        below,
        len(values) - below - above,
        above,
        since,
        sum(v <= condition.none_up_to for _, v in values),
        third(value, [v for _, v in values]),
        "",
    )
    return replace(
        ranked, text=_rank_text(condition, ranked, values, is_low, condition.read(this_year))
    )


def river_rank(latest: LatestDischarge) -> RiverRank:
    """Discharge compares to the whole cubic foot per second, as the sentence shows it."""
    value = round(latest.discharge_cfs)
    past = [round(v) for v in latest.past_discharges]
    below = sum(v < value for v in past)
    above = sum(v > value for v in past)
    same = len(past) - below - above
    day = latest.observed_on
    if above > below:
        comparison = f"lower than on {above} of {len(past)} past count days"
    elif below:
        comparison = f"higher than on {below} of {len(past)} past count days"
    else:
        comparison = f"the same as on all {len(past)} past count days"
    text = f"{latest.gauge}: {value:,} ft³/s on {day:%B} {day.day}, {comparison}."
    return RiverRank(latest.gauge, day, value, len(past), below, same, above, text)


def third(value: float, values: Collection[float]) -> Third:
    """By mid-rank percentile, so ties split evenly."""
    share = (sum(v < value for v in values) + sum(v == value for v in values) / 2) / len(values)
    if share < 1 / 3:
        return Third.LOW
    return Third.HIGH if share > 2 / 3 else Third.MIDDLE


def freeze_finding(
    freezing_degree_days: float,
    past: Sequence[CountYear],
    species: Sequence[SpeciesForecast],
    groups: Mapping[str, str],
) -> FreezeFinding | None:
    """None unless the weather test passed for a group with waterfowl or gull species, and
    past counts fall both in and out of this year's third."""
    water = frozenset(s for s, group in groups.items() if group in WATER_GROUPS)
    fitted = [s for s in species if s.species in water and s.source is not ChanceSource.FOUND_RATE]
    fitted_names = frozenset(s.species for s in fitted)
    using_weather = sum(s.source is ChanceSource.WEATHER for s in fitted)
    if not using_weather:
        return None
    counts = [(c, round(c.inputs.freezing_degree_days, 1)) for c in past if c.inputs is not None]
    values = [v for _, v in counts]
    this_third = third(round(freezing_degree_days, 1), values)
    similar = [(c, v) for c, v in counts if third(v, values) is this_third]
    other = [c for c, v in counts if third(v, values) is not this_third]
    if not similar or not other:
        return None
    found_similar = round(fmean(len(c.found & fitted_names) for c, _ in similar), 2)
    found_other = round(fmean(len(c.found & fitted_names) for c in other), 2)
    low, high = min(v for _, v in similar), max(v for _, v in similar)
    passed = tuple(sorted({groups[s.species] for s in fitted if s.source is ChanceSource.WEATHER}))
    verb = "uses" if using_weather == 1 else "use"
    text = (
        f"{_similar_counts(this_third, len(similar), low, high)}, counters found"
        f" {found_similar:.1f} of {len(fitted)} waterfowl and gull species on average,"
        f" against {found_other:.1f} in the other {len(other)}. The {len(fitted)} leave out"
        " species found nearly every year or rarely. Counts also changed over the decades, so"
        " this is not the weather's effect alone. In past counts, weather predicted which"
        f" {_joined(list(passed))} were found better than the same weather shuffled at random"
        f" did, so {using_weather} of the {len(fitted)} {verb} this year's weather here."
    )
    return FreezeFinding(
        len(similar),
        low,
        high,
        found_similar,
        len(other),
        found_other,
        len(fitted),
        using_weather,
        passed,
        text,
    )


def numbers_finding(
    group: str,
    freezing_degree_days: float,
    past: Sequence[CountYear],
    groups: Mapping[str, str],
    group_totals: Sequence[MeasureTest],
    labels: Mapping[str, str],
) -> NumbersFinding | None:
    """None unless past counts fall both in and out of this year's freezing third.

    @param group: a species group; its total adds up the species `groups` lists in it.
    """
    members = frozenset(s for s, g in groups.items() if g == group)
    counts = [
        (
            round(c.inputs.freezing_degree_days, 1),
            sum(n for s, n in c.numbers.items() if s in members),
        )
        for c in past
        if c.inputs is not None
    ]
    values = [v for v, _ in counts]
    if not values:
        return None
    this_third = third(round(freezing_degree_days, 1), values)
    similar = [(v, total) for v, total in counts if third(v, values) is this_third]
    other = [total for v, total in counts if third(v, values) is not this_third]
    if not similar or not other:
        return None
    low, high = min(v for v, _ in similar), max(v for v, _ in similar)
    median_similar = float(median(total for _, total in similar))
    median_other = float(median(other))
    passed = tuple(t.measure for t in group_totals if t.group == group and t.passes)
    names = [MEASURE_WORDS.get(m, labels.get(m, m)) for m in passed]
    each, its = ("each ", "their") if len(names) > 1 else ("", "its")
    verdict = (
        f"In past counts, {_joined(names)} {each}predicted total {group} better than {its}"
        " values shuffled at random did."
        if passed
        else f"In past counts, nothing tested predicted total {group} better than the same"
        " values shuffled at random did."
    )
    text = (
        f"{_similar_counts(this_third, len(similar), low, high)}, counters tallied a median of"
        f" {median_similar:,.0f} {group}, against {median_other:,.0f} in the other {len(other)}."
        f" Counts also changed over the decades, so this is not the weather's effect alone."
        f" {verdict}"
    )
    return NumbersFinding(
        group,
        len(similar),
        low,
        high,
        median_similar,
        len(other),
        median_other,
        passed,
        text,
    )


def _joined(words: Sequence[str]) -> str:
    if len(words) < 3:
        return " and ".join(words)
    return f"{', '.join(words[:-1])}, and {words[-1]}"


def _similar_counts(this_third: Third, counts: int, low: float, high: float) -> str:
    span = f"{low:.0f} to {high:.0f}"
    if this_third is Third.MIDDLE:
        return f"In the {counts} past counts in the middle third for freezing degree-days ({span})"
    mildest_or_coldest = "mildest" if this_third is Third.LOW else "coldest"
    return f"In the {counts} {mildest_or_coldest} past counts (freezing degree-days {span})"


def note(
    species: Sequence[SpeciesForecast],
    sightings: RecentSightings | None,
    past_found: Mapping[int, frozenset[str]],
    expected_total: float,
    outlook: IrruptionOutlook | None,
    mou_statuses: Mapping[str, MouStatus],
) -> WorthNoting:
    """@param past_found: species found by count year, for every count before this year.
    @param outlook: this season's irruption outlook; None when the season has none.
    @param mou_statuses: each species' latest MOU mark; empty when the circle has none.
    """
    totals = [PastTotal(year, len(found)) for year, found in sorted(past_found.items())]
    return WorthNoting(
        seen_but_unlikely=None
        if sightings is None
        else tuple(s for s in species if s.band in LOW_BANDS and s.species in sightings.species),
        not_on_past_counts=None
        if sightings is None
        else _not_on_past_counts(sightings, past_found.values()),
        mou_marks=_mou_marks(species, mou_statuses, past_found.values()) if mou_statuses else None,
        past_counts=len(past_found),
        weather_moved=_weather_moved(species),
        outlook_marks=None
        if outlook is None
        else tuple(
            OutlookMark(s, outlook.directions[s.species])
            for s in species
            if s.species in outlook.directions
        ),
        expected_total=expected_total,
        record=max(totals, key=lambda t: (t.species, -t.year)),
        last_count=totals[-1],
    )


def _not_on_past_counts(
    sightings: RecentSightings, past_found: Collection[frozenset[str]]
) -> tuple[str, ...]:
    found = frozenset().union(*past_found)
    return tuple(
        name
        for name in sightings.unmatched
        if name not in found and not any(mark in name for mark in NOT_ONE_SPECIES)
    )


def _mou_marks(
    species: Sequence[SpeciesForecast],
    statuses: Mapping[str, MouStatus],
    past_found: Collection[frozenset[str]],
) -> tuple[MouMark, ...]:
    """Species shown in the forecast's tables whose latest mark is rare or first."""
    return tuple(
        MouMark(s, statuses[s.species], sum(s.species in found for found in past_found))
        for s in species
        if s.band is not Band.UNLIKELY and statuses.get(s.species) in LISTED_MOU_STATUS_TEXT
    )


def _weather_moved(species: Sequence[SpeciesForecast]) -> tuple[SpeciesForecast, ...]:
    moved = [
        s
        for s in species
        if s.source is ChanceSource.WEATHER
        and abs(s.version_chance - s.chance_without_weather) >= MOVED_MIN
    ]
    moved.sort(key=lambda s: (-abs(s.version_chance - s.chance_without_weather), s.species))
    return tuple(moved[:MOVED_TOP])


def snow_amount(depth_in: float) -> str:
    """The depth in parentheses, for a depth that reads as no snow; empty at 0."""
    if depth_in <= 0:
        return ""
    return " (a trace)" if depth_in < TRACE_IN else f" ({depth_in:.1f} in)"


def _rank_text(
    condition: Condition,
    ranked: Rank,
    values: Sequence[tuple[int, float]],
    is_low: bool,
    unrounded: float,
) -> str:
    """@param unrounded: this year's value before rounding, so a trace still shows."""
    total = ranked.past_counts
    if condition.zero is not None and ranked.value <= condition.none_up_to:
        amount = snow_amount(unrounded) if condition.none_up_to else ""
        also_none = ranked.counts_with_none
        if not also_none:
            return f"{condition.zero}{amount}, unlike any of {total} past counts."
        return f"{condition.zero}{amount}, as in {also_none} of {total} past counts."
    comparative, beaten, superlative = (
        (condition.lower, ranked.above, condition.lowest)
        if is_low
        else (condition.higher, ranked.below, condition.highest)
    )
    since = ranked.as_extreme_since
    if since is None:
        clause = f", {superlative} of any past count"
    elif sum(year > since for year, _ in values) >= SINCE_MIN_COUNTS_AFTER:
        clause = f", {superlative} since {since}"
    else:
        clause = ""
    label = condition.label.format(ranked.value)
    return f"{label}: {comparative} {beaten} of {total} past counts{clause}."
