from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from enum import StrEnum
from statistics import fmean, median
from typing import Protocol

from cbc_forecast.airport_weather.iem import DAYS_BEFORE
from cbc_forecast.cbc_results.pages import MouStatus
from cbc_forecast.forecast.choose import ChanceSource
from cbc_forecast.forecast.ebird import DAYS_BACK, RecentSightings
from cbc_forecast.forecast.outlook import Direction, IrruptionOutlook
from cbc_forecast.forecast.species import Band, SpeciesForecast
from cbc_forecast.model.data import CountYear, Inputs
from cbc_forecast.model.fit import HISTORY_YEARS, history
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
# Two decimals show a median ratio; under that, 0.00 would read as none.
MIN_SHOWN_RATIO = 0.01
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


class CountWeather(Protocol):
    """A count's weather inputs, as the discussion reads them."""

    @property
    def count_year(self) -> int: ...
    @property
    def low_f(self) -> float: ...
    @property
    def high_f(self) -> float: ...
    @property
    def mean_wind_mph(self) -> float: ...
    @property
    def precip_in(self) -> float: ...
    @property
    def snow_depth_in(self) -> float: ...
    @property
    def freezing_degree_days(self) -> float: ...


@dataclass(frozen=True)
class PastWeather:
    """A past count's weather inputs, from public airport weather."""

    count_year: int
    low_f: float
    high_f: float
    mean_wind_mph: float
    precip_in: float
    snow_depth_in: float
    freezing_degree_days: float

    @classmethod
    def of(cls, inputs: Inputs) -> PastWeather:
        return cls(
            inputs.count_year,
            inputs.low_f,
            inputs.high_f,
            inputs.mean_wind_mph,
            inputs.precip_in,
            inputs.snow_depth_in,
            inputs.freezing_degree_days,
        )


@dataclass(frozen=True)
class FoundInThird:
    """The past counts in one third for freezing degree-days compared with the other past
    counts: how many, the third's span, and the mean number of fitted waterfowl and gull
    species found."""

    similar_counts: int
    similar_low: float
    similar_high: float
    found_similar: float
    other_counts: int
    found_other: float


@dataclass(frozen=True)
class TotalInThird:
    """The past counts in one third for freezing degree-days compared with the other past
    counts: how many, the third's span, and the median of each count's group total over the
    mean group total of the `HISTORY_YEARS` counts before it, as the model's recent history
    takes them. Comparing each count with its own recent counts keeps the decades' rise and
    fall out of the comparison.

    @param similar_compared: the counts in the third with a group total before them, so with a
        ratio; the rest had no count before or none of the group on the counts before.
    """

    similar_counts: int
    similar_low: float
    similar_high: float
    similar_compared: int
    median_ratio_similar: float
    other_counts: int
    other_compared: int
    median_ratio_other: float


@dataclass(frozen=True)
class PastCounts:
    """What the weather discussion needs from the past counts with complete weather.

    @param freeze: by freezing third, the fitted waterfowl and gull species found; a third
        with no past count in it, or with every past count, is absent.
    @param totals: by water group, then freezing third, its totals compared with the counts
        before them, the same way; a third with no ratio in it or out of it is also absent.
    """

    weather: tuple[PastWeather, ...]
    freeze: Mapping[Third, FoundInThird]
    totals: Mapping[str, Mapping[Third, TotalInThird]]

    @classmethod
    def of(
        cls, past: Sequence[CountYear], fitted: Collection[str], groups: Mapping[str, str]
    ) -> PastCounts:
        """@param past: counts before the year, in year order.
        @param fitted: the species the chance model fits.
        """
        weather = [(c, c.inputs) for c in past if c.inputs is not None]
        freezing = [round(inputs.freezing_degree_days, 1) for _, inputs in weather]
        water = frozenset(s for s in fitted if groups.get(s) in WATER_GROUPS)
        found = [len(c.found & water) for c, _ in weather]
        return cls(
            tuple(PastWeather.of(inputs) for _, inputs in weather),
            {
                t: FoundInThird(
                    len(similar),
                    min(freezing[i] for i in similar),
                    max(freezing[i] for i in similar),
                    round(fmean(found[i] for i in similar), 2),
                    len(other),
                    round(fmean(found[i] for i in other), 2),
                )
                for t, similar, other in _thirds(freezing)
            },
            {
                group: _group_totals(group, past, weather, freezing, groups)
                for group in sorted(WATER_GROUPS)
            },
        )


def _thirds(values: Sequence[float]) -> list[tuple[Third, list[int], list[int]]]:
    """Each third with past counts both in and out of it: the indexes of the values in it and
    of the others."""
    thirds = [third(v, values) for v in values]
    split = []
    for t in Third:
        similar = [i for i, value_third in enumerate(thirds) if value_third is t]
        other = [i for i, value_third in enumerate(thirds) if value_third is not t]
        if similar and other:
            split.append((t, similar, other))
    return split


def _group_totals(
    group: str,
    past: Sequence[CountYear],
    weather: Sequence[tuple[CountYear, Inputs]],
    freezing: Sequence[float],
    groups: Mapping[str, str],
) -> dict[Third, TotalInThird]:
    """@param past: every count before the year, in year order, with or without weather."""
    members = frozenset(s for s, g in groups.items() if g == group)

    def total(count: CountYear) -> int:
        return sum(n for s, n in count.numbers.items() if s in members)

    ratios = [
        _ratio_to_history(total(c), [total(h) for h in history(past, c.year)]) for c, _ in weather
    ]
    found: dict[Third, TotalInThird] = {}
    for t, similar, other in _thirds(freezing):
        similar_ratios = [r for i in similar if (r := ratios[i]) is not None]
        other_ratios = [r for i in other if (r := ratios[i]) is not None]
        if not similar_ratios or not other_ratios:
            continue
        found[t] = TotalInThird(
            len(similar),
            min(freezing[i] for i in similar),
            max(freezing[i] for i in similar),
            len(similar_ratios),
            round(median(similar_ratios), 2),
            len(other),
            len(other_ratios),
            round(median(other_ratios), 2),
        )
    return found


def _ratio_to_history(total: int, before: Sequence[int]) -> float | None:
    """None without a count before, or with none of the group on the counts before, where no
    ratio exists."""
    if not before or not any(before):
        return None
    return total / fmean(before)


@dataclass(frozen=True)
class Condition:
    """How one weather input reads in a sentence.

    `label` is a format string for the value; `zero` opens the sentence when the value is at
    most `none_up_to`.
    """

    name: str
    read: Callable[[CountWeather], float]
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
    """This year's value of one input compared with the past counts.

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
    this year's third for freezing degree-days, compared with the other past counts, and how
    many of them take the weather model's chance.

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
    """A gauge's latest discharge before the count compared with its discharge on past count
    days."""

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
    """A water group's total individuals on past counts in this year's freezing third, each
    compared with the counts before it as `TotalInThird` gives it, compared with the other
    counts, and the measures that beat chance for that total.

    @param passed: the names of the measures whose group-total test passed.
    """

    group: str
    similar_counts: int
    freezing_degree_days_low: float
    freezing_degree_days_high: float
    similar_compared: int
    median_ratio_similar: float
    other_counts: int
    other_compared: int
    median_ratio_other: float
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
class FoundHistory:
    """What worth noting needs from the past counts.

    @param counts: how many past counts there were.
    @param record: the first count to find the most species.
    @param years_found: how many past counts found each species, by name.
    """

    counts: int
    record: PastTotal
    last_count: PastTotal
    years_found: Mapping[str, int]

    @classmethod
    def of(cls, past_found: Mapping[int, frozenset[str]]) -> FoundHistory:
        """@param past_found: species found by count year, for every count before the year;
        at least one.
        """
        totals = [PastTotal(year, len(found)) for year, found in sorted(past_found.items())]
        return cls(
            len(past_found),
            max(totals, key=lambda t: (t.species, -t.year)),
            totals[-1],
            dict(sorted(Counter(s for found in past_found.values() for s in found).items())),
        )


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
            f"Expected species total {self.expected_total:.0f}, compared with the record of"
            f" {self.record.species} in {self.record.year} and {self.last_count.species} on"
            f" the last count, in {self.last_count.year}."
        )
        return tuple(items)


def discuss_weather(
    this_year: Inputs,
    past: PastCounts,
    species: Sequence[SpeciesForecast],
    groups: Mapping[str, str],
    rivers: Sequence[LatestDischarge],
    group_totals: Sequence[MeasureTest],
    labels: Mapping[str, str],
) -> WeatherDiscussion:
    """@param rivers: each gauge's latest discharge in the count's window; a gauge with no past
        count day to compare is left out.
    @param group_totals: the group-total tests.
    @param labels: each measure's words, by name.
    """
    ranks = tuple(rank(condition, this_year, past.weather) for condition in CONDITIONS)
    by_input = {r.input: r for r in ranks}
    freezing = [round(w.freezing_degree_days, 1) for w in past.weather]
    this_third = third(round(this_year.freezing_degree_days, 1), freezing) if freezing else None
    return WeatherDiscussion(
        ranks,
        tuple(river_rank(r) for r in rivers if r.past_discharges),
        freeze_finding(this_third, past.freeze, species, groups),
        tuple(
            rule.context for rule in GENERAL_CONTEXT if rule.applies(by_input[rule.context.input])
        ),
        tuple(
            finding
            for group in sorted(WATER_GROUPS)
            if (
                finding := numbers_finding(
                    group, this_third, past.totals[group], group_totals, labels
                )
            )
            is not None
        ),
    )


def rank(condition: Condition, this_year: CountWeather, past: Sequence[CountWeather]) -> Rank:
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
    this_third: Third | None,
    thirds: Mapping[Third, FoundInThird],
    species: Sequence[SpeciesForecast],
    groups: Mapping[str, str],
) -> FreezeFinding | None:
    """None unless the weather test passed for a group with waterfowl or gull species, and
    past counts fall both in and out of this year's third.

    @param this_third: this year's freezing third among the past counts; None without any.
    """
    water = frozenset(s for s, group in groups.items() if group in WATER_GROUPS)
    fitted = [s for s in species if s.species in water and s.source is not ChanceSource.FOUND_RATE]
    using_weather = sum(s.source is ChanceSource.WEATHER for s in fitted)
    if not using_weather or this_third is None or this_third not in thirds:
        return None
    in_third = thirds[this_third]
    passed = tuple(sorted({groups[s.species] for s in fitted if s.source is ChanceSource.WEATHER}))
    verb = "uses" if using_weather == 1 else "use"
    similar, other = in_third.found_similar, in_third.found_other
    text = (
        f"{_span(this_third, in_third)}, counters found {similar:.1f} of {len(fitted)} waterfowl"
        f" and gull species on average, compared with {other:.1f} in the other"
        f" {in_third.other_counts}. The {len(fitted)} leave out species found nearly every year"
        " or rarely. Counts also changed over the decades, so"
        " this is not the weather's effect alone. In past counts, weather predicted which"
        f" {_joined(list(passed))} were found better than the same weather shuffled at random"
        f" did, so {using_weather} of the {len(fitted)} {verb} this year's weather here."
    )
    return FreezeFinding(
        in_third.similar_counts,
        in_third.similar_low,
        in_third.similar_high,
        in_third.found_similar,
        in_third.other_counts,
        in_third.found_other,
        len(fitted),
        using_weather,
        passed,
        text,
    )


def numbers_finding(
    group: str,
    this_third: Third | None,
    thirds: Mapping[Third, TotalInThird],
    group_totals: Sequence[MeasureTest],
    labels: Mapping[str, str],
) -> NumbersFinding | None:
    """None unless past counts fall both in and out of this year's freezing third.

    @param this_third: this year's freezing third among the past counts; None without any.
    @param thirds: the group's totals by freezing third.
    """
    if this_third is None or this_third not in thirds:
        return None
    in_third = thirds[this_third]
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
    similar = _times(in_third.median_ratio_similar)
    other = _times(in_third.median_ratio_other)
    text = (
        f"{_span(this_third, in_third)}, counters tallied a median of {similar} times as many"
        f" {group} as the average of the counts before each (up to {HISTORY_YEARS}), compared"
        f" with {other} times in the other {in_third.other_counts}. Comparing each count with"
        " the counts just before it keeps slow change over the decades out, but not a sudden"
        " rise or drop in the counts just after it, so this is not the weather's effect alone."
        f"{_left_out(in_third, group)} {verdict}"
    )
    return NumbersFinding(
        group,
        in_third.similar_counts,
        in_third.similar_low,
        in_third.similar_high,
        in_third.similar_compared,
        in_third.median_ratio_similar,
        in_third.other_counts,
        in_third.other_compared,
        in_third.median_ratio_other,
        passed,
        text,
    )


def _times(ratio: float) -> str:
    if ratio < MIN_SHOWN_RATIO:
        return f"under {MIN_SHOWN_RATIO}"
    if ratio >= 10:
        return f"{ratio:,.0f}"
    return f"{ratio:.1f}" if ratio >= 1 else f"{ratio:.2f}"


def _left_out(in_third: TotalInThird, group: str) -> str:
    """The sentence naming the counts with no ratio; empty when every count has one."""
    similar = in_third.similar_counts - in_third.similar_compared
    other = in_third.other_counts - in_third.other_compared
    if not similar and not other:
        return ""
    return (
        f" Left out: {similar} of the {in_third.similar_counts} and {other} of the"
        f" {in_third.other_counts}, with no count before or no {group} on the counts before."
    )


def _joined(words: Sequence[str]) -> str:
    if len(words) < 3:
        return " and ".join(words)
    return f"{', '.join(words[:-1])}, and {words[-1]}"


def _span(this_third: Third, in_third: FoundInThird | TotalInThird) -> str:
    counts = in_third.similar_counts
    span = f"{in_third.similar_low:.0f} to {in_third.similar_high:.0f}"
    if this_third is Third.MIDDLE:
        return f"In the {counts} past counts in the middle third for freezing degree-days ({span})"
    mildest_or_coldest = "mildest" if this_third is Third.LOW else "coldest"
    return f"In the {counts} {mildest_or_coldest} past counts (freezing degree-days {span})"


def note(
    species: Sequence[SpeciesForecast],
    sightings: RecentSightings | None,
    past: FoundHistory,
    expected_total: float,
    outlook: IrruptionOutlook | None,
    mou_statuses: Mapping[str, MouStatus],
) -> WorthNoting:
    """@param outlook: this season's irruption outlook; None when the season has none.
    @param mou_statuses: each species' latest MOU mark; empty when the circle has none.
    """
    return WorthNoting(
        seen_but_unlikely=None
        if sightings is None
        else tuple(s for s in species if s.band in LOW_BANDS and s.species in sightings.species),
        not_on_past_counts=None
        if sightings is None
        else _not_on_past_counts(sightings, past.years_found),
        mou_marks=_mou_marks(species, mou_statuses, past.years_found) if mou_statuses else None,
        past_counts=past.counts,
        weather_moved=_weather_moved(species),
        outlook_marks=None
        if outlook is None
        else tuple(
            OutlookMark(s, outlook.directions[s.species])
            for s in species
            if s.species in outlook.directions
        ),
        expected_total=expected_total,
        record=past.record,
        last_count=past.last_count,
    )


def _not_on_past_counts(
    sightings: RecentSightings, years_found: Mapping[str, int]
) -> tuple[str, ...]:
    return tuple(
        name
        for name in sightings.unmatched
        if name not in years_found and not any(mark in name for mark in NOT_ONE_SPECIES)
    )


def _mou_marks(
    species: Sequence[SpeciesForecast],
    statuses: Mapping[str, MouStatus],
    years_found: Mapping[str, int],
) -> tuple[MouMark, ...]:
    """Species shown in the forecast's tables whose latest mark is rare or first."""
    return tuple(
        MouMark(s, statuses[s.species], years_found.get(s.species, 0))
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
