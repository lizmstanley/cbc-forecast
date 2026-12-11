from collections.abc import Sequence
from dataclasses import dataclass

from cbc_forecast.cbc_results.load import ResultsSource

EXTRA_COUNTERS = 10
COUNTERS_SOURCES = {
    ResultsSource.MOU: "the MOU's published CBC results",
    ResultsSource.AUDUBON: "the compiler's Audubon CBC data",
    ResultsSource.FILE: "the compiler's own count files",
}


@dataclass(frozen=True)
class Turnout:
    """What this year's counters mean for the count, from the forecast's own chances and
    numbers predicted again with only the counters changed.

    @param extra_species: the expected species total with `EXTRA_COUNTERS` more counters,
        minus this year's.
    @param extra_birds: the summed typical numbers of the species with a number, the same way.
    @param species_above_average_turnout: this year's expected species total minus the total
        at the past counts' average counters.
    """

    counters: int
    counters_set: bool
    past_counts: int
    past_low: int
    past_high: int
    past_average: float
    extra_species: float
    extra_birds: float
    species_above_average_turnout: float

    def text(self, count_sources: Sequence[ResultsSource]) -> str:
        """@param count_sources: where the circle's counts, and so its counters, come from."""
        expected = (
            "set for this forecast" if self.counters_set else "the average of the last 5 counts"
        )
        return (
            f"Expect about {self.counters} counters, {expected}. The {self.past_counts} past"
            f" counts with full weather had {self.past_low} to {self.past_high},"
            f" {self.past_average:.0f} on average. Going by those counts, {EXTRA_COUNTERS} more"
            " counters this year, with the same weather, would find"
            f" {_change(self.extra_species, 'species', 1)} and"
            f" {_change(self.extra_birds, 'birds', 0)} of the species given a number. At"
            f" {self.counters} counters, the expected species total is"
            f" {_compared_with_average(self.species_above_average_turnout)} at an average"
            " turnout. Counters per year come from"
            f" {' and '.join(COUNTERS_SOURCES[s] for s in count_sources)}."
        )


def _change(value: float, unit: str, digits: int) -> str:
    size = round(abs(value), digits)
    if size == 0:
        return f"about the same number of {unit}"
    more_or_fewer = "more" if value > 0 else "fewer"
    return f"about {size:,.{digits}f} {more_or_fewer} {unit}"


def _compared_with_average(value: float) -> str:
    size = round(abs(value), 1)
    if size == 0:
        return "about the same as"
    above_or_below = "above" if value > 0 else "below"
    return f"about {size:.1f} species {above_or_below} the total"
