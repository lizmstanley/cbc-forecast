"""Two `pooled_fit.json` files compared year by year on the version a forecast ships."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cbc_forecast.pooled.table import EFFORT_TERMS

DRAWS = 10_000
SEED = 20250205
RANGE = (0.025, 0.975)
FAMILIES = ("chances", "numbers")
FLAGGED_GROUPS = frozenset({"gulls", "waterfowl"})
FLAGGED_TERM_PREFIX = "snow_"


class PooledFileError(Exception):
    """A `pooled_fit.json` lacks a field the comparison reads, as one from before per-year
    scores does."""

    def __init__(self, path: Path, field: str) -> None:
        super().__init__(f"compare-pooled: {path} has no {field}; rerun pooled-fit")
        self.path = path
        self.field = field


class MismatchedYearsError(Exception):
    """The two files scored different held-out years, so their years can't be paired."""

    def __init__(self, family: str, base: frozenset[int], run: frozenset[int]) -> None:
        super().__init__(
            f"compare-pooled: the {family} scores cover different years:"
            f" {sorted(base ^ run)} are in only one file"
        )
        self.family = family
        self.base = base
        self.run = run


class MismatchedCircleError(Exception):
    """The two files scored different circles, so their years can't be paired."""

    def __init__(self, base: str, run: str) -> None:
        super().__init__(f"compare-pooled: one file scored circle {base} and the other {run}")
        self.base = base
        self.run = run


class MismatchedSpeciesError(Exception):
    """The two files scored a different number of species, so a year's score means a
    different thing in each."""

    def __init__(self, family: str, base: int, run: int) -> None:
        super().__init__(
            f"compare-pooled: the {family} scores cover {base} species in one file and {run}"
            " in the other"
        )
        self.family = family
        self.base = base
        self.run = run


@dataclass(frozen=True)
class FamilyComparison:
    """One model's held-out scores with forecast stand-ins, each file at its own forecast
    strength. Lower is better.

    @param mean_difference: the mean over held-out years of the run's score minus the base's.
    @param low: the bootstrap range's low end for `mean_difference`.
    @param high: its high end.
    """

    base_score: float
    run_score: float
    years: int
    mean_difference: float
    low: float
    high: float


@dataclass(frozen=True)
class EffectChange:
    """A gull, waterfowl, or snow weather effect clear in the base file that isn't clear the
    same way in the run.

    @param run_effect: the run's effect, or None when it isn't clear there.
    """

    family: str
    species: str
    term: str
    base_effect: float
    run_effect: float | None


@dataclass(frozen=True)
class Comparison:
    chances: FamilyComparison
    numbers: FamilyComparison
    changes: tuple[EffectChange, ...]

    @property
    def is_run_better(self) -> bool:
        """The numbers range stays below zero and the chances score is no worse. Chances
        weigh the mean difference over years, since the stored totals are rounded."""
        return self.numbers.high < 0 and self.chances.mean_difference <= 0


def compare_files(base: Path, run: Path, groups: Mapping[str, str]) -> Comparison:
    return compare(_load(base), _load(run), groups)


def compare(
    base: Mapping[str, Any], run: Mapping[str, Any], groups: Mapping[str, str]
) -> Comparison:
    if base["circle"] != run["circle"]:
        raise MismatchedCircleError(base["circle"], run["circle"])
    return Comparison(
        chances=compare_family(base, run, "chances"),
        numbers=compare_family(base, run, "numbers"),
        changes=tuple(
            change for family in FAMILIES for change in effect_changes(base, run, family, groups)
        ),
    )


def compare_family(
    base: Mapping[str, Any], run: Mapping[str, Any], family: str
) -> FamilyComparison:
    if base[family]["species"] != run[family]["species"]:
        raise MismatchedSpeciesError(family, base[family]["species"], run[family]["species"])
    base_years = _forecast_year_scores(base, family)
    run_years = _forecast_year_scores(run, family)
    if base_years.keys() != run_years.keys():
        raise MismatchedYearsError(family, frozenset(base_years), frozenset(run_years))
    differences = np.array([run_years[y] - base_years[y] for y in sorted(base_years)])
    low, high = bootstrap_range(differences)
    return FamilyComparison(
        base_score=base["forecast"][family]["scores"]["stand_ins"],
        run_score=run["forecast"][family]["scores"]["stand_ins"],
        years=len(differences),
        mean_difference=float(differences.mean()),
        low=low,
        high=high,
    )


def bootstrap_range(differences: np.ndarray[Any, np.dtype[np.float64]]) -> tuple[float, float]:
    """The range of the mean difference over years drawn with replacement, from a fixed seed
    so a rerun gives the same range."""
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(differences), size=(DRAWS, len(differences)))
    low, high = np.quantile(differences[draws].mean(axis=1), RANGE)
    return float(low), float(high)


def effect_changes(
    base: Mapping[str, Any], run: Mapping[str, Any], family: str, groups: Mapping[str, str]
) -> list[EffectChange]:
    """Each gull, waterfowl, or snow weather effect clear in the base that the run loses or
    flips. Effort effects are left out: the regions test asks whether weather slopes move."""
    run_clear = {(e["species"], e["term"]): e["effect"] for e in run[family]["clear_effects"]}
    changes = []
    for effect in base[family]["clear_effects"]:
        if not _is_flagged(effect["species"], effect["term"], groups):
            continue
        run_effect = run_clear.get((effect["species"], effect["term"]))
        if run_effect is not None and (run_effect > 0) == (effect["effect"] > 0):
            continue
        changes.append(
            EffectChange(family, effect["species"], effect["term"], effect["effect"], run_effect)
        )
    return changes


def report_lines(comparison: Comparison) -> list[str]:
    families = (("chances", comparison.chances), ("numbers", comparison.numbers))
    lines = [
        f"{name} with stand-ins: base {c.base_score:.4f}, run {c.run_score:.4f}; run minus base"
        f" over {c.years} years: mean {c.mean_difference:+.4f}, {RANGE[1] - RANGE[0]:.0%} range"
        f" {c.low:+.4f} to {c.high:+.4f}"
        for name, c in families
    ]
    lines.append(f"run beats base: {'yes' if comparison.is_run_better else 'no'}")
    lines.append(
        f"gull, waterfowl, and snow weather effects clear in base that the run loses or flips:"
        f" {len(comparison.changes)}"
    )
    lines.extend(
        f"  {c.family} {c.species} {c.term}: base {c.base_effect:+.4f}, run"
        f" {'not clear' if c.run_effect is None else f'{c.run_effect:+.4f}'}"
        for c in comparison.changes
    )
    return lines


def _is_flagged(species: str, term: str, groups: Mapping[str, str]) -> bool:
    if term in EFFORT_TERMS:
        return False
    return groups.get(species) in FLAGGED_GROUPS or term.startswith(FLAGGED_TERM_PREFIX)


def _forecast_year_scores(summary: Mapping[str, Any], family: str) -> dict[int, float]:
    """Each held-out year's score of the version fed forecast stand-ins at the forecast
    strength, the version a forecast ships."""
    strength = summary["forecast"][family]["strength"]
    by_year = summary[family]["year_scores"][f"stand_ins_{strength:g}"]
    return {int(year): score for year, score in by_year.items()}


def _load(path: Path) -> dict[str, Any]:
    summary: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    for family in FAMILIES:
        if not summary.get(family, {}).get("year_scores"):
            raise PooledFileError(path, f"{family}.year_scores")
    return summary
