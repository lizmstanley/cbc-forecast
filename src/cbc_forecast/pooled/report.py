import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cbc_forecast.cbc_results.download import Cutoff
from cbc_forecast.forecast.report import AUDUBON_CREDIT, AUDUBON_SOURCE
from cbc_forecast.pooled.fit import MIN_CIRCLE_COUNTS, OPEN_COUNTRY_TERM, SNOW_TERM, make_fold
from cbc_forecast.pooled.forecast_model import raised_stand_ins, scores, ships
from cbc_forecast.pooled.ice import ICE_INPUTS
from cbc_forecast.pooled.iemre import CREDIT as IEMRE_CREDIT
from cbc_forecast.pooled.open_country import OPEN_COUNTRY_CLASSES, OpenCountry
from cbc_forecast.pooled.stand_in_checks import StandInChecks
from cbc_forecast.pooled.table import RegionTable
from cbc_forecast.pooled.validate import (
    BORDERLINE_FOUND,
    FALSE_DISCOVERY_RATE,
    Effect,
    FamilyResult,
    PooledResult,
    borderline,
    forecast_strength,
    regional_effects,
    stand_in_version,
)

RESULTS_FILE = "pooled_fit.json"
DIGITS = 4
LAND_COVER_SOURCE = "Annual NLCD land cover, MRLC (https://www.mrlc.gov)"


def write_pooled_results(
    out: Path,
    result: PooledResult,
    table: RegionTable,
    regions: Sequence[str],
    cutoffs: Mapping[str, Cutoff],
    groups: Mapping[str, str],
    checks: StandInChecks,
    open_country: OpenCountry | None,
) -> Path:
    """Writes summary scores, effect sizes, and stand-in errors only: no count's own values.

    @param open_country: the circles' open-country shares, for a fit with the snow depth by
        open country interaction.
    """
    out.mkdir(parents=True, exist_ok=True)
    path = out / RESULTS_FILE
    summary = pooled_summary(result, table, regions, cutoffs, groups, checks, open_country)
    path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    return path


def pooled_summary(
    result: PooledResult,
    table: RegionTable,
    regions: Sequence[str],
    cutoffs: Mapping[str, Cutoff],
    groups: Mapping[str, str],
    checks: StandInChecks,
    open_country: OpenCountry | None = None,
) -> dict[str, Any]:
    return {
        "source": AUDUBON_SOURCE,
        "credit": AUDUBON_CREDIT,
        "circle": result.circle,
        "regions": sorted(regions),
        "north_of": {
            region: {"latitude": c.north_of, "circles_left_out": len(c.left_out)}
            for region, c in sorted(cutoffs.items())
        },
        "region": _region(table),
        "terms": list(table.terms),
        "circle_counts_scored": len(result.chances.years),
        "years_scored": [min(result.chances.years), max(result.chances.years)]
        if result.chances.years
        else None,
        "false_discovery_rate": FALSE_DISCOVERY_RATE,
        "input_spread": _rounded(result.spread),
        "chances": _family(result.chances, groups)
        | {
            "borderline": {
                "found_on_counts": list(BORDERLINE_FOUND),
                **_scores(result.chances, borderline(result)),
            }
        },
        "numbers": _family(result.numbers, groups),
        "when_found": _when_found(result) if result.numbers.years else None,
        "forecast": _forecast(result, checks),
        "open_country": None
        if open_country is None
        else _open_country(result, table, open_country),
    }


def _open_country(
    result: PooledResult, table: RegionTable, open_country: OpenCountry
) -> dict[str, Any]:
    """The open-country shares, and each species' snow depth effect and its interaction."""
    shares = [open_country.shares[c] for c in table.codes if c in open_country.shares]
    return {
        "source": LAND_COVER_SOURCE,
        "year": open_country.year,
        "nlcd_classes": sorted(OPEN_COUNTRY_CLASSES),
        "circles": len(table.codes),
        "circles_with_share": len(shares),
        "region_mean": round(float(np.mean(shares)), DIGITS) if shares else None,
        "circle_share": _finite(open_country.shares.get(result.circle, math.nan)),
        **{
            name: _snow_effects(regional_effects(family))
            for name, family in (("chances", result.chances), ("numbers", result.numbers))
        },
    }


def _snow_effects(effects: Sequence[Effect]) -> dict[str, dict[str, Any]]:
    """By species, its snow depth effect and that effect's change per unit of open-country
    share."""
    by_species: dict[str, dict[str, Any]] = {}
    for e in effects:
        if e.term in (SNOW_TERM, OPEN_COUNTRY_TERM):
            by_species.setdefault(e.species, {})[e.term] = {
                "effect": round(e.effect, DIGITS),
                "standard_error": round(e.standard_error, DIGITS),
                "adjusted_p_value": round(e.adjusted_p_value, DIGITS),
            }
    return by_species


def _forecast(result: PooledResult, checks: StandInChecks) -> dict[str, Any]:
    """The pooled fit as a forecast would run it: one strength per model, the held-out scores
    with forecast stand-ins, and how far each stand-in was from what the counters recorded."""
    return {
        "ships": ships(result),
        **{
            name: {
                "strength": forecast_strength(family),
                "scores": _rounded(scores(family)) if family.years else None,
            }
            for name, family in (("chances", result.chances), ("numbers", result.numbers))
        },
        "stand_ins": {name: _rounded_fields(asdict(c)) for name, c in checks.terms.items()},
        "conditions": {name: asdict(c) for name, c in checks.levels.items()},
        "wind_direction": None if checks.direction is None else asdict(checks.direction),
        "water_ice": {
            "inputs": list(ICE_INPUTS),
            "source": IEMRE_CREDIT,
            **{
                name: {
                    "counts": c.counts,
                    "mean_only": _finite(c.mean_only),
                    "usual_level_only": _finite(c.usual_only),
                    "estimates": _rounded(c.estimates),
                    "form": None if c.best is None else c.best.name,
                    "is_estimable": c.is_estimable,
                }
                for name, c in checks.ice.items()
            },
        },
    }


def _when_found(result: PooledResult) -> dict[str, Any]:
    """The number when found with forecast stand-ins, scored on the held-out counts that found
    each species as the mean over species of each one's mean squared error of
    log(number + 1), next to the number over every count and to dividing it through by the
    pooled chance. Dividing through is scored only on the species with a pooled chance, with
    the found-only fit on the same species beside it."""
    found, numbers, chances = result.when_found, result.numbers, result.chances
    actual = found.actual
    overall = numbers.versions[stand_in_version(forecast_strength(numbers))]
    found_only = found.versions[stand_in_version(forecast_strength(found))]
    raised = raised_stand_ins(result)
    both = [s for s in numbers.species if s in chances.species]
    columns = [numbers.species.index(s) for s in both]
    chance = chances.versions[stand_in_version(forecast_strength(chances))][
        :, [chances.species.index(s) for s in both]
    ]
    return {
        "strength": forecast_strength(found),
        "held_out_counts_found": int(np.sum(~np.isnan(actual))),
        "held_out_counts_raised": int(np.sum(~np.isnan(actual) & (found_only < overall))),
        "scores": _rounded(
            {
                "number_over_every_count": _found_score(actual, overall),
                "found_only": _found_score(actual, found_only),
                "found_only_raised": _found_score(actual, raised),
            }
        ),
        "with_pooled_chance": {
            "species": len(both),
            "scores": _rounded(
                {
                    "divided_through": _found_score(
                        actual[:, columns], overall[:, columns] / chance
                    ),
                    "found_only_raised": _found_score(actual[:, columns], raised[:, columns]),
                }
            )
            if both
            else None,
        },
    }


def _found_score(actual: NDArray[np.float64], predicted: NDArray[np.float64]) -> float:
    """Mean over species of each one's mean squared error on the years with an actual value."""
    return float(np.mean(np.nanmean((predicted - actual) ** 2, axis=0)))


def _rounded_fields(values: Mapping[str, Any]) -> dict[str, Any]:
    return {k: _finite(v) if isinstance(v, float) else v for k, v in values.items()}


def _finite(value: float) -> float | None:
    """Rounded, or None for a check with too few counts: JSON has no NaN."""
    return round(value, DIGITS) if math.isfinite(value) else None


def _region(table: RegionTable) -> dict[str, Any]:
    """The circles with enough fitted counts to enter a regional fit, and those counts."""
    fitted = make_fold(table, None).fitted
    per_circle = np.bincount(table.circle[fitted], minlength=len(table.codes))
    kept = per_circle >= MIN_CIRCLE_COUNTS
    regions = np.array(table.regions)
    years = table.year[fitted & kept[table.circle]]
    return {
        "circles": int(kept.sum()),
        "counts": int(per_circle[kept].sum()),
        "by_region": {
            region: {
                "circles": int((kept & (regions == region)).sum()),
                "counts": int(per_circle[kept & (regions == region)].sum()),
            }
            for region in sorted(set(table.regions))
        },
        "years": [int(years.min()), int(years.max())] if years.size else None,
    }


def _family(result: FamilyResult, groups: Mapping[str, str]) -> dict[str, Any]:
    species = np.array(result.species)
    effects = regional_effects(result)
    return {
        **_scores(result, None),
        "year_scores": {
            v: {str(year): round(score, DIGITS) for year, score in result.year_scores(v).items()}
            for v in ("history", *result.versions)
        }
        if result.species
        else None,
        "groups": {
            group: _scores(result, np.array([_group(groups, s) == group for s in species]))
            for group in sorted({_group(groups, s) for s in species})
        },
        "nested_strengths": {
            f"{strength:g}": result.chosen.count(strength)
            for strength in sorted(set(result.chosen))
        },
        "regional_fits": {
            "circles_median": median(result.circles) if result.circles else None,
            "circles_range": [min(result.circles), max(result.circles)] if result.circles else None,
            "counts_median": median(result.rows) if result.rows else None,
        },
        "effects": {
            term: _term_summary([e for e in effects if e.term == term])
            for term in dict.fromkeys(t for terms in result.terms for t in terms)
        },
        "clear_effects": [
            {
                "species": e.species,
                "term": e.term,
                "effect": round(e.effect, DIGITS),
                "standard_error": round(e.standard_error, DIGITS),
                "adjusted_p_value": round(e.adjusted_p_value, DIGITS),
            }
            for e in effects
            if e.is_clear
        ],
    }


def _scores(result: FamilyResult, species: NDArray[np.bool_] | None) -> dict[str, Any]:
    """Each version's score; null with no species to score, since JSON has no NaN."""
    count = int(len(result.species) if species is None else species.sum())
    versions = ("history", *result.versions)
    return {
        "species": count,
        "scores": {v: round(result.scores(v, species), DIGITS) for v in versions}
        if count and result.years
        else None,
    }


def _group(groups: Mapping[str, str], species: str) -> str:
    return groups.get(species, "ungrouped")


def _term_summary(effects: Sequence[Effect]) -> dict[str, Any]:
    values = [e.effect for e in effects]
    return {
        "species": len(effects),
        "mean_effect": round(float(np.mean(values)), DIGITS),
        "positive": sum(v > 0 for v in values),
        "negative": sum(v < 0 for v in values),
        "clear_positive": sum(e.is_clear and e.effect > 0 for e in effects),
        "clear_negative": sum(e.is_clear and e.effect < 0 for e in effects),
    }


def _rounded(values: Mapping[str, float]) -> dict[str, float]:
    return {k: round(v, DIGITS) for k, v in values.items()}
