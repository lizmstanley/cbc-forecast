import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cbc_forecast.forecast.report import AUDUBON_CREDIT, AUDUBON_SOURCE
from cbc_forecast.pooled.fit import MIN_CIRCLE_COUNTS, make_fold
from cbc_forecast.pooled.table import RegionTable
from cbc_forecast.pooled.validate import (
    BORDERLINE_FOUND,
    FALSE_DISCOVERY_RATE,
    Effect,
    FamilyResult,
    PooledResult,
    borderline,
    regional_effects,
)

RESULTS_FILE = "pooled_fit.json"
DIGITS = 4


def write_pooled_results(
    out: Path,
    result: PooledResult,
    table: RegionTable,
    regions: Sequence[str],
    groups: Mapping[str, str],
) -> Path:
    """Writes summary scores and effect sizes only: no count's own values."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / RESULTS_FILE
    summary = pooled_summary(result, table, regions, groups)
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def pooled_summary(
    result: PooledResult, table: RegionTable, regions: Sequence[str], groups: Mapping[str, str]
) -> dict[str, Any]:
    return {
        "source": AUDUBON_SOURCE,
        "credit": AUDUBON_CREDIT,
        "circle": result.circle,
        "regions": sorted(regions),
        "region": _region(table),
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
    }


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
