import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from cbc_forecast.forecast.build import Models
from cbc_forecast.forecast.candidate_report import weather_and_candidates
from cbc_forecast.model.candidates import GAUGES_ICED, REGIONAL_LAKES_FROZEN
from cbc_forecast.model.data import CountYear
from cbc_forecast.model.numbers import number_species
from cbc_forecast.model.permutation import BLOCK_YEARS, FALSE_DISCOVERY_RATE, MeasureTest
from cbc_forecast.model.species_tests import SpeciesTest, group_effects

DIGITS = 4
# 1999 shuffles give p-values down to 0.0005.
P_DIGITS = 4
REGIONAL_MEASURES = (REGIONAL_LAKES_FROZEN, GAUGES_ICED)


def write_regional_freeze(
    out: Path,
    models: Models,
    counts: Sequence[CountYear],
    groups: Mapping[str, str],
    tests: Sequence[SpeciesTest],
) -> None:
    """Writes `regional_freeze.json`: the regional freeze-up measures' group tests, which way
    each moves its tested groups' numbers, and the stated single-species tests. Summaries only:
    no count's value of any measure or species."""
    species = number_species(counts)
    with_inputs = [c for c in counts if c.inputs is not None]
    candidates = [c for c in (*models.tested, *models.untested) if c.name in REGIONAL_MEASURES]
    families = {
        "chances": weather_and_candidates(models.tests),
        "numbers": weather_and_candidates(models.numbers.held_out.tests),
        "group_totals": models.numbers.group_totals,
    }
    summary = {
        "shuffles": {
            **{name: family[0].shuffles for name, family in families.items()},
            "species_tests": tests[0].shuffles if tests else None,
        },
        "block_years": BLOCK_YEARS,
        "false_discovery_rate": FALSE_DISCOVERY_RATE,
        "tests_corrected_together": {name: len(family) for name, family in families.items()},
        "measures": {
            c.name: {
                "label": c.label,
                "counts": len(with_inputs),
                "counts_with_value": sum(c.name in count.candidates for count in with_inputs),
                "is_tested": c in models.tested,
                "chances": _tests(models.tests, c.name),
                "numbers": _tests(models.numbers.held_out.tests, c.name),
                "group_totals": _tests(models.numbers.group_totals, c.name),
                "number_effects": [
                    {
                        "group": e.group,
                        "species": e.species,
                        "mean_coefficient": round(e.mean_coefficient, DIGITS),
                        "positive": e.positive,
                    }
                    for e in group_effects(counts, species, groups, c.name, c.groups or ())
                ],
            }
            for c in candidates
        },
        "species_tests": [_species(t) for t in tests],
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "regional_freeze.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _tests(tests: Sequence[MeasureTest], measure: str) -> list[dict[str, object]]:
    return [
        {
            "group": t.group,
            "species": t.species,
            "change": round(t.change, DIGITS),
            "shuffled_median": round(t.shuffled_median, DIGITS),
            "p_value": round(t.p_value, P_DIGITS),
            "adjusted_p_value": round(t.adjusted_p_value, P_DIGITS),
            "passes": t.passes,
        }
        for t in tests
        if t.measure == measure
    ]


def _species(test: SpeciesTest) -> dict[str, object]:
    return {
        "species": test.stated.species,
        "measure": test.stated.measure,
        "expects_more": test.stated.expects_more,
        "counts": test.counts,
        "counts_found": test.counts_found,
        "coefficient": round(test.coefficient, DIGITS),
        "number_plus_one_change": round(test.number_plus_one_change, DIGITS),
        "shuffled_median": round(test.shuffled_median, DIGITS),
        "p_value": round(test.p_value, P_DIGITS),
        "adjusted_p_value": round(test.adjusted_p_value, P_DIGITS),
        "passes": test.passes,
    }
