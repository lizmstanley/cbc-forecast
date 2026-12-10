import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import fmean

from cbc_forecast.forecast.build import Models
from cbc_forecast.forecast.candidate_report import DIGITS, is_used, write_tests
from cbc_forecast.forecast.choose import Selection
from cbc_forecast.model.candidates import Candidate
from cbc_forecast.model.data import CountYear
from cbc_forecast.model.fit import Model
from cbc_forecast.model.numbers import NumberModel
from cbc_forecast.model.permutation import FALSE_DISCOVERY_RATE, MeasureTest


def write_weather_detail_results(
    out: Path,
    models: Models,
    details: Sequence[Candidate],
    counts: Sequence[CountYear],
    groups: Mapping[str, str],
) -> None:
    """Writes `weather_detail_tests.csv`, `weather_detail_number_tests.csv`, and
    `weather_detail.json`: the same files for the same inputs. The JSON gives each tested
    detail's direction: its coefficients when added alone to the version without weather, fitted
    to every count. Summaries only: no file holds a count's value."""
    out.mkdir(parents=True, exist_ok=True)
    numbers = models.numbers
    chance_tests = _details(models.tests)
    number_tests = _details(numbers.held_out.tests)
    write_tests(
        out / "weather_detail_tests.csv",
        "brier_change",
        chance_tests,
        lambda t: is_used(t, models.selection, groups),
    )
    write_tests(
        out / "weather_detail_number_tests.csv",
        "squared_error_change",
        number_tests,
        lambda t: is_used(t, numbers.selection, groups),
    )
    with_inputs = [c for c in counts if c.inputs is not None]

    def described(detail: Candidate) -> dict[str, object]:
        values = [c.candidates[detail.name] for c in with_inputs if detail.name in c.candidates]
        return {
            "label": detail.label,
            "counts": len(with_inputs),
            "counts_with_value": len(values),
            "counts_above_zero": sum(v > 0 for v in values),
            "mean": round(fmean(values), DIGITS) if values else None,
            "chances": _used_by(detail.name, chance_tests, models.selection, groups),
            "numbers": _used_by(detail.name, number_tests, numbers.selection, groups),
        }

    def directions(detail: Candidate) -> dict[str, object]:
        chances = Model(
            counts, use_weather=False, candidate=detail.name, species=models.weather.modeled
        )
        number_model = NumberModel(
            counts, numbers.held_out.species, use_weather=False, candidate=detail.name
        )
        number_beta = number_model.version().beta
        at = number_model.terms.index(detail.name)
        return {
            "chances": _by_group(
                {s: chances.coefficients(s)[detail.name] for s in chances.modeled}, groups
            ),
            "numbers": _by_group(
                {s: row[at] for s, row in zip(number_model.species, number_beta, strict=True)},
                groups,
            ),
        }

    summary = {
        "shuffles": {
            "chances": chance_tests[0].shuffles if chance_tests else None,
            "numbers": number_tests[0].shuffles if number_tests else None,
        },
        "false_discovery_rate": FALSE_DISCOVERY_RATE,
        "tests": {"chances": len(chance_tests), "numbers": len(number_tests)},
        "details": {d.name: described(d) for d in details},
        "coefficients": {d.name: directions(d) for d in models.tested_details},
    }
    (out / "weather_detail.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _by_group(
    coefficients: Mapping[str, float], groups: Mapping[str, str]
) -> dict[str, dict[str, object]]:
    """Per species group, the mean coefficient on the standardized measure and how many species
    have each sign."""
    by_group: dict[str, list[float]] = {}
    for species, value in coefficients.items():
        by_group.setdefault(groups[species], []).append(value)
    return {
        group: {
            "mean": round(fmean(values), DIGITS),
            "positive": sum(v > 0 for v in values),
            "negative": sum(v < 0 for v in values),
        }
        for group, values in sorted(by_group.items())
    }


def _details(tests: Sequence[MeasureTest]) -> tuple[MeasureTest, ...]:
    return tuple(t for t in tests if t.is_weather_detail)


def _used_by(
    name: str, tests: Sequence[MeasureTest], selection: Selection, groups: Mapping[str, str]
) -> dict[str, object]:
    own = [t for t in tests if t.measure == name]
    return {
        "groups_passed": sorted(t.group for t in own if t.passes),
        "groups_used": sorted(t.group for t in own if is_used(t, selection, groups)),
    }
