import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from cbc_forecast.forecast.candidate_report import (
    DIGITS,
    is_used,
    weather_and_candidates,
    write_tests,
)
from cbc_forecast.forecast.numbers import NumberModels
from cbc_forecast.model.data import CountYear
from cbc_forecast.model.fit import HISTORY_YEARS
from cbc_forecast.model.numbers import (
    MIN_YEARS_COUNTED,
    NUMBER_INTERVAL,
    RIDGE_ALPHA,
    found_errors,
    range_coverage,
)
from cbc_forecast.model.permutation import (
    BLOCK_YEARS,
    FALSE_DISCOVERY_RATE,
    WEATHER,
    Array,
)


def write_number_results(
    out: Path, numbers: NumberModels, counts: Sequence[CountYear], groups: Mapping[str, str]
) -> None:
    """Writes `numbers.csv`, `number_tests.csv`, `group_total_tests.csv`, and `numbers.json`:
    the same files for the same inputs. Summaries over the held-out years only: no file holds
    a count's numbers."""
    out.mkdir(parents=True, exist_ok=True)
    held = numbers.held_out
    selection = numbers.selection
    scores = _scores(numbers)
    coverage = _coverage(numbers)
    found = numbers.when_found
    errors_when_found = found_errors(held.actual, found.held_out)
    found_scores = np.nanmean(errors_when_found**2, axis=0)
    found_coverage = range_coverage(errors_when_found)
    seen = {s: sum(s in c.numbers for c in counts if c.inputs is not None) for s in held.species}
    with (out / "numbers.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            ["species", "group", "years_seen", *scores, "error_low", "error_high"]
            + ["range_coverage", "model", "added_input"]
            + ["mse_when_found", "error_low_when_found", "error_high_when_found"]
            + ["range_coverage_when_found"]
        )
        writer.writerows(
            [s, groups[s], seen[s]]
            + [f"{values[i]:.{DIGITS}f}" for values in scores.values()]
            + [f"{numbers.error_low[s]:.{DIGITS}f}", f"{numbers.error_high[s]:.{DIGITS}f}"]
            + [f"{coverage[i]:.3f}", selection.source(s), selection.added.get(s, "")]
            + [f"{found_scores[i]:.{DIGITS}f}"]
            + [f"{found.error_low[s]:.{DIGITS}f}", f"{found.error_high[s]:.{DIGITS}f}"]
            + [f"{found_coverage[i]:.3f}"]
            for i, s in enumerate(held.species)
        )
    write_tests(
        out / "number_tests.csv",
        "squared_error_change",
        weather_and_candidates(held.tests),
        lambda t: is_used(t, selection, groups),
    )
    write_tests(out / "group_total_tests.csv", "squared_error_change", numbers.group_totals, None)
    (out / "numbers.json").write_text(
        json.dumps(
            _summary(numbers, scores, coverage)
            | {"when_found": _when_found(errors_when_found, found.raised)},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def _scores(numbers: NumberModels) -> dict[str, Array]:
    """Each version's held-out mean squared error on log(number + 1), by species."""
    held = numbers.held_out
    versions = {
        "mse_model": held.with_weather,
        "mse_without_weather": held.without_weather,
        "mse_history": held.history,
        "mse_selected": held.selected(numbers.selection.added),
    }
    return {name: np.mean((p - held.actual) ** 2, axis=0) for name, p in versions.items()}


def _coverage(numbers: NumberModels) -> Array:
    held = numbers.held_out
    return range_coverage(held.actual - held.selected(numbers.selection.added))


def _when_found(errors: Array, raised: int) -> dict[str, object]:
    """The number when found's held-out scores on the years that found each species.

    @param errors: as `found_errors` gives them.
    @param raised: as `FoundModels` gives it.
    """
    return {
        "held_out_counts_found": int(np.sum(~np.isnan(errors))),
        "held_out_counts_raised": raised,
        "mean_squared_error": round(float(np.nanmean(errors**2)), DIGITS),
        "range_80_coverage": round(float(np.mean(range_coverage(errors))), DIGITS),
    }


def _summary(
    numbers: NumberModels, scores: Mapping[str, Array], coverage: Array
) -> dict[str, object]:
    tests = weather_and_candidates(numbers.held_out.tests)
    held = numbers.held_out
    selection = numbers.selection

    def passed(measure: str) -> list[str]:
        return sorted(t.group for t in tests if t.measure == measure and t.passes)

    measures = sorted({t.measure for t in tests} - {WEATHER})
    return {
        "scale": "log(number + 1)",
        "ridge_alpha": RIDGE_ALPHA,
        "min_years_seen": MIN_YEARS_COUNTED,
        "history_years": HISTORY_YEARS,
        "interval": NUMBER_INTERVAL,
        "shuffles": tests[0].shuffles,
        "false_discovery_rate": FALSE_DISCOVERY_RATE,
        "block_years": BLOCK_YEARS,
        "years_scored": len(held.years),
        "species": len(held.species),
        "mean_squared_error": {
            name.removeprefix("mse_"): round(float(values.mean()), DIGITS)
            for name, values in scores.items()
        },
        "selected_beating_history": int(np.sum(scores["mse_selected"] < scores["mse_history"])),
        "range_80_coverage": round(float(coverage.mean()), DIGITS),
        "weather": {"groups_passed": passed(WEATHER), "species": len(selection.helped)},
        "candidates": {
            m: {
                "groups_passed": passed(m),
                "species": sum(c == m for c in selection.added.values()),
            }
            for m in measures
        },
        "group_totals_passed": [
            {"measure": t.measure, "group": t.group} for t in numbers.group_totals if t.passes
        ],
    }
