import csv
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from statistics import fmean

from cbc_forecast.forecast.build import Models
from cbc_forecast.forecast.choose import Selection, check_total
from cbc_forecast.model.candidates import Candidate
from cbc_forecast.model.data import CountYear
from cbc_forecast.model.permutation import (
    BLOCK_YEARS,
    FALSE_DISCOVERY_RATE,
    WEATHER,
    MeasureTest,
)
from cbc_forecast.model.validate import MIN_CANDIDATE_SHARE, HeldOutYear, brier

DIGITS = 4


def write_candidate_results(
    out: Path, models: Models, counts: Sequence[CountYear], groups: Mapping[str, str]
) -> None:
    """Writes `measure_tests.csv` and `candidates.json`: the same files for the same inputs.
    Summaries only: no file holds a count's candidate value."""
    out.mkdir(parents=True, exist_ok=True)
    write_tests(
        out / "measure_tests.csv",
        "brier_change",
        weather_and_candidates(models.tests),
        lambda t: is_used(t, models.selection, groups),
    )
    (out / "candidates.json").write_text(
        json.dumps(_summary(models, counts, groups), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_tests(
    path: Path,
    change: str,
    tests: Sequence[MeasureTest],
    used: Callable[[MeasureTest], bool] | None,
) -> None:
    """@param change: the change column's name.
    @param used: whether the forecast uses a test's measure for its group; None leaves the
        column out."""
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            ["measure", "group", "species", change, "shuffled_median", "share_of_shuffles_beaten"]
            + ["p_value", "adjusted_p_value", "passes"]
            + ([] if used is None else ["used"])
        )
        writer.writerows(
            [t.measure, t.group, t.species]
            + [f"{v:.{DIGITS}f}" for v in (t.change, t.shuffled_median)]
            + [f"{v:.3f}" for v in (t.share_beaten, t.p_value, t.adjusted_p_value)]
            + [t.passes]
            + ([] if used is None else [used(t)])
            for t in tests
        )


def weather_and_candidates(tests: Sequence[MeasureTest]) -> tuple[MeasureTest, ...]:
    """The tests in the family of weather and the candidates, without the weather details."""
    return tuple(t for t in tests if not t.is_weather_detail)


def is_used(test: MeasureTest, selection: Selection, groups: Mapping[str, str]) -> bool:
    """Whether the forecast uses the measure for the test's group."""
    members = [s for s in selection.modeled if groups[s] == test.group]
    if test.measure == WEATHER:
        return any(s in selection.helped for s in members)
    return any(selection.added.get(s) == test.measure for s in members)


def _summary(
    models: Models, counts: Sequence[CountYear], groups: Mapping[str, str]
) -> dict[str, object]:
    with_inputs = [c for c in counts if c.inputs is not None]

    def described(candidate: Candidate) -> dict[str, object]:
        return {
            "label": candidate.label,
            "counts": len(with_inputs),
            "counts_with_value": sum(candidate.name in c.candidates for c in with_inputs),
        }

    def used_by(measure: str) -> dict[str, object]:
        tests = [t for t in models.tests if t.measure == measure]
        return {
            "groups_passed": sorted(t.group for t in tests if t.passes),
            "groups_used": sorted(t.group for t in tests if is_used(t, models.selection, groups)),
        }

    before, after = models.before_candidates, models.selection
    return {
        "min_value_share": MIN_CANDIDATE_SHARE,
        "shuffles": weather_and_candidates(models.tests)[0].shuffles,
        "false_discovery_rate": FALSE_DISCOVERY_RATE,
        "block_years": BLOCK_YEARS,
        "weather": used_by(WEATHER) | {"species": len(after.helped)},
        "tested": {
            c.name: described(c)
            | used_by(c.name)
            | {"species": sum(name == c.name for name in after.added.values())}
            for c in models.tested
        },
        "untested": {c.name: described(c) for c in models.untested},
        "selected_chances": {
            "mean_brier_before": round(_mean_brier(models.held_out, before), DIGITS),
            "mean_brier_after": round(_mean_brier(models.held_out, after), DIGITS),
            "total_mae_before": round(check_total(models.held_out, before).mae, DIGITS),
            "total_mae_after": round(models.total_check.mae, DIGITS),
        },
    }


def _mean_brier(held_out: Sequence[HeldOutYear], selection: Selection) -> float:
    """Over the modeled species, of the chances the selection takes."""
    return fmean(
        brier(
            held_out,
            species,
            lambda h, s: selection.chance(
                h.prediction.chances, h.without_weather.chances, s, h.with_candidates
            ),
        )
        for species in sorted(selection.modeled)
    )
