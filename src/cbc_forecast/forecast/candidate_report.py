import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, median

from cbc_forecast.forecast.build import Models
from cbc_forecast.forecast.choose import CandidateScore, Selection, check_total
from cbc_forecast.model.candidates import Candidate
from cbc_forecast.model.data import CountYear
from cbc_forecast.model.validate import MIN_CANDIDATE_SHARE, HeldOutYear, brier

DIGITS = 4
ALL_GROUPS = "all groups"


@dataclass(frozen=True)
class GroupResult:
    """How one candidate did for the modeled species of one group, or of all groups.

    @param improved: species whose Brier score was lower with the candidate.
    @param kept: species it was added to: improved, and the best of the candidates that did.
    @param hurt: species whose Brier score was higher with it.
    @param median_brier_change: Brier with the candidate minus before; below 0 is better.
    """

    candidate: str
    group: str
    species: int
    improved: int
    kept: int
    hurt: int
    median_brier_change: float


def group_result(scores: Sequence[CandidateScore], selection: Selection, group: str) -> GroupResult:
    """@param scores: one candidate's scores for the group's species."""
    return GroupResult(
        candidate=scores[0].candidate,
        group=group,
        species=len(scores),
        improved=sum(s.improves for s in scores),
        kept=sum(selection.added.get(s.species) == s.candidate for s in scores),
        hurt=sum(s.brier_with > s.brier_before for s in scores),
        median_brier_change=median(s.brier_with - s.brier_before for s in scores),
    )


def write_candidate_results(
    out: Path, models: Models, counts: Sequence[CountYear], groups: Mapping[str, str]
) -> None:
    """Writes `candidates.csv`, `candidate_groups.csv`, and `candidates.json`: the same files
    for the same inputs. Summaries only: no file holds a count's candidate value."""
    out.mkdir(parents=True, exist_ok=True)
    selection = models.selection
    _write_species(out / "candidates.csv", models.candidate_scores, selection, groups)
    by_group = _by_group(models, groups)
    with (out / "candidate_groups.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            ["candidate", "group", "species", "improved", "kept", "hurt", "median_brier_change"]
        )
        writer.writerows(
            [r.candidate, r.group, r.species, r.improved, r.kept, r.hurt]
            + [f"{r.median_brier_change:.{DIGITS}f}"]
            for r in by_group
        )
    summary = _summary(models, counts, [r for r in by_group if r.group == ALL_GROUPS])
    (out / "candidates.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _write_species(
    path: Path,
    scores: Sequence[CandidateScore],
    selection: Selection,
    groups: Mapping[str, str],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            ["species", "group", "candidate", "version", "brier_before", "brier_with", "kept"]
        )
        writer.writerows(
            [
                s.species,
                groups.get(s.species, ""),
                s.candidate,
                "weather" if s.uses_weather else "without_weather",
                f"{s.brier_before:.{DIGITS}f}",
                f"{s.brier_with:.{DIGITS}f}",
                selection.added.get(s.species) == s.candidate,
            ]
            for s in sorted(scores, key=lambda s: (s.species, s.candidate))
        )


def _by_group(models: Models, groups: Mapping[str, str]) -> list[GroupResult]:
    results = []
    for candidate in models.tested:
        scores = [s for s in models.candidate_scores if s.candidate == candidate.name]
        for group in sorted({groups.get(s.species, "") for s in scores}):
            members = [s for s in scores if groups.get(s.species, "") == group]
            results.append(group_result(members, models.selection, group))
        results.append(group_result(scores, models.selection, ALL_GROUPS))
    return results


def _summary(
    models: Models, counts: Sequence[CountYear], overall: Sequence[GroupResult]
) -> dict[str, object]:
    with_inputs = [c for c in counts if c.inputs is not None]
    totals = {r.candidate: r for r in overall}

    def described(candidate: Candidate) -> dict[str, object]:
        return {
            "label": candidate.label,
            "counts": len(with_inputs),
            "counts_with_value": sum(candidate.name in c.candidates for c in with_inputs),
        }

    before, after = models.before_candidates, models.selection
    return {
        "min_value_share": MIN_CANDIDATE_SHARE,
        "tested": {
            c.name: described(c)
            | {
                "species": totals[c.name].species,
                "improved": totals[c.name].improved,
                "kept": totals[c.name].kept,
                "hurt": totals[c.name].hurt,
                "median_brier_change": round(totals[c.name].median_brier_change, DIGITS),
            }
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
            lambda h, s: selection.chance(h.prediction, h.without_weather, s, h.with_candidates),
        )
        for species in sorted(selection.modeled)
    )
