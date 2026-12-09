import csv
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import astuple, dataclass, fields
from importlib.resources import files
from pathlib import Path
from statistics import fmean

from matplotlib.figure import Figure

from cbc_forecast.model.data import WEATHER_TERMS, FreezeByDnrIce, FreezeByIce
from cbc_forecast.model.fit import (
    HISTORY_YEARS,
    MIN_YEARS_FOUND,
    MIN_YEARS_MISSED,
    REGULARIZATION_C,
    Model,
    SpeciesStatus,
)
from cbc_forecast.model.validate import HeldOutYear, Validation

GROUPS_FILE = "species_groups.csv"
DIGITS = 4
# Without this, matplotlib writes its version into each PNG, so an upgrade alone changes files.
PNG_METADATA: dict[str, str | None] = {"Software": None}


class UngroupedSpeciesError(ValueError):
    def __init__(self, species: Sequence[str]) -> None:
        super().__init__(f"{GROUPS_FILE}: no group for modeled species {', '.join(species)}")
        self.species = tuple(species)


@dataclass(frozen=True)
class GroupTerm:
    group: str
    term: str
    species: int
    mean_coefficient: float
    positive: int
    negative: int


def load_species_groups() -> dict[str, str]:
    text = files("cbc_forecast.model").joinpath(GROUPS_FILE).read_text(encoding="utf-8")
    return {row["species"]: row["group"] for row in csv.DictReader(text.splitlines())}


def group_terms(model: Model, groups: Mapping[str, str]) -> list[GroupTerm]:
    """Sign and mean size of each weather coefficient across the modeled species of each group.

    @throws UngroupedSpeciesError: a modeled species has no group.
    """
    ungrouped = [s for s in model.modeled if s not in groups]
    if ungrouped:
        raise UngroupedSpeciesError(ungrouped)
    summaries = []
    for group in sorted({groups[s] for s in model.modeled}):
        members = [model.coefficients(s) for s in model.modeled if groups[s] == group]
        for term in WEATHER_TERMS:
            values = [m[term] for m in members]
            summaries.append(
                GroupTerm(
                    group,
                    term,
                    len(values),
                    fmean(values),
                    sum(v > 0 for v in values),
                    sum(v < 0 for v in values),
                )
            )
    return summaries


def write_results(
    out: Path,
    model: Model,
    held_out: Sequence[HeldOutYear],
    validation: Validation,
    freeze_by_ice: Sequence[FreezeByIce],
    freeze_by_dnr_ice: Sequence[FreezeByDnrIce],
    groups: Mapping[str, str],
) -> None:
    """Writes the same files for the same inputs: CSV, JSON, and PNG."""
    out.mkdir(parents=True, exist_ok=True)
    summaries = group_terms(model, groups)
    _write_species(out / "species.csv", model, validation, groups)
    _write_rows(out / "groups.csv", [f.name for f in fields(GroupTerm)], map(astuple, summaries))
    _write_rows(
        out / "freeze_by_lake_ice.csv",
        [f.name for f in fields(FreezeByIce)],
        map(astuple, freeze_by_ice),
    )
    _write_rows(
        out / "freeze_by_dnr_lake_ice.csv",
        [f.name for f in fields(FreezeByDnrIce)],
        map(astuple, freeze_by_dnr_ice),
    )
    (out / "validation.json").write_text(
        json.dumps(_validation_summary(model, validation), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _plot_species_total(out / "species_total.png", held_out)
    _plot_coefficients(out / "coefficients.png", model, groups)


def _write_species(
    path: Path, model: Model, validation: Validation, groups: Mapping[str, str]
) -> None:
    scores = {s.species: s for s in validation.species}
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            ["species", "group", "status", "years_found", "years", "chance", *model.terms]
            + ["brier_model", "brier_without_weather", "brier_baseline"]
        )
        for species, found in sorted(model.years_found.items()):
            status = model.status(species)
            modeled = status is SpeciesStatus.MODELED
            coefficients = model.coefficients(species) if modeled else {}
            score = scores.get(species)
            writer.writerow(
                [species, groups.get(species, ""), status, found, model.years]
                + [_number(model.frequencies.get(species))]
                + [_number(coefficients.get(term)) for term in model.terms]
                + [_number(score.brier_model if score else None)]
                + [_number(score.brier_without_weather if score else None)]
                + [_number(score.brier_baseline if score else None)]
            )


def _write_rows(path: Path, header: Sequence[str], rows: Iterable[tuple[object, ...]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows([_number(value) for value in row] for row in rows)


def _validation_summary(model: Model, validation: Validation) -> dict[str, object]:
    return {
        "years_used": model.years,
        "years_scored": validation.years_scored,
        "inputs": list(model.terms),
        "regularization_c": REGULARIZATION_C,
        "species_thresholds": {
            "min_years_found": MIN_YEARS_FOUND,
            "min_years_missed": MIN_YEARS_MISSED,
        },
        "history_years": HISTORY_YEARS,
        "species_total": {
            "mae_model": round(validation.total_mae_model, DIGITS),
            "mae_without_weather": round(validation.total_mae_without_weather, DIGITS),
            "mae_baseline": round(validation.total_mae_baseline, DIGITS),
            "interval_80_coverage": round(validation.total_interval_coverage, DIGITS),
        },
        "modeled_species": {
            "count": len(validation.species),
            "brier_model": round(validation.brier_model, DIGITS),
            "brier_without_weather": round(validation.brier_without_weather, DIGITS),
            "weather_helping": validation.species_helped_by_weather,
            "brier_baseline": round(validation.brier_baseline, DIGITS),
            "beating_baseline": validation.species_beating_baseline,
        },
    }


def _number(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.{DIGITS}f}"
    return value


def _plot_species_total(path: Path, held_out: Sequence[HeldOutYear]) -> None:
    years = [h.count.year for h in held_out]
    figure = Figure(figsize=(10, 5))
    axes = figure.subplots()
    axes.fill_between(
        years,
        [h.prediction.total_low for h in held_out],
        [h.prediction.total_high for h in held_out],
        alpha=0.25,
        label="model 80% range",
    )
    axes.plot(years, [h.prediction.expected_total for h in held_out], label="model expected")
    axes.plot(
        years,
        [h.baseline_total for h in held_out],
        linestyle="--",
        label=f"mean of {HISTORY_YEARS} counts before",
    )
    axes.plot(years, [h.actual_total for h in held_out], "o", color="black", label="actual")
    axes.set(
        xlabel="count year",
        ylabel="species found on count day",
        title="Species total, each year predicted from the other years",
    )
    axes.legend()
    figure.savefig(path, metadata=PNG_METADATA)


def _plot_coefficients(path: Path, model: Model, groups: Mapping[str, str]) -> None:
    group_names = sorted({groups[s] for s in model.modeled})
    figure = Figure(figsize=(14, 8), layout="constrained")
    for axes, term in zip(figure.subplots(2, 3, sharey=True).flat, WEATHER_TERMS, strict=True):
        for row, group in enumerate(group_names):
            values = [model.coefficients(s)[term] for s in model.modeled if groups[s] == group]
            axes.plot(values, [row] * len(values), "o", alpha=0.35, color="tab:blue")
            axes.plot([fmean(values)], [row], "D", color="black")
        axes.axvline(0, color="gray", linewidth=0.8)
        axes.set(title=term, xlabel="log-odds per SD")
        axes.set_yticks(range(len(group_names)), group_names)
    figure.suptitle("Weather coefficients by species group (dots: species; diamonds: group mean)")
    figure.savefig(path, metadata=PNG_METADATA)
