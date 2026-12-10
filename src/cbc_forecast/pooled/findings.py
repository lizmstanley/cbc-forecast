"""Every clear per-species weather effect across the `pooled_fit*.json` runs, by species."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cbc_forecast.forecast.report import AUDUBON_CREDIT, AUDUBON_SOURCE
from cbc_forecast.pooled.report import RESULTS_FILE
from cbc_forecast.pooled.table import EFFORT_TERMS

FINDINGS_FILE = "species_weather_findings.json"
FAMILIES = (("chances", "found"), ("numbers", "counted"))
UNITS = {
    "chances": "log-odds of being found, per standard deviation of the input",
    "numbers": "log(number + 1) counted, per standard deviation of the input",
    "interactions": "a term ending _x_open_water is the input's effect times the circle's"
    " share of counts with moving water open, less the mean over circles; snow_depth_in"
    "_x_open_country is snow depth's effect times the circle's share of cropland, pasture, and"
    " grassland, less the mean over circles",
}


@dataclass(frozen=True)
class Run:
    file: str
    label: str


# The shipped fit first, then each test of a region or an input that didn't ship.
RUNS = (
    Run(RESULTS_FILE, "the shipped fit"),
    Run("pooled_fit_b_mi.json", "Michigan"),
    Run("pooled_fit_c_mi_north_il.json", "Michigan + north Illinois"),
    Run("pooled_fit_d_mi_il.json", "Michigan + all Illinois"),
    Run("pooled_fit_cloud_cover.json", "cloud cover"),
    Run("pooled_fit_wind_direction.json", "wind direction"),
    Run("pooled_fit_min_wind.json", "weakest wind"),
    Run("pooled_fit_open_country.json", "snow depth by open country"),
)


class FindingsError(Exception):
    """The results directory has no shipped fit, or its runs scored different circles."""


def species_findings(results: Path) -> dict[str, Any]:
    """Reads each `RUNS` file in `results` that exists.

    @throws FindingsError: the shipped fit's file is missing, or two runs scored different
        circles.
    @throws OSError, json.JSONDecodeError: a file can't be read or isn't JSON.
    """
    documents = {
        run: json.loads((results / run.file).read_text(encoding="utf-8"))
        for run in RUNS
        if (results / run.file).exists()
    }
    shipped = documents.get(RUNS[0])
    if shipped is None:
        raise FindingsError(f"species-findings: {results / RESULTS_FILE} is missing")
    circles = {d["circle"] for d in documents.values()}
    if len(circles) > 1:
        raise FindingsError(f"species-findings: the runs scored circles {sorted(circles)}")
    by_species: dict[str, list[dict[str, Any]]] = {}
    for run, document in documents.items():
        for species, finding in _findings(run, document):
            by_species.setdefault(species, []).append(finding)
    return {
        "source": AUDUBON_SOURCE,
        "credit": AUDUBON_CREDIT,
        "circle": shipped["circle"],
        "false_discovery_rate": shipped["false_discovery_rate"],
        "units": UNITS,
        "runs": [
            {
                "file": run.file,
                "run": run.label,
                "regions": document["regions"],
                "forecast_uses": _forecast_uses(run, document),
            }
            for run, document in documents.items()
        ],
        "species": dict(sorted(by_species.items())),
    }


def _findings(run: Run, document: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """The run's clear weather effects with their species, chances then numbers, in the file's
    order."""
    return [
        (
            effect["species"],
            {
                "term": effect["term"],
                "direction": f"{'more' if effect['effect'] > 0 else 'fewer'} {verb}",
                "effect": effect["effect"],
                "standard_error": effect["standard_error"],
                "adjusted_p_value": effect["adjusted_p_value"],
                "model": family,
                "run": run.label,
                "forecast_uses": _forecast_uses(run, document),
            },
        )
        for family, verb in FAMILIES
        for effect in document[family]["clear_effects"]
        if effect["term"] not in EFFORT_TERMS
    ]


def _forecast_uses(run: Run, document: Mapping[str, Any]) -> bool:
    """Whether the forecast takes its pooled fit from this run: the shipped fit, when it beat
    the version without weather."""
    return run.file == RESULTS_FILE and bool(document["forecast"]["ships"])


def write_species_findings(results: Path, out: Path) -> Path:
    """Writes summary effects only: no count's own values."""
    findings = species_findings(results)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(findings, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    return out
