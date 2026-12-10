import json
from pathlib import Path
from typing import Any

import pytest

from cbc_forecast.cli import main
from cbc_forecast.forecast.report import AUDUBON_CREDIT
from cbc_forecast.pooled.findings import FindingsError, species_findings


def _effect(species: str, term: str, effect: float) -> dict[str, Any]:
    return {
        "species": species,
        "term": term,
        "effect": effect,
        "standard_error": 0.05,
        "adjusted_p_value": 0.01,
    }


def _run(
    chances: list[dict[str, Any]],
    numbers: list[dict[str, Any]],
    *,
    ships: bool = True,
    circle: str = "MNBL",
) -> dict[str, Any]:
    return {
        "circle": circle,
        "regions": ["US-MN"],
        "false_discovery_rate": 0.05,
        "chances": {"clear_effects": chances},
        "numbers": {"clear_effects": numbers},
        "forecast": {"ships": ships},
    }


def _write(results: Path, files: dict[str, dict[str, Any]]) -> None:
    results.mkdir(exist_ok=True)
    for name, document in files.items():
        (results / name).write_text(json.dumps(document), encoding="utf-8")


def test_findings_list_each_clear_weather_effect_by_species_with_its_run(tmp_path: Path) -> None:
    _write(
        tmp_path,
        {
            "pooled_fit.json": _run(
                [_effect("Merlin", "low_f", -0.2), _effect("Merlin", "log_car_hours", 0.3)],
                [_effect("Mallard", "snow_depth_in_x_open_water", 0.4)],
            ),
            "pooled_fit_wind_direction.json": _run(
                [_effect("Merlin", "wind_from_north", 0.3)],
                [_effect("Merlin", "wind_from_north", 0.25)],
            ),
        },
    )

    findings = species_findings(tmp_path)

    assert sorted(findings["species"]) == ["Mallard", "Merlin"]
    assert findings["species"]["Merlin"] == [
        {
            "term": "low_f",
            "direction": "fewer found",
            "effect": -0.2,
            "standard_error": 0.05,
            "adjusted_p_value": 0.01,
            "model": "chances",
            "run": "the shipped fit",
            "forecast_uses": True,
        },
        {
            "term": "wind_from_north",
            "direction": "more found",
            "effect": 0.3,
            "standard_error": 0.05,
            "adjusted_p_value": 0.01,
            "model": "chances",
            "run": "wind direction",
            "forecast_uses": False,
        },
        {
            "term": "wind_from_north",
            "direction": "more counted",
            "effect": 0.25,
            "standard_error": 0.05,
            "adjusted_p_value": 0.01,
            "model": "numbers",
            "run": "wind direction",
            "forecast_uses": False,
        },
    ]
    assert findings["species"]["Mallard"][0]["direction"] == "more counted"
    assert [r["file"] for r in findings["runs"]] == [
        "pooled_fit.json",
        "pooled_fit_wind_direction.json",
    ]
    assert findings["credit"] == AUDUBON_CREDIT


def test_a_shipped_fit_that_did_not_beat_without_weather_is_not_what_the_forecast_uses(
    tmp_path: Path,
) -> None:
    _write(tmp_path, {"pooled_fit.json": _run([_effect("Merlin", "fog", 0.2)], [], ships=False)})

    findings = species_findings(tmp_path)

    assert findings["runs"][0]["forecast_uses"] is False
    assert findings["species"]["Merlin"][0]["forecast_uses"] is False


def test_findings_need_the_shipped_fit(tmp_path: Path) -> None:
    _write(tmp_path, {"pooled_fit_b_mi.json": _run([], [])})

    with pytest.raises(FindingsError, match="pooled_fit.json is missing"):
        species_findings(tmp_path)


def test_findings_refuse_runs_of_different_circles(tmp_path: Path) -> None:
    _write(
        tmp_path,
        {"pooled_fit.json": _run([], []), "pooled_fit_b_mi.json": _run([], [], circle="MNSP")},
    )

    with pytest.raises(FindingsError, match="circles"):
        species_findings(tmp_path)


def test_the_command_writes_the_findings_file(tmp_path: Path) -> None:
    results, out = tmp_path / "results", tmp_path / "out" / "findings.json"
    _write(results, {"pooled_fit.json": _run([_effect("Merlin", "fog", 0.2)], [])})

    assert main(["species-findings", "--results", str(results), "--out", str(out)]) == 0

    assert json.loads(out.read_text(encoding="utf-8")) == species_findings(results)
