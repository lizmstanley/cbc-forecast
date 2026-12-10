import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cbc_forecast.cli import main
from cbc_forecast.pooled.compare import (
    EffectChange,
    MismatchedCircleError,
    MismatchedSpeciesError,
    MismatchedYearsError,
    PooledFileError,
    bootstrap_range,
    compare,
    compare_files,
    effect_changes,
    report_lines,
)

YEARS = (2001, 2002, 2003, 2004, 2005, 2006)
GROUPS = {"Herring Gull": "gulls", "Mallard": "waterfowl", "Blue Jay": "other"}


def _family(
    year_scores: dict[int, float],
    clear: list[dict[str, Any]] | None = None,
    species: int = 70,
    strength: int = 300,
) -> dict[str, Any]:
    """A family whose shipped version scores `year_scores`, beside a decoy strength that
    scores far better, so reading the wrong strength shows."""
    return {
        "species": species,
        "year_scores": {
            f"stand_ins_{strength}": {str(y): s for y, s in year_scores.items()},
            "stand_ins_3": {str(y): 0.0 for y in year_scores},
        },
        "clear_effects": clear or [],
    }


def _summary(
    chances: dict[int, float],
    numbers: dict[int, float],
    chances_clear: list[dict[str, Any]] | None = None,
    strength: int = 300,
) -> dict[str, Any]:
    return {
        "circle": "MNBL",
        "chances": _family(chances, chances_clear, strength=strength),
        "numbers": _family(numbers, strength=strength),
        "forecast": {
            family: {
                "strength": strength,
                "scores": {"stand_ins": round(float(np.mean(list(scores.values()))), 4)},
            }
            for family, scores in (("chances", chances), ("numbers", numbers))
        },
    }


def _scores(*values: float) -> dict[int, float]:
    return dict(zip(YEARS, values, strict=True))


BASE_CHANCES = _scores(0.15, 0.14, 0.16, 0.15, 0.13, 0.17)
BASE_NUMBERS = _scores(0.70, 0.80, 0.75, 0.72, 0.78, 0.74)


def _effect(species: str, term: str, effect: float) -> dict[str, Any]:
    return {"species": species, "term": term, "effect": effect}


def test_a_run_lower_in_every_year_with_chances_no_worse_beats_the_base() -> None:
    base = _summary(BASE_CHANCES, BASE_NUMBERS)
    run = _summary(
        BASE_CHANCES, {y: s - 0.02 + 0.001 * i for i, (y, s) in enumerate(BASE_NUMBERS.items())}
    )

    comparison = compare(base, run, GROUPS)

    assert comparison.numbers.high < 0
    assert comparison.numbers.mean_difference == pytest.approx(-0.0175)
    assert comparison.chances.mean_difference == 0
    assert comparison.is_run_better


def test_a_numbers_range_that_reaches_zero_does_not_beat_the_base() -> None:
    base = _summary(BASE_CHANCES, BASE_NUMBERS)
    run = _summary(
        BASE_CHANCES,
        {
            y: s + d
            for (y, s), d in zip(
                BASE_NUMBERS.items(), (-0.05, 0.03, -0.04, 0.02, -0.03, 0.01), strict=True
            )
        },
    )

    comparison = compare(base, run, GROUPS)

    assert comparison.numbers.mean_difference < 0
    assert comparison.numbers.low < 0 < comparison.numbers.high
    assert not comparison.is_run_better


def test_worse_chances_keep_the_base_even_when_numbers_improve() -> None:
    base = _summary(BASE_CHANCES, BASE_NUMBERS)
    run = _summary(
        {y: s + 0.001 for y, s in BASE_CHANCES.items()},
        {y: s - 0.05 for y, s in BASE_NUMBERS.items()},
    )

    comparison = compare(base, run, GROUPS)

    assert comparison.numbers.high < 0
    assert comparison.chances.run_score > comparison.chances.base_score
    assert not comparison.is_run_better


def test_chances_worse_by_less_than_the_stored_rounding_keep_the_base() -> None:
    base = _summary(BASE_CHANCES, BASE_NUMBERS)
    run = _summary(
        {y: s + 0.00003 for y, s in BASE_CHANCES.items()},
        {y: s - 0.05 for y, s in BASE_NUMBERS.items()},
    )

    comparison = compare(base, run, GROUPS)

    assert comparison.chances.run_score == comparison.chances.base_score
    assert not comparison.is_run_better


def test_files_from_different_circles_are_not_compared() -> None:
    base = _summary(BASE_CHANCES, BASE_NUMBERS)
    run = {**_summary(BASE_CHANCES, BASE_NUMBERS), "circle": "MNMI"}

    with pytest.raises(MismatchedCircleError, match="MNBL and the other MNMI"):
        compare(base, run, GROUPS)


def test_each_file_is_read_at_its_own_forecast_strength() -> None:
    base = _summary(BASE_CHANCES, BASE_NUMBERS, strength=100)
    run = _summary(BASE_CHANCES, {y: s + 0.01 for y, s in BASE_NUMBERS.items()}, strength=300)

    comparison = compare(base, run, GROUPS)

    assert comparison.numbers.mean_difference == pytest.approx(0.01)


def test_the_bootstrap_range_is_fixed_by_its_seed_and_brackets_the_mean() -> None:
    differences = np.array([-0.05, 0.03, -0.04, 0.02, -0.03, 0.01])

    low, high = bootstrap_range(differences)

    assert (low, high) == bootstrap_range(differences)
    assert low < differences.mean() < high
    assert differences.min() < low
    assert high < differences.max()


def test_a_constant_difference_has_no_spread() -> None:
    assert bootstrap_range(np.full(5, -0.02)) == pytest.approx((-0.02, -0.02))


def test_files_that_scored_different_years_are_not_paired() -> None:
    base = _summary(BASE_CHANCES, BASE_NUMBERS)
    run = _summary(BASE_CHANCES, {**BASE_NUMBERS, 2007: 0.7})

    with pytest.raises(MismatchedYearsError, match=r"\[2007\]"):
        compare(base, run, GROUPS)


def test_files_that_scored_different_species_are_not_compared() -> None:
    base = _summary(BASE_CHANCES, BASE_NUMBERS)
    run = _summary(BASE_CHANCES, BASE_NUMBERS)
    run["numbers"]["species"] = 71

    with pytest.raises(MismatchedSpeciesError, match="70 species in one file and 71"):
        compare(base, run, GROUPS)


def test_gull_waterfowl_and_snow_weather_effects_that_are_lost_or_flip_are_flagged() -> None:
    base = _summary(
        BASE_CHANCES,
        BASE_NUMBERS,
        [
            _effect("Herring Gull", "moving_water_frozen", -0.4),
            _effect("Mallard", "still_water_frozen", -0.3),
            _effect("Mallard", "low_f", 0.2),
            _effect("Blue Jay", "snow_depth_in", 0.25),
            _effect("Blue Jay", "max_wind_mph", -0.1),
            _effect("Mallard", "log_car_hours", 0.3),
        ],
    )
    run = _summary(
        BASE_CHANCES,
        BASE_NUMBERS,
        [
            _effect("Mallard", "still_water_frozen", -0.35),
            _effect("Mallard", "low_f", -0.1),
        ],
    )

    assert effect_changes(base, run, "chances", GROUPS) == [
        EffectChange("chances", "Herring Gull", "moving_water_frozen", -0.4, None),
        EffectChange("chances", "Mallard", "low_f", 0.2, -0.1),
        EffectChange("chances", "Blue Jay", "snow_depth_in", 0.25, None),
    ]


def test_the_report_states_the_range_the_verdict_and_each_flag() -> None:
    base = _summary(BASE_CHANCES, BASE_NUMBERS, [_effect("Herring Gull", "snow_falling", -0.3)])
    run = _summary(BASE_CHANCES, {y: s - 0.02 for y, s in BASE_NUMBERS.items()})

    lines = report_lines(compare(base, run, GROUPS))

    assert lines[1] == (
        "numbers with stand-ins: base 0.7483, run 0.7283; run minus base over 6 years:"
        " mean -0.0200, 95% range -0.0200 to -0.0200"
    )
    assert lines[2:] == [
        "run beats base: yes",
        "gull, waterfowl, and snow weather effects clear in base that the run loses or flips: 1",
        "  chances Herring Gull snow_falling: base -0.3000, run not clear",
    ]


def _write(path: Path, summary: dict[str, Any]) -> Path:
    path.write_text(json.dumps(summary), encoding="utf-8")
    return path


def test_a_file_from_before_per_year_scores_says_to_rerun(tmp_path: Path) -> None:
    old = _summary(BASE_CHANCES, BASE_NUMBERS)
    del old["numbers"]["year_scores"]
    base = _write(tmp_path / "base.json", _summary(BASE_CHANCES, BASE_NUMBERS))
    run = _write(tmp_path / "run.json", old)

    with pytest.raises(PooledFileError, match="numbers.year_scores; rerun pooled-fit"):
        compare_files(base, run, GROUPS)


def test_the_command_logs_the_comparison(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    base = _write(tmp_path / "base.json", _summary(BASE_CHANCES, BASE_NUMBERS))
    run = _write(
        tmp_path / "run.json",
        _summary(BASE_CHANCES, {y: s - 0.02 for y, s in BASE_NUMBERS.items()}),
    )

    with caplog.at_level(logging.INFO):
        assert main(["compare-pooled", str(base), str(run)]) == 0

    assert "run beats base: yes" in caplog.messages


def test_the_command_stops_on_a_missing_file(tmp_path: Path) -> None:
    base = _write(tmp_path / "base.json", _summary(BASE_CHANCES, BASE_NUMBERS))

    with pytest.raises(SystemExit, match="compare-pooled: .*missing.json"):
        main(["compare-pooled", str(base), str(tmp_path / "missing.json")])
