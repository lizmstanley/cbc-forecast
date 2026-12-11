import json
from collections.abc import Callable
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from cbc_forecast.cbc_results.load import ResultsSource
from cbc_forecast.cbc_results.pages import MouStatus
from cbc_forecast.circle import AudubonResults, MouResults
from cbc_forecast.forecast.choose import Selection, TotalCheck
from cbc_forecast.forecast.data import Circle
from cbc_forecast.forecast.discussion import (
    WATER_GROUPS,
    FoundHistory,
    FoundInThird,
    PastCounts,
    PastTotal,
    PastWeather,
    Third,
    TotalInThird,
)
from cbc_forecast.forecast.model_file import (
    AddedCandidate,
    Counters,
    ForecastModel,
    ModelCircleError,
    ModelFile,
    ModelFileError,
    ModelYearError,
    StoredChances,
    read_model_file,
    write_model_file,
)
from cbc_forecast.forecast.numbers import StoredNumbers, StoredWhenFound
from cbc_forecast.model.candidates import Candidate
from cbc_forecast.model.fit import ChanceVersion, LogisticFit, ValueRange
from cbc_forecast.model.numbers import NumberVersion
from cbc_forecast.model.permutation import WEATHER, MeasureTest
from cbc_forecast.pooled.forecast_model import PooledFamily, PooledModel, PooledSpecies
from cbc_forecast.pooled.ice import IceEstimate, IceForm, IceModel, LakesSlope
from cbc_forecast.pooled.table import SHARED_TERMS

RESULTS = "audubon:MNBL"
LAKES = Candidate("lakes_frozen_share", "share of lakes frozen")
OWLING = Candidate("owling_hours", "owling hours", frozenset({"owls"}))
# Values whose shortest decimal form is long, so a lossy write would change them.
FIT = LogisticFit((0.1, 2 / 3), (1 / 7, 1.0), (-0.30000000000000004, 1e-17), 0.7)
VERSION = ChanceVersion(False, LAKES.name, 0.42, {"Mallard": 1.0}, {"Snowy Owl": FIT})
NUMBERS = NumberVersion(
    True, None, 0.0, ("Mallard",), ((1 / 3, 2.5),), ((0.25, 1.0),), ((0.1, -0.2),), (4.5,)
)
MODEL = ForecastModel(
    for_year=2024,
    last_count_year=2023,
    chances=StoredChances(
        VERSION,
        VERSION,
        {LAKES.name: (VERSION,)},
        Selection(frozenset({"Snowy Owl"}), frozenset({"Snowy Owl"}), {"Snowy Owl": LAKES.name}),
        TotalCheck(14, -1.5, 2.25, 1.1, 1.3),
        {"Snowy Owl": 0.5},
    ),
    numbers=StoredNumbers(
        NUMBERS,
        NUMBERS,
        {},
        Selection(frozenset(), frozenset()),
        {"Mallard": -0.5},
        {"Mallard": 0.5},
        {"Mallard": 0.69},
        StoredWhenFound(
            NUMBERS,
            NUMBERS,
            {},
            {"Mallard": -0.25},
            {"Mallard": 0.75},
        ),
    ),
    group_totals=(MeasureTest(WEATHER, "waterfowl", 2, -0.1, 0.0, 1.0, 0.001, 999, 0.01, True),),
    labels={LAKES.name: LAKES.label},
    added=(AddedCandidate(LAKES, 1, 0), AddedCandidate(OWLING, 0, 1)),
    history_average=1.6,
    counters=Counters(14, 40, 46, 43.0, None),
    past=PastCounts(
        (PastWeather(2023, 10.0, 20.0, 5.0, 0.0, 1.0, 200.0),),
        {Third.LOW: FoundInThird(2, 10.0, 20.0, 2.0, 4, 0.5)},
        {"waterfowl": {Third.HIGH: TotalInThird(2, 400.0, 500.0, 2, 0.56, 4, 3, 1.4)}},
    ),
    found=FoundHistory(14, PastTotal(2012, 3), PastTotal(2023, 1), {"Mallard": 14}),
    past_discharges={"USGS-05330000": (2000.0, 4000.0)},
    mou_statuses={"Smew": MouStatus.RARE},
    recent_effort={"party_hours": 101.5, "owling_hours": 0.0},
    candidate_ranges={LAKES.name: ValueRange(0.0, 0.875)},
)


def _before_when_found(model: ForecastModel) -> ForecastModel:
    """The model as a file from before format 12 reads, with no number when found and no
    candidate held to a range."""
    return replace(
        model,
        numbers=replace(model.numbers, when_found=None),
        candidate_ranges={},
        pooled=None if model.pooled is None else replace(model.pooled, when_found=None),
    )


# Files before format 10 kept raw group totals, which read as none.
WITHOUT_TOTALS = _before_when_found(
    replace(MODEL, past=replace(MODEL.past, totals={g: {} for g in WATER_GROUPS}))
)
CIRCLE = Circle(
    "Example Lake",
    44.8,
    -93.2,
    "0103",
    ResultsSource.AUDUBON,
    (ResultsSource.AUDUBON,),
    date(2026, 2, 5),
)


def test_a_written_model_file_reads_back_the_same(tmp_path: Path) -> None:
    path = tmp_path / "models" / "example.json"

    write_model_file(path, ModelFile(RESULTS, CIRCLE, MODEL))

    assert read_model_file(path) == ModelFile(RESULTS, CIRCLE, MODEL)


POOLED_SPECIES = PooledSpecies(
    (0.1, 2 / 3), -0.25, (3.7, 2000.0, 0.5), (0.3, 15.0, 0.2), True, 0.4, {"low_f": 0.01}
)
POOLED = PooledModel(
    terms=("low_f",),
    term_mean=(1 / 3,),
    term_spread=(2.0,),
    open_share=-0.125,
    offsets={"max_wind_mph": -5.25},
    effort={"log_car_hours": 4.5},
    chances=PooledFamily(100.0, {"Snowy Owl": POOLED_SPECIES}, {}, {}),
    numbers=PooledFamily(300.0, {"Mallard": POOLED_SPECIES}, {"Mallard": -0.5}, {"Mallard": 0.5}),
    total=TotalCheck(50, -4.0, 3.5, 2.5, 3.0),
    ice={
        "still_water_frozen": IceEstimate(
            IceModel(
                IceForm.LOGISTIC,
                (120.0, 1 / 3),
                (40.0, 2.0),
                ((0.0, 0.0), (0.5, -1 / 7)),
                (0.0, 0.25),
                (0.0, 3.0),
            ),
            1.75,
            LakesSlope(1.25, 0.875),
        )
    },
    when_found=PooledFamily(
        300.0, {"Mallard": POOLED_SPECIES}, {"Mallard": -0.25}, {"Mallard": 0.75}
    ),
)
# Files before format 12 have no pooled found-only fit, which reads as none.
OLD_POOLED = replace(POOLED, when_found=None)


def test_a_model_file_with_the_pooled_fit_reads_back_the_same(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    model_file = ModelFile(RESULTS, CIRCLE, replace(MODEL, pooled=POOLED))

    write_model_file(path, model_file)

    assert read_model_file(path) == model_file


def test_a_format_4_model_file_reads_with_no_pooled_fit(tmp_path: Path) -> None:
    path, document = _written(tmp_path)
    document["format"] = 4
    del document["model"]["pooled"]
    path.write_text(json.dumps(document), encoding="utf-8")

    assert read_model_file(path) == ModelFile(RESULTS, CIRCLE, WITHOUT_TOTALS)


def test_a_format_5_model_file_reads_with_no_group_totals(tmp_path: Path) -> None:
    path, document = _written(tmp_path)
    document["format"] = 5
    path.write_text(json.dumps(document), encoding="utf-8")

    assert read_model_file(path) == ModelFile(RESULTS, CIRCLE, WITHOUT_TOTALS)


def test_a_format_9_model_file_reads_its_raw_group_totals_as_none(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    write_model_file(path, ModelFile(RESULTS, CIRCLE, replace(MODEL, pooled=POOLED)))
    document = json.loads(path.read_text(encoding="utf-8"))
    document["format"] = 9
    document["model"]["past"]["totals"] = {
        "waterfowl": {
            "high": {
                "similar_counts": 2,
                "similar_low": 400.0,
                "similar_high": 500.0,
                "median_similar": 560.0,
                "other_counts": 4,
                "median_other": 3000.0,
            }
        }
    }
    path.write_text(json.dumps(document), encoding="utf-8")

    model = read_model_file(path).model

    assert model == replace(WITHOUT_TOTALS, pooled=OLD_POOLED)


@pytest.mark.parametrize("format_", [5, 6])
def test_a_model_file_from_before_the_ice_estimate_reads_with_none(
    tmp_path: Path, format_: int
) -> None:
    path = tmp_path / "model.json"
    write_model_file(path, ModelFile(RESULTS, CIRCLE, replace(MODEL, pooled=POOLED)))
    document = json.loads(path.read_text(encoding="utf-8"))
    document["format"] = format_
    del document["model"]["pooled"]["ice"]
    del document["model"]["pooled"]["terms"]
    _drop_p_values(document)
    path.write_text(json.dumps(document), encoding="utf-8")

    model = read_model_file(path).model

    assert model.pooled == replace(_without_p_values(OLD_POOLED), ice={}, terms=SHARED_TERMS)


def test_a_format_7_model_file_reads_with_the_base_terms_and_its_ice(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    write_model_file(path, ModelFile(RESULTS, CIRCLE, replace(MODEL, pooled=POOLED)))
    document = json.loads(path.read_text(encoding="utf-8"))
    document["format"] = 7
    del document["model"]["pooled"]["terms"]
    _drop_p_values(document)
    path.write_text(json.dumps(document), encoding="utf-8")

    model = read_model_file(path).model

    assert model.pooled == replace(_without_p_values(OLD_POOLED), terms=SHARED_TERMS)


def test_a_format_8_model_file_reads_with_no_adjusted_p_values(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    write_model_file(path, ModelFile(RESULTS, CIRCLE, replace(MODEL, pooled=POOLED)))
    document = json.loads(path.read_text(encoding="utf-8"))
    document["format"] = 8
    _drop_p_values(document)
    path.write_text(json.dumps(document), encoding="utf-8")

    model = read_model_file(path).model

    assert model.pooled == _without_p_values(OLD_POOLED)


def test_a_format_10_model_file_reads_with_no_number_fit_on_found_counts(
    tmp_path: Path,
) -> None:
    path = tmp_path / "model.json"
    write_model_file(path, ModelFile(RESULTS, CIRCLE, replace(MODEL, pooled=POOLED)))
    document = json.loads(path.read_text(encoding="utf-8"))
    document["format"] = 10
    del document["model"]["numbers"]["when_found"]
    path.write_text(json.dumps(document), encoding="utf-8")

    model = read_model_file(path).model

    assert model == _before_when_found(replace(MODEL, pooled=POOLED))


def test_a_format_11_model_file_reads_with_no_number_when_found_or_ranges(
    tmp_path: Path,
) -> None:
    path = tmp_path / "model.json"
    write_model_file(path, ModelFile(RESULTS, CIRCLE, replace(MODEL, pooled=POOLED)))
    document = json.loads(path.read_text(encoding="utf-8"))
    document["format"] = 11
    found = document["model"]["numbers"]["when_found"]
    found["error_low_without_added"] = {"Mallard": -0.3}
    found["error_high_without_added"] = {"Mallard": 0.8}
    del document["model"]["candidate_ranges"]
    del document["model"]["pooled"]["when_found"]
    path.write_text(json.dumps(document), encoding="utf-8")

    model = read_model_file(path).model

    assert model == _before_when_found(replace(MODEL, pooled=POOLED))


def test_a_current_model_file_needs_its_adjusted_p_values(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    write_model_file(path, ModelFile(RESULTS, CIRCLE, replace(MODEL, pooled=POOLED)))
    document = json.loads(path.read_text(encoding="utf-8"))
    _drop_p_values(document)
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ModelFileError, match="model.pooled.chances.species.Snowy Owl has fields"):
        read_model_file(path)


def _drop_p_values(document: dict[str, Any]) -> None:
    for family in ("chances", "numbers"):
        for fitted in document["model"]["pooled"][family]["species"].values():
            del fitted["adjusted_p_values"]


def _without_p_values(pooled: PooledModel) -> PooledModel:
    def family(fitted: PooledFamily) -> PooledFamily:
        species = {s: replace(p, adjusted_p_values={}) for s, p in fitted.species.items()}
        return replace(fitted, species=species)

    return replace(pooled, chances=family(pooled.chances), numbers=family(pooled.numbers))


def test_a_refit_with_the_same_values_writes_the_same_bytes(tmp_path: Path) -> None:
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    reordered = replace(MODEL, labels={"b": "B", "a": "A"})

    write_model_file(first, ModelFile(RESULTS, CIRCLE, reordered))
    write_model_file(
        second, ModelFile(RESULTS, CIRCLE, replace(MODEL, labels={"a": "A", "b": "B"}))
    )

    assert first.read_bytes() == second.read_bytes()


def _written(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    path = tmp_path / "model.json"
    write_model_file(path, ModelFile(RESULTS, CIRCLE, MODEL))
    return path, json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        pytest.param(lambda d: d.update(format=3), "is format 3, not 12", id="format"),
        pytest.param(lambda d: d.pop("circle"), "has sections", id="section"),
        pytest.param(lambda d: d["circle"].pop("lat"), "circle has fields", id="field"),
        pytest.param(
            lambda d: d["circle"].update(lat="north"), "circle.lat is not of type float", id="type"
        ),
        pytest.param(
            lambda d: d["circle"].update(audubon_accessed_on="February"),
            "circle.audubon_accessed_on is not a date",
            id="date",
        ),
        pytest.param(
            lambda d: d["model"]["counters"].update(past_counts=True),
            "model.counters.past_counts is not of type int",
            id="bool for int",
        ),
        pytest.param(
            lambda d: d["model"].update(mou_statuses={"Smew": "common"}),
            "model.mou_statuses.Smew is not of type MouStatus",
            id="enum",
        ),
        pytest.param(
            lambda d: d["model"]["past"].update(freeze={"lowest": {}}),
            "model.past.freeze is not of type Third",
            id="enum key",
        ),
    ],
)
def test_a_bad_model_file_names_what_is_wrong(
    tmp_path: Path, change: Callable[[dict[str, Any]], object], reason: str
) -> None:
    path, document = _written(tmp_path)
    change(document)
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ModelFileError, match=reason):
        read_model_file(path)


def test_a_model_file_for_another_circle_is_refused() -> None:
    model_file = ModelFile(RESULTS, CIRCLE, MODEL)

    model_file.check_circle(Path("m.json"), AudubonResults("MNBL", None, (), (), None))
    with pytest.raises(ModelCircleError, match="is for circle audubon:MNBL, not mou:157"):
        model_file.check_circle(Path("m.json"), MouResults(157))


def test_a_missing_model_file_says_so(tmp_path: Path) -> None:
    with pytest.raises(ModelFileError, match="No such file"):
        read_model_file(tmp_path / "missing.json")


@pytest.mark.parametrize("count_year", [2024, 2026])
def test_a_model_file_forecasts_any_count_after_its_last(count_year: int) -> None:
    MODEL.check_covers(count_year)


def test_a_model_file_refuses_a_count_it_was_fitted_to() -> None:
    with pytest.raises(ModelYearError, match="counts after 2023, not 2023"):
        MODEL.check_covers(2023)


def test_a_model_for_one_year_refuses_a_later_one_once_counts_follow_it() -> None:
    backtest = replace(MODEL, for_year=2020)

    backtest.check_covers(2020)
    with pytest.raises(ModelYearError):
        backtest.check_covers(2021)
