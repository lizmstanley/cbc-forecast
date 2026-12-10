import argparse
import dataclasses
import json
import logging
import os
import shutil
import time
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pytest
from conftest import EXAMPLE_CIRCLE
from test_init import DOWNLOAD, FOUND

from cbc_forecast import cli
from cbc_forecast.cbc_results.download import Cutoff, RegionCircle, RegionRead
from cbc_forecast.circle import AudubonResults, CircleSettings
from cbc_forecast.circle_setup.find import FoundSources
from cbc_forecast.database_service import DOCKER_INSTALL_URL, run_compose
from cbc_forecast.fit_inputs import fit_inputs, inputs_path, stored_fit_inputs, write_fit_inputs
from cbc_forecast.forecast.model_file import FORMAT
from cbc_forecast.land_cover.load import LatLon

LOADS_AND_FIT = [
    "load counts from audubon",
    "load airport weather",
    "load north snow",
    "load lake ice",
    "load rivers",
    "store center",
    "fit models/zzex.json into output/zzex",
]
RUN = ["run", "ZZEX", "--data", "audubon", "--date", "2026-12-19"]


@dataclass
class Recorded:
    steps: list[str] = field(default_factory=list)
    forecasts: list[argparse.Namespace] = field(default_factory=list)


@pytest.fixture
def recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Recorded:
    """Runs from a folder holding a copy of the made-up download, with each step faked."""
    monkeypatch.chdir(tmp_path)
    shutil.copytree(DOWNLOAD, tmp_path / "audubon")
    recorded = Recorded()

    def run_compose(action: str) -> int:
        recorded.steps.append(f"database {action}")
        return 0

    def find_sources(_get_bytes: object, _center: LatLon, _today: date) -> FoundSources:
        recorded.steps.append("find sources")
        return FOUND

    def load_counts(_results: AudubonResults, download: Path, _cache_dir: Path) -> None:
        recorded.steps.append(f"load counts from {download}")

    def fit(_settings: CircleSettings, out: Path, model_path: Path) -> None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model_path.write_text("{}", encoding="utf-8")
        recorded.steps.append(f"fit {model_path} into {out}")

    def forecast(_settings: CircleSettings, args: argparse.Namespace) -> None:
        recorded.steps.append("forecast")
        recorded.forecasts.append(args)

    def step(name: str) -> object:
        return lambda *_args: recorded.steps.append(name)

    monkeypatch.setattr(cli, "run_compose", run_compose)
    monkeypatch.setattr(cli, "find_sources", find_sources)
    monkeypatch.setattr(cli, "_load_audubon_download", load_counts)
    monkeypatch.setattr(cli, "_load_airport_weather", step("load airport weather"))
    monkeypatch.setattr(cli, "_load_north_snow", step("load north snow"))
    monkeypatch.setattr(cli, "_load_lake_ice", step("load lake ice"))
    monkeypatch.setattr(cli, "_load_rivers", step("load rivers"))
    monkeypatch.setattr(cli, "_store_center", step("store center"))
    monkeypatch.setattr(cli, "_load_land_cover", step("load land cover"))
    monkeypatch.setattr(cli, "_fit_model", fit)
    monkeypatch.setattr(cli, "_forecast", forecast)
    return recorded


def test_a_first_run_writes_settings_then_loads_fits_and_forecasts_in_order(
    tmp_path: Path, recorded: Recorded
) -> None:
    assert cli.main(RUN) == 0

    assert recorded.steps == ["database up", "find sources", *LOADS_AND_FIT, "forecast"]
    assert (tmp_path / "circles" / "zzex.toml").is_file()
    assert stored_fit_inputs(Path("models/zzex.json")) == fit_inputs(
        Path("audubon"), Path("circles/zzex.toml"), [], None
    )
    (forecast,) = recorded.forecasts
    assert forecast.model == Path("models/zzex.json")
    assert forecast.date == date(2026, 12, 19)
    assert forecast.open is True
    assert forecast.participants is None


def test_a_second_run_reuses_the_settings_loads_and_fit(recorded: Recorded) -> None:
    cli.main(RUN)
    recorded.steps.clear()

    assert cli.main(RUN) == 0

    assert recorded.steps == ["database up", "forecast"]


def _change_download(tmp_path: Path) -> None:
    report = next((tmp_path / "audubon").glob("*Weather_Report.csv"))
    report.write_bytes(report.read_bytes() + b"\n")


def _change_settings(tmp_path: Path) -> None:
    settings = tmp_path / "circles" / "zzex.toml"
    settings.write_text(settings.read_text(encoding="utf-8") + "# edited\n", encoding="utf-8")


@pytest.mark.parametrize(
    "change", [_change_download, _change_settings], ids=["download", "settings"]
)
def test_a_changed_download_or_settings_reloads_and_refits(
    tmp_path: Path, recorded: Recorded, change: Callable[[Path], None]
) -> None:
    cli.main(RUN)
    change(tmp_path)
    recorded.steps.clear()

    assert cli.main(RUN) == 0

    assert recorded.steps == ["database up", *LOADS_AND_FIT, "forecast"]


def test_a_changed_report_files_supplement_reloads_and_refits(
    tmp_path: Path, recorded: Recorded
) -> None:
    cli.main(RUN)
    reports = tmp_path / "reports"
    shutil.copytree(tmp_path / "audubon", reports)
    settings = tmp_path / "circles" / "zzex.toml"
    settings.write_text(
        settings.read_text(encoding="utf-8")
        + '\n[[supplement]]\nsource = "file"\npath = "reports"\n',
        encoding="utf-8",
    )
    cli.main(RUN)
    recorded.steps.clear()
    report = next(reports.glob("*Weather_Report.csv"))
    report.write_bytes(report.read_bytes() + b"\n")

    cli.main(RUN)

    assert recorded.steps == ["database up", *LOADS_AND_FIT, "forecast"]


def test_a_missing_report_files_supplement_stops_before_loading(
    tmp_path: Path, recorded: Recorded
) -> None:
    cli.main(RUN)
    settings = tmp_path / "circles" / "zzex.toml"
    settings.write_text(
        settings.read_text(encoding="utf-8") + '\n[[supplement]]\nsource = "file"\npath = "nope"\n',
        encoding="utf-8",
    )
    recorded.steps.clear()

    with pytest.raises(SystemExit, match=r"run: .*No such file or directory: 'nope'"):
        cli.main(RUN)

    assert recorded.steps == ["database up"]


def test_a_zip_saved_on_another_day_reloads_and_refits(tmp_path: Path, recorded: Recorded) -> None:
    archive = tmp_path / "audubon.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for report in sorted((tmp_path / "audubon").iterdir()):
            zipped.write(report, report.name)
    run = ["run", "ZZEX", "--data", "audubon.zip", "--date", "2026-12-19"]
    cli.main(run)
    saved = time.mktime((2026, 12, 9, 12, 0, 0, 0, 0, -1))
    os.utime(archive, (saved, saved))
    recorded.steps.clear()

    cli.main(run)

    assert "fit models/zzex.json into output/zzex" in recorded.steps
    stored = stored_fit_inputs(tmp_path / "models" / "zzex.json")
    assert stored is not None
    assert stored.accessed_on == "2026-12-09"


def test_inputs_written_without_the_citation_date_refit(tmp_path: Path, recorded: Recorded) -> None:
    cli.main(RUN)
    inputs = inputs_path(tmp_path / "models" / "zzex.json")
    stored = json.loads(inputs.read_text(encoding="utf-8"))
    del stored["accessed_on"]
    inputs.write_text(json.dumps(stored), encoding="utf-8")
    recorded.steps.clear()

    cli.main(RUN)

    assert recorded.steps == ["database up", *LOADS_AND_FIT, "forecast"]


def test_a_model_file_without_its_inputs_is_refitted(tmp_path: Path, recorded: Recorded) -> None:
    cli.main(RUN)
    inputs_path(tmp_path / "models" / "zzex.json").unlink()
    recorded.steps.clear()

    cli.main(RUN)

    assert recorded.steps == ["database up", *LOADS_AND_FIT, "forecast"]


def test_a_model_of_another_format_is_refitted(tmp_path: Path, recorded: Recorded) -> None:
    cli.main(RUN)
    model = tmp_path / "models" / "zzex.json"
    stored = stored_fit_inputs(model)
    assert stored is not None
    write_fit_inputs(model, dataclasses.replace(stored, model_format=FORMAT - 1))
    recorded.steps.clear()

    cli.main(RUN)

    assert recorded.steps == ["database up", *LOADS_AND_FIT, "forecast"]


def test_a_failed_fit_after_a_change_refits_on_the_next_run(
    tmp_path: Path, recorded: Recorded, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli.main(RUN)
    fit = cli._fit_model
    _change_download(tmp_path)

    def failing_fit(*_args: object) -> None:
        raise RuntimeError("fit failed")

    monkeypatch.setattr(cli, "_fit_model", failing_fit)
    with pytest.raises(RuntimeError, match="fit failed"):
        cli.main(RUN)
    monkeypatch.setattr(cli, "_fit_model", fit)
    recorded.steps.clear()

    cli.main(RUN)

    assert recorded.steps == ["database up", *LOADS_AND_FIT, "forecast"]


def test_options_pass_through_and_land_cover_loads_only_when_asked(recorded: Recorded) -> None:
    cli.main(RUN)
    recorded.steps.clear()

    cli.main(
        [
            *RUN,
            "--participants",
            "78",
            "--effort",
            "party_hours=120",
            "--no-open",
            "--with-land-cover",
        ]
    )

    assert recorded.steps == ["database up", "load land cover", "forecast"]
    forecast = recorded.forecasts[-1]
    assert forecast.participants == 78
    assert forecast.effort == [("party_hours", 120.0)]
    assert forecast.open is False


def test_the_forecast_gets_every_option_the_forecast_command_reads(recorded: Recorded) -> None:
    forecast_command = cli._parser().parse_args(["forecast", "--date", "2026-12-19"])

    cli.main(RUN)

    assert set(vars(forecast_command)) - set(vars(recorded.forecasts[-1])) == {"circle"}


def test_settings_for_another_download_stop_before_loading(
    tmp_path: Path, recorded: Recorded
) -> None:
    cli.main(RUN)
    shutil.copytree(tmp_path / "audubon", tmp_path / "newer")
    recorded.steps.clear()

    with pytest.raises(SystemExit, match="reads its download from audubon, not newer"):
        cli.main(["run", "ZZEX", "--data", "newer", "--date", "2026-12-19"])

    assert recorded.steps == ["database up"]


def test_a_missing_download_stops_before_any_step(recorded: Recorded) -> None:
    with pytest.raises(SystemExit, match="no Audubon download at missing.zip"):
        cli.main(["run", "ZZEX", "--data", "missing.zip", "--date", "2026-12-19"])

    assert recorded.steps == []


def test_missing_docker_stops_before_any_work_and_says_where_to_get_it(
    tmp_path: Path, recorded: Recorded, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "run_compose", run_compose)
    monkeypatch.setattr(shutil, "which", lambda _name: None)

    with pytest.raises(SystemExit) as stopped:
        cli.main(RUN)

    assert str(stopped.value) == (
        f"database: Docker is not installed; install Docker with Compose from {DOCKER_INSTALL_URL}"
    )
    assert recorded.steps == []
    assert not (tmp_path / "circles").exists()


def test_inputs_hash_a_folder_by_each_file_name_and_content(tmp_path: Path) -> None:
    folder = tmp_path / "download"
    folder.mkdir()
    (folder / "a.csv").write_text("1", encoding="utf-8")
    settings = tmp_path / "x.toml"
    settings.write_text("", encoding="utf-8")
    first = fit_inputs(folder, settings, [], None)

    (folder / "a.csv").rename(folder / "b.csv")
    renamed = fit_inputs(folder, settings, [], None)

    assert renamed.download_sha256 != first.download_sha256
    assert renamed.settings_sha256 == first.settings_sha256


def test_unreadable_inputs_read_as_none(tmp_path: Path) -> None:
    model = tmp_path / "zzex.json"
    model.write_text("{}", encoding="utf-8")
    inputs_path(model).write_text('{"download_sha256": "x"}', encoding="utf-8")

    assert stored_fit_inputs(model) is None

    write_fit_inputs(model, fit_inputs(model, model, [model], None))
    model.unlink()
    assert stored_fit_inputs(model) is None


def test_the_pooled_fit_logs_each_region_circles_and_what_a_cutoff_left_out(
    caplog: pytest.LogCaptureFixture,
) -> None:
    circles = tuple(
        RegionCircle(code, region, ()) for code, region in (("ZZA", "US-IL"), ("ZZB", "US-MN"))
    )
    region = RegionRead(circles, {"US-IL": Cutoff(40.7, frozenset({"ZZC", "ZZD"}))})

    with caplog.at_level(logging.INFO, logger=cli.__name__):
        cli._log_region(region, ["US-MN", "US-IL", "US-WI"])

    assert caplog.messages == [
        "US-IL: 1 circles north of 40.7, 2 left out",
        "US-MN: 1 circles",
        "US-WI: 0 circles",
    ]


def test_north_of_cuts_only_the_region_given_just_before_it() -> None:
    args = cli._parser().parse_args(
        ["pooled-fit", "--region", "US-MN", "--region", "US-IL", "--north-of", "40.7"]
    )

    assert args.region == ["US-MN", "US-IL"]
    assert args.north_of == {"US-IL": 40.7}
    assert cli._parser().parse_args(["pooled-fit", "--region", "US-MN"]).north_of == {}


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        pytest.param(
            ["--north-of", "40.7", "--region", "US-IL"],
            "--north-of must follow the --region it cuts",
            id="before-any-region",
        ),
        pytest.param(
            ["--region", "US-IL", "--north-of", "40.7", "--north-of", "41"],
            "--north-of is given twice for US-IL",
            id="twice-for-one-region",
        ),
        pytest.param(
            ["--region", "US-IL", "--north-of", "140"],
            "must be from -90 to 90, got 140",
            id="not-a-latitude",
        ),
    ],
)
def test_a_misplaced_north_of_stops_the_command(
    arguments: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        cli._parser().parse_args(["pooled-fit", *arguments])

    assert message in capsys.readouterr().err


def test_the_open_country_test_refuses_a_model_file_before_reading_anything() -> None:
    with pytest.raises(SystemExit, match="--open-country-snow is a test the forecast doesn't use"):
        cli._pooled_fit(
            EXAMPLE_CIRCLE,
            None,
            ["US-MN"],
            {},
            Path("results"),
            Path("models/bloomington.json"),
            Path(".cache/iemre"),
            [],
            Path(".cache/mrlc"),
        )
