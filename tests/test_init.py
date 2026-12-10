import logging
from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from cbc_forecast import cli
from cbc_forecast.circle import AudubonResults, load_circle_settings
from cbc_forecast.circle_setup.find import CheckedStation, FoundSources, Nearby
from cbc_forecast.circle_setup.iem_stations import CountSeasons, Station
from cbc_forecast.land_cover.load import LatLon

DOWNLOAD = Path(__file__).parent / "fixtures" / "audubon_download"
FOUND = FoundSources(
    time_zone=ZoneInfo("America/Chicago"),
    hourly=(
        Nearby(
            Station("XX_ASOS", "AAA", "A Airport", LatLon(45.0, -93.0), date(1931, 1, 1), True),
            1.0,
        ),
    ),
    daily=CheckedStation(
        Station("XXCLIMATE", "XXTCTY", "City Area", LatLon(45.0, -93.0), date(1871, 1, 1), True),
        1.0,
        1.0,
    ),
    north_snow=(),
    lakes=(),
    gauges=(),
    seasons=CountSeasons(1965, 2025),
)


@pytest.fixture
def searched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[LatLon]:
    """Runs from an empty folder, and records each center searched instead of searching."""
    monkeypatch.chdir(tmp_path)
    centers: list[LatLon] = []

    def find(_get_bytes: object, center: LatLon, _today: date) -> FoundSources:
        centers.append(center)
        return FOUND

    monkeypatch.setattr(cli, "find_sources", find)
    return centers


def test_init_writes_settings_for_the_circle_in_the_download(
    tmp_path: Path, searched: list[LatLon], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO):
        assert cli.main(["init", "ZZEX", "--data", str(DOWNLOAD)]) == 0

    settings = load_circle_settings(tmp_path / "circles" / "zzex.toml")
    # The latest count's center, not the first count's 45.0001,-93.0001.
    assert searched == [LatLon(45.0002, -93.0002)]
    assert settings.center == LatLon(45.0002, -93.0002)
    assert settings.results == AudubonResults("ZZEX", DOWNLOAD, (), (), None)
    assert "--circle zzex" in caplog.text


def test_init_keeps_an_existing_settings_file_without_force(
    tmp_path: Path, searched: list[LatLon]
) -> None:
    (tmp_path / "circles").mkdir()
    (tmp_path / "circles" / "zzex.toml").write_text("# edited\n", encoding="utf-8")

    with pytest.raises(SystemExit, match="exists; pass --force"):
        cli.main(["init", "ZZEX", "--data", str(DOWNLOAD)])

    assert (tmp_path / "circles" / "zzex.toml").read_text(encoding="utf-8") == "# edited\n"
    assert searched == []


def test_init_with_force_replaces_the_settings_file(tmp_path: Path, searched: list[LatLon]) -> None:
    (tmp_path / "circles").mkdir()
    (tmp_path / "circles" / "zzex.toml").write_text("# edited\n", encoding="utf-8")

    assert cli.main(["init", "ZZEX", "--data", str(DOWNLOAD), "--force"]) == 0

    assert load_circle_settings(tmp_path / "circles" / "zzex.toml").airport.hourly == ("AAA",)


def test_init_stops_for_a_circle_the_download_lacks(searched: list[LatLon]) -> None:
    with pytest.raises(SystemExit, match="no species rows for circle ZZNO"):
        cli.main(["init", "ZZNO", "--data", str(DOWNLOAD)])

    assert searched == []


def test_init_rejects_a_code_that_is_not_an_audubon_code(
    searched: list[LatLon], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        cli.main(["init", "../x", "--data", str(DOWNLOAD)])

    assert "must be 2 to 6 capital letters or digits" in capsys.readouterr().err
