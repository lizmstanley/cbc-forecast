import logging
import zipfile
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest
from conftest import CIRCLE_ID, FixtureFetcher

from cbc_forecast.cbc_results.download import (
    AudubonDownloadError,
    CircleDownload,
    read_download,
    read_report_files,
)
from cbc_forecast.cbc_results.load import ResultsSource
from cbc_forecast.cbc_results.names import load_current_names
from cbc_forecast.cbc_results.supplement import (
    SupplementConflictError,
    SupplementYearError,
    fetch_mou_supplement,
    with_supplements,
)
from cbc_forecast.cli import _warn_unused
from cbc_forecast.count_weather.codes import load_weather_codes

DOWNLOAD = Path(__file__).parent / "fixtures" / "audubon_download"
ACCESSED = date(2026, 12, 9)
NAMES = load_current_names()
SPECIES_HEADER = "abbrev,name,latitude,longitude,count_yr,cnt_dt,com_name,sci_name,how_many\n"
# Count 125 is already in the download, so the file's copy of it never loads.
NEWER_SPECIES = (
    SPECIES_HEADER
    + "ZZEX,Example Lake,,,125,12/14/2024,Canada Goose,Branta canadensis,1\n"
    + "ZZEX,Example Lake,,,126,12/20/2025,Canada Goose,Branta canadensis,610\n"
    + "ZZEX,Example Lake,,,126,12/20/2025,Snowy Owl,Bubo scandiacus,0\n"
    + "ZZOT,Other Place,,,126,12/21/2025,Mallard,Anas platyrhynchos,3\n"
)
NEWER_WEATHER = (
    "abbrev,count_yr,min_temp,max_temp,min_wind,max_wind,wind_direction,max_snow,still_water,"
    "moving_water,am_cloud,pm_cloud,am_rain_cond_names,pm_rain_cond_names,am_snow_cond_names,"
    "pm_snow_cond_names\n"
    "ZZEX,125,1,2,0,5,Calm,0,Open,Open,Clear,Clear,None,None,None,None\n"
    "ZZEX,126,8,19,3,12,North,6,Frozen,Partly Frozen,Cloudy,Cloudy,None,None,Light,None\n"
)


def _download() -> CircleDownload:
    return read_download(DOWNLOAD, "ZZEX", NAMES, ACCESSED)


def _mou() -> CircleDownload:
    return fetch_mou_supplement(FixtureFetcher(), CIRCLE_ID, NAMES, load_weather_codes())


def _report_folder(tmp_path: Path, weather: bool = False) -> Path:
    folder = tmp_path / "newer"
    folder.mkdir()
    (folder / "mine_CBC_Circle_Species_Report.csv").write_text(NEWER_SPECIES, encoding="utf-8")
    if weather:
        (folder / "mine_CBC_Weather_Report.csv").write_text(NEWER_WEATHER, encoding="utf-8")
    return folder


def test_mou_supplement_adds_only_counts_newer_than_the_download() -> None:
    download = _download()

    circle = with_supplements(download, [_mou()])

    counts = circle.results.counts
    assert counts[:2] == download.results.counts
    assert [(c.count_number, c.count_year, c.source) for c in counts] == [
        (124, 2023, ResultsSource.AUDUBON),
        (125, 2024, ResultsSource.AUDUBON),
        (126, 2025, ResultsSource.MOU),
    ]
    newest = counts[2]
    assert newest.participants == 26
    assert {(s.mou_bird_id, s.mou_status) for s in newest.species} == {(None, None)}
    assert circle.results.approximate_participants == {2025}
    # The MOU's weather summary rows for counts the download has are left out.
    assert {w.count_number for w in circle.weather} == {124, 125, 126}
    assert [w.count_number for w in circle.weather if w.weather_date is not None] == [126, 126]
    assert circle.results.center == download.results.center
    assert circle.results.name == download.results.name


def test_no_supplements_loads_the_download_alone() -> None:
    download = _download()

    assert with_supplements(download, []) == download


def test_report_files_supplement_needs_only_the_species_report(tmp_path: Path) -> None:
    circle = with_supplements(
        _download(), [read_report_files(_report_folder(tmp_path), "ZZEX", NAMES)]
    )

    counts = circle.results.counts
    assert [(c.count_number, c.source) for c in counts] == [
        (124, ResultsSource.AUDUBON),
        (125, ResultsSource.AUDUBON),
        (126, ResultsSource.FILE),
    ]
    assert counts[1].species[0].number_seen == 880
    assert [(s.species, s.number_seen, s.is_count_week) for s in counts[2].species] == [
        ("Canada Goose", 610, False),
        ("Snowy Owl", None, True),
    ]
    assert (counts[2].participants, counts[2].party_hours) == (None, None)
    assert {w.count_number for w in circle.weather} == {124, 125}


def test_report_files_supplement_loads_weather_for_its_newer_counts_from_a_zip(
    tmp_path: Path,
) -> None:
    folder = _report_folder(tmp_path, weather=True)
    archive = tmp_path / "newer.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for report in folder.iterdir():
            zipped.write(report, f"inner/{report.name}")
    download = _download()

    circle = with_supplements(download, [read_report_files(archive, "ZZEX", NAMES)])

    assert circle.weather[:2] == download.weather
    newest = circle.weather[2]
    assert (newest.count_number, newest.measurements.low_temp_f) == (126, 8)
    assert newest.measurements.precipitation_am == "light_snow"


def test_report_files_without_a_species_report_fail(tmp_path: Path) -> None:
    folder = tmp_path / "newer"
    folder.mkdir()
    (folder / "mine_CBC_Weather_Report.csv").write_text(NEWER_WEATHER, encoding="utf-8")

    with pytest.raises(AudubonDownloadError, match="needs exactly one file named"):
        read_report_files(folder, "ZZEX", NAMES)


def test_two_supplements_with_the_same_newer_count_fail(tmp_path: Path) -> None:
    report_files = read_report_files(_report_folder(tmp_path), "ZZEX", NAMES)

    with pytest.raises(
        SupplementConflictError,
        match="count 126 comes from both supplement 1 and supplement 2",
    ):
        with_supplements(_download(), [_mou(), report_files])


def test_supplement_count_off_audubon_numbering_fails() -> None:
    mou = _mou()
    shifted = replace(mou.results.counts[2], count_year=2026)
    off = replace(mou, results=replace(mou.results, counts=(shifted,)))

    with pytest.raises(SupplementYearError, match="supplement 1 gives count 126 as 2026"):
        with_supplements(_download(), [off])


def test_only_a_supplement_with_no_newer_count_is_named_in_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    mou = _mou()
    stale = replace(mou, results=replace(mou.results, counts=mou.results.counts[:2]))

    with caplog.at_level(logging.WARNING):
        _warn_unused([mou, stale], _download(), Path(".cache/moumn"))

    assert "supplement 1 " not in caplog.text
    assert "supplement 2 has no count after" in caplog.text
    assert "the download's last, 125" in caplog.text
