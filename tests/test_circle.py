import argparse
import logging
import os
import time
import zipfile
from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from cbc_forecast.circle import (
    AirportStations,
    AudubonResults,
    CircleNameError,
    CircleSettingsError,
    LakeIceSettings,
    MouResults,
    NorthSnowStations,
    ReportFiles,
    circle_settings_path,
    load_circle_settings,
)
from cbc_forecast.cli import _accessed_on, _expected_effort, _with_given_effort, main
from cbc_forecast.lake_ice.load import TrackedLake
from cbc_forecast.land_cover.load import LatLon
from cbc_forecast.rivers.usgs import Gauge

CIRCLES = Path(__file__).parent.parent / "circles"
VALID = """
time_zone = "America/Denver"

[center]
lat = 40.0
lon = -105

[results]
source = "mou"
circle_id = 900

[airport_weather]
hourly_stations = ["DEN", "BJC"]
daily_station = "COTDEN"
daily_network = "COCLIMATE"
"""


def _settings_file(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "example.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_bloomington_settings_name_its_sources() -> None:
    settings = load_circle_settings(circle_settings_path("bloomington", CIRCLES))

    assert settings.results == AudubonResults(
        "MNBL",
        Path("audubon/20250205_FullSet_AllCountries_AllYears_CBC_Data_Request.zip"),
        (),
        (MouResults(157),),
        date(2026, 12, 9),
    )
    assert settings.center == LatLon(lat=44.8127, lon=-93.2199)
    assert settings.time_zone == ZoneInfo("America/Chicago")
    assert settings.airport == AirportStations(
        hourly=("MSP", "FCM"), daily="MNTMSP", daily_network="MNCLIMATE"
    )
    assert settings.north_snow == NorthSnowStations(
        daily=("MNTDLH", "MN3303", "MNTINL"), daily_network="MNCLIMATE"
    )
    assert [gauge.site_id for gauge in settings.rivers or ()] == ["USGS-05330000", "USGS-05331000"]


def test_settings_load_every_field(tmp_path: Path) -> None:
    settings = load_circle_settings(_settings_file(tmp_path, VALID))

    assert settings.center == LatLon(lat=40.0, lon=-105.0)
    assert settings.time_zone == ZoneInfo("America/Denver")
    assert settings.airport.hourly == ("DEN", "BJC")
    assert settings.north_snow is None
    assert settings.lake_ice is None
    assert settings.rivers is None
    assert settings.expected_effort == {}


def test_expected_effort_loads_each_measure_given(tmp_path: Path) -> None:
    text = VALID + "\n[expected_effort]\nparty_hours = 120\nowling_hours = 2.5\n"

    settings = load_circle_settings(_settings_file(tmp_path, text))

    assert settings.expected_effort == {"party_hours": 120.0, "owling_hours": 2.5}


@pytest.mark.parametrize(
    ("effort", "detail"),
    [
        pytest.param("boat_miles = 3", "expected_effort.boat_miles is not one of", id="unknown"),
        pytest.param("foot_miles = -1", "expected_effort.foot_miles must be 0 or more", id="neg"),
        pytest.param("foot_miles = nan", "expected_effort.foot_miles must be 0 or more", id="nan"),
        pytest.param('car_miles = "40"', "expected_effort.car_miles must be a number", id="text"),
    ],
)
def test_an_invalid_expected_effort_names_the_field(
    tmp_path: Path, effort: str, detail: str
) -> None:
    path = _settings_file(tmp_path, VALID + f"\n[expected_effort]\n{effort}\n")

    with pytest.raises(CircleSettingsError, match=detail):
        load_circle_settings(path)


def test_river_gauges_load_when_the_table_is_present(tmp_path: Path) -> None:
    text = VALID + (
        "[rivers]\n"
        'gauges = [{ site_id = "USGS-06714000", river = "South Platte River",'
        ' name = "South Platte River at Denver, CO" }]\n'
    )

    settings = load_circle_settings(_settings_file(tmp_path, text))

    assert settings.rivers == (
        Gauge("USGS-06714000", "South Platte River", "South Platte River at Denver, CO"),
    )


@pytest.mark.parametrize(
    ("gauges", "detail"),
    [
        ('[{ site_id = "06714000", river = "R", name = "N" }]', r"rivers.gauges 1 site_id"),
        ('[{ site_id = "USGS-06714000", name = "N" }]', r"rivers.gauges 1 river is missing"),
        (
            '[{ site_id = "USGS-06714000", river = "R", name = "A" },'
            ' { site_id = "USGS-06714000", river = "R", name = "B" }]',
            "rivers.gauges lists a gauge twice",
        ),
    ],
    ids=["no agency prefix", "no river", "repeated gauge"],
)
def test_an_invalid_gauge_names_the_field(tmp_path: Path, gauges: str, detail: str) -> None:
    text = VALID + f"[rivers]\ngauges = {gauges}\n"

    with pytest.raises(CircleSettingsError, match=detail):
        load_circle_settings(_settings_file(tmp_path, text))


def test_lake_ice_lakes_load_when_the_table_is_present(tmp_path: Path) -> None:
    text = VALID + (
        '[lake_ice]\nsource = "mn_dnr"\n'
        'lakes = [{ dnr_lake_id = "19002100", name = "Alimagnet" }]\n'
    )

    settings = load_circle_settings(_settings_file(tmp_path, text))

    assert settings.lake_ice == LakeIceSettings("mn_dnr", (TrackedLake("19002100", "Alimagnet"),))


def test_regional_lakes_and_ice_gauges_load_beside_the_local_ones(tmp_path: Path) -> None:
    text = VALID + (
        '[lake_ice]\nsource = "mn_dnr"\n'
        'lakes = [{ dnr_lake_id = "19002100", name = "Alimagnet" }]\n'
        'regional_lakes = [{ dnr_lake_id = "04013000", name = "Bemidji" }]\n'
        "[rivers]\n"
        'gauges = [{ site_id = "USGS-05330000", river = "Minnesota River", name = "Jordan" }]\n'
        'ice_gauges = [{ site_id = "USGS-05325000", river = "Minnesota", name = "Mankato" }]\n'
    )

    settings = load_circle_settings(_settings_file(tmp_path, text))

    assert settings.lake_ice == LakeIceSettings(
        "mn_dnr", (TrackedLake("19002100", "Alimagnet"),), (TrackedLake("04013000", "Bemidji"),)
    )
    assert settings.rivers == (Gauge("USGS-05330000", "Minnesota River", "Jordan"),)
    assert settings.ice_gauges == (Gauge("USGS-05325000", "Minnesota", "Mankato"),)


def test_bloomington_lists_regional_lakes_and_ice_gauges() -> None:
    settings = load_circle_settings(circle_settings_path("bloomington", CIRCLES))

    assert settings.lake_ice is not None
    assert len(settings.lake_ice.regional_lakes) == 16
    assert len(settings.ice_gauges) == 6


@pytest.mark.parametrize(
    ("text", "detail"),
    [
        (
            '[lake_ice]\nsource = "mn_dnr"\nlakes = [{ dnr_lake_id = "19002100", name = "A" }]\n'
            'regional_lakes = [{ dnr_lake_id = "04013000", name = "B" },'
            ' { dnr_lake_id = "04013000", name = "C" }]\n',
            "lake_ice.regional_lakes lists a lake twice",
        ),
        (
            '[rivers]\ngauges = [{ site_id = "USGS-05330000", river = "R", name = "J" }]\n'
            'ice_gauges = [{ site_id = "05325000", river = "R", name = "M" }]\n',
            r"rivers.ice_gauges 1 site_id",
        ),
    ],
    ids=["repeated regional lake", "ice gauge without agency prefix"],
)
def test_an_invalid_regional_entry_names_the_field(tmp_path: Path, text: str, detail: str) -> None:
    with pytest.raises(CircleSettingsError, match=detail):
        load_circle_settings(_settings_file(tmp_path, VALID + text))


@pytest.mark.parametrize(
    ("lakes", "detail"),
    [
        ('[{ dnr_lake_id = "1900210", name = "A" }]', r"lake_ice.lakes 1 dnr_lake_id invalid"),
        ('[{ dnr_lake_id = "19002100" }]', r"lake_ice.lakes 1 name is missing"),
        ('["19002100"]', "lake_ice.lakes must be a list of tables"),
        (
            '[{ dnr_lake_id = "19002100", name = "A" }, { dnr_lake_id = "19002100", name = "B" }]',
            "lake_ice.lakes lists a lake twice",
        ),
        ('[{ dnr_lake_id = "19002100", name = "A" }]', "lake_ice.source must be one of mn_dnr"),
    ],
    ids=["short id", "no name", "not tables", "repeated lake", "unknown source"],
)
def test_an_invalid_lake_names_the_field(tmp_path: Path, lakes: str, detail: str) -> None:
    source = "usgs" if "source" in detail else "mn_dnr"
    text = VALID + f'[lake_ice]\nsource = "{source}"\nlakes = {lakes}\n'

    with pytest.raises(CircleSettingsError, match=detail):
        load_circle_settings(_settings_file(tmp_path, text))


def test_north_snow_stations_load_when_the_table_is_present(tmp_path: Path) -> None:
    text = VALID + '[north_snow]\ndaily_stations = ["COTGJT"]\ndaily_network = "COCLIMATE"\n'

    settings = load_circle_settings(_settings_file(tmp_path, text))

    assert settings.north_snow == NorthSnowStations(daily=("COTGJT",), daily_network="COCLIMATE")


def test_a_north_snow_table_without_stations_names_the_field(tmp_path: Path) -> None:
    text = VALID + '[north_snow]\ndaily_network = "COCLIMATE"\n'

    with pytest.raises(CircleSettingsError, match="north_snow.daily_stations is missing"):
        load_circle_settings(_settings_file(tmp_path, text))


@pytest.mark.parametrize(
    ("old", "new", "detail"),
    [
        ("circle_id = 900\n", "", "results.circle_id is missing"),
        ("circle_id = 900", "circle_id = 0", "results.circle_id must be positive"),
        ("circle_id = 900", 'circle_id = "900"', "results.circle_id must be an integer"),
        ('"America/Denver"', '"Mountain"', "time_zone 'Mountain' is not a known time zone"),
        ('"America/Denver"', '"../../etc/passwd"', "is not a known time zone"),
        ("lat = 40.0", "lat = 95.0", "center.lat and lon out of range"),
        ("lat = 40.0", "lat = nan", "center.lat and lon out of range"),
        ('source = "mou"', 'source = "ebird"', "results.source must be one of mou, audubon"),
        ('["DEN", "BJC"]', "[]", "airport_weather.hourly_stations must be a non-empty list"),
        ('["DEN", "BJC"]', '["DEN", "den"]', "airport_weather.hourly_stations invalid value"),
        ('["DEN", "BJC"]', '["DEN", "DEN"]', "airport_weather.hourly_stations lists a value"),
        ('"COTDEN"', '"COTDEN1"', "airport_weather.daily_station invalid value"),
        ("[center]", "[centre]", "center is missing"),
    ],
    ids=[
        "no circle id",
        "zero circle id",
        "text circle id",
        "unknown zone",
        "zone path",
        "lat out of range",
        "lat not a number",
        "unknown results source",
        "no hourly stations",
        "lowercase station",
        "repeated station",
        "long daily station",
        "misspelled table",
    ],
)
def test_an_invalid_field_stops_the_load_and_names_it(
    tmp_path: Path, old: str, new: str, detail: str
) -> None:
    assert old in VALID
    path = _settings_file(tmp_path, VALID.replace(old, new))

    with pytest.raises(CircleSettingsError, match=detail) as caught:
        load_circle_settings(path)

    assert caught.value.path == path


def test_a_missing_settings_file_names_it(tmp_path: Path) -> None:
    with pytest.raises(CircleSettingsError, match="cannot read"):
        load_circle_settings(circle_settings_path("nowhere", tmp_path))


def test_a_settings_name_cannot_leave_the_circles_folder() -> None:
    with pytest.raises(CircleNameError, match="lowercase letters"):
        circle_settings_path("../secrets")


def test_a_settings_file_that_is_not_utf8_names_it(tmp_path: Path) -> None:
    path = tmp_path / "example.toml"
    path.write_bytes("# Montréal\n".encode("latin-1"))

    with pytest.raises(CircleSettingsError, match="not UTF-8 text"):
        load_circle_settings(path)


@pytest.mark.parametrize(
    ("command", "logged"),
    [
        ("load-north-snow", "no north_snow stations"),
        ("load-lake-ice", "no lake_ice source"),
        ("load-rivers", "no river gauges"),
    ],
    ids=["north snow", "lake ice", "rivers"],
)
def test_a_loader_skips_a_circle_without_its_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    command: str,
    logged: str,
) -> None:
    (tmp_path / "circles").mkdir()
    (tmp_path / "circles" / "example.toml").write_text(VALID, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    # A database or download would fail here, so reaching the log line proves neither ran.
    monkeypatch.setenv("DATABASE_URL", "postgresql://nobody@127.0.0.1:1/none")

    with caplog.at_level(logging.INFO):
        assert main([command, "--circle", "example"]) == 0

    assert logged in caplog.text


def test_an_audubon_circle_names_its_code_and_files(tmp_path: Path) -> None:
    text = VALID.replace(
        'source = "mou"\ncircle_id = 900',
        'source = "audubon"\naudubon_code = "ZZEX"\nfiles = ["audubon/a.csv", "audubon/b.csv"]',
    )

    settings = load_circle_settings(_settings_file(tmp_path, text))

    assert settings.results == AudubonResults(
        "ZZEX", None, (Path("audubon/a.csv"), Path("audubon/b.csv")), (), None
    )


MOU_RESULTS = '[results]\nsource = "mou"\ncircle_id = 900'
DOWNLOAD = '[audubon_download]\naudubon_code = "ZZEX"\npath = "audubon/request.zip"'


def test_an_audubon_download_lists_its_supplements_in_order(tmp_path: Path) -> None:
    text = VALID.replace(
        MOU_RESULTS,
        f"{DOWNLOAD}\n\n"
        '[[supplement]]\nsource = "file"\npath = "audubon/newer"\n\n'
        '[[supplement]]\nsource = "mou"\ncircle_id = 157',
    )

    settings = load_circle_settings(_settings_file(tmp_path, text))

    assert settings.results == AudubonResults(
        "ZZEX",
        Path("audubon/request.zip"),
        (),
        (ReportFiles(Path("audubon/newer")), MouResults(157)),
        None,
    )


def test_an_audubon_download_without_supplements_loads_alone(tmp_path: Path) -> None:
    settings = load_circle_settings(_settings_file(tmp_path, VALID.replace(MOU_RESULTS, DOWNLOAD)))

    assert settings.results == AudubonResults("ZZEX", Path("audubon/request.zip"), (), (), None)


@pytest.mark.parametrize(
    ("supplements", "message"),
    [
        pytest.param(
            '[[supplement]]\nsource = "ebird"',
            r"supplement 1 source must be one of mou, file",
            id="unknown source",
        ),
        pytest.param(
            '[[supplement]]\nsource = "mou"\ncircle_id = 0',
            r"supplement 1 circle_id must be positive",
            id="bad circle id",
        ),
        pytest.param(
            '[[supplement]]\nsource = "file"',
            r"supplement 1 path is missing",
            id="no path",
        ),
        pytest.param(
            '[[supplement]]\nsource = "mou"\ncircle_id = 157\n\n'
            '[[supplement]]\nsource = "mou"\ncircle_id = 157',
            "supplement 2 repeats supplement 1",
            id="twice",
        ),
    ],
)
def test_a_supplement_that_cannot_load_stops_with_its_field(
    tmp_path: Path, supplements: str, message: str
) -> None:
    text = VALID.replace(MOU_RESULTS, f"{DOWNLOAD}\n\n{supplements}")

    with pytest.raises(CircleSettingsError, match=message):
        load_circle_settings(_settings_file(tmp_path, text))


@pytest.mark.parametrize(
    "results",
    [
        pytest.param(MOU_RESULTS, id="mou"),
        pytest.param(
            '[results]\nsource = "audubon"\naudubon_code = "ZZEX"\nfiles = ["a.csv"]', id="files"
        ),
    ],
)
def test_a_supplement_without_an_audubon_download_stops(tmp_path: Path, results: str) -> None:
    text = VALID.replace(
        MOU_RESULTS, f'{results}\n\n[[supplement]]\nsource = "mou"\ncircle_id = 157'
    )

    with pytest.raises(CircleSettingsError, match=r"supplement needs an \[audubon_download\]"):
        load_circle_settings(_settings_file(tmp_path, text))


@pytest.mark.parametrize(
    "bird_data",
    [
        pytest.param("", id="neither"),
        pytest.param(f"{MOU_RESULTS}\n\n{DOWNLOAD}", id="both"),
    ],
)
def test_a_circle_needs_an_audubon_download_or_results_but_not_both(
    tmp_path: Path, bird_data: str
) -> None:
    text = VALID.replace(MOU_RESULTS, bird_data)

    with pytest.raises(CircleSettingsError, match=r"audubon_download or \[results\] must be set"):
        load_circle_settings(_settings_file(tmp_path, text))


AUDUBON_REPORT = Path(__file__).parent / "fixtures" / "audubon" / "count_report.csv"


def _audubon_circle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: str) -> None:
    (tmp_path / "circles").mkdir()
    text = VALID.replace(
        'source = "mou"\ncircle_id = 900',
        f'source = "audubon"\naudubon_code = "{code}"\nfiles = ["{AUDUBON_REPORT}"]',
    )
    (tmp_path / "circles" / "example.toml").write_text(text, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    # Each case stops before any database work.
    monkeypatch.setenv("DATABASE_URL", "postgresql://nobody@127.0.0.1:1/none")


def test_load_cbc_stops_when_the_audubon_files_are_for_another_circle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _audubon_circle(tmp_path, monkeypatch, "ZZXX")

    with pytest.raises(SystemExit) as caught:
        main(["load-cbc", "--circle", "example"])

    assert str(caught.value.code).endswith("for circle ZZEX, but the settings name ZZXX")


AUDUBON_DOWNLOAD = Path(__file__).parent / "fixtures" / "audubon_download"


def test_load_cbc_stops_for_a_folder_without_the_date_received(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "circles").mkdir()
    text = VALID.replace(
        MOU_RESULTS, f'[audubon_download]\naudubon_code = "ZZEX"\npath = "{AUDUBON_DOWNLOAD}"'
    )
    (tmp_path / "circles" / "example.toml").write_text(text, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE_URL", "postgresql://nobody@127.0.0.1:1/none")

    with pytest.raises(SystemExit, match="set accessed_on in \\[audubon_download\\]"):
        main(["load-cbc", "--circle", "example"])


def _saved_zip(tmp_path: Path) -> Path:
    archive = tmp_path / "download.zip"
    zipfile.ZipFile(archive, "w").close()
    saved = time.mktime((2026, 12, 9, 12, 0, 0, 0, 0, -1))
    os.utime(archive, (saved, saved))
    return archive


def test_a_zip_without_the_date_received_is_cited_on_its_file_date(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    archive = _saved_zip(tmp_path)

    with caplog.at_level(logging.INFO):
        accessed_on = _accessed_on(AudubonResults("ZZEX", archive, (), (), None), archive)

    assert accessed_on == date(2026, 12, 9)
    assert "the Audubon citation date is the zip's file date" in caplog.text


def test_the_date_received_in_the_settings_wins_over_the_zip_file_date(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    archive = _saved_zip(tmp_path)
    source = AudubonResults("ZZEX", archive, (), (), date(2026, 12, 1))

    with caplog.at_level(logging.INFO):
        accessed_on = _accessed_on(source, archive)

    assert accessed_on == date(2026, 12, 1)
    assert "the Audubon citation date is accessed_on in [audubon_download]" in caplog.text


def test_a_folder_with_the_date_received_is_cited_on_that_date() -> None:
    source = AudubonResults("ZZEX", AUDUBON_DOWNLOAD, (), (), date(2026, 12, 1))

    assert _accessed_on(source, AUDUBON_DOWNLOAD) == date(2026, 12, 1)


def test_an_audubon_download_reads_the_date_received(tmp_path: Path) -> None:
    text = VALID.replace(MOU_RESULTS, f"{DOWNLOAD}\naccessed_on = 2026-12-09")

    settings = load_circle_settings(_settings_file(tmp_path, text))

    assert settings.results == AudubonResults(
        "ZZEX", Path("audubon/request.zip"), (), (), date(2026, 12, 9)
    )


@pytest.mark.parametrize(
    "value",
    [
        pytest.param('"2026-12-09"', id="text"),
        pytest.param("2026-12-09T10:00:00", id="date and time"),
    ],
)
def test_a_date_received_that_is_not_a_date_stops_with_its_field(
    tmp_path: Path, value: str
) -> None:
    text = VALID.replace(MOU_RESULTS, f"{DOWNLOAD}\naccessed_on = {value}")

    with pytest.raises(CircleSettingsError, match="audubon_download.accessed_on must be a date"):
        load_circle_settings(_settings_file(tmp_path, text))


def test_load_weather_stops_for_an_audubon_circle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _audubon_circle(tmp_path, monkeypatch, "ZZEX")

    with pytest.raises(SystemExit, match="reads the MOU's published weather summary"):
        main(["load-weather", "--circle", "example"])


def test_the_effort_option_reads_a_measure_and_value() -> None:
    assert _expected_effort("owling_hours=2.5") == ("owling_hours", 2.5)


@pytest.mark.parametrize(
    ("text", "detail"),
    [
        pytest.param("boat_miles=3", "MEASURE one of party_hours", id="unknown"),
        pytest.param("party_hours", "MEASURE one of party_hours", id="no value"),
        pytest.param("party_hours=many", "party_hours must be a number", id="text"),
        pytest.param("party_hours=-1", "party_hours must be 0 or more", id="negative"),
        pytest.param("party_hours=inf", "party_hours must be 0 or more", id="infinite"),
    ],
)
def test_an_invalid_effort_option_names_the_problem(text: str, detail: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError, match=detail):
        _expected_effort(text)


def test_the_effort_option_replaces_the_settings_value_for_the_measures_it_names(
    tmp_path: Path,
) -> None:
    text = VALID + "\n[expected_effort]\nparty_hours = 120\nfeeder_hours = 6\n"
    settings = load_circle_settings(_settings_file(tmp_path, text))

    given = _with_given_effort(settings, [("party_hours", 150.0), ("car_miles", 40.0)])

    assert given.expected_effort == {"party_hours": 150.0, "feeder_hours": 6.0, "car_miles": 40.0}
