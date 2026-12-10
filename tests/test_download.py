import logging
import os
import shutil
import time
import zipfile
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from cbc_forecast.cbc_results.audubon import AudubonFileError, AudubonResultsError
from cbc_forecast.cbc_results.download import (
    AudubonDownloadError,
    CountDayWeather,
    read_download,
    read_region,
    read_report_files,
)
from cbc_forecast.cbc_results.load import AudubonCircle, EffortDetail, SpeciesCount
from cbc_forecast.cbc_results.names import load_current_names
from cbc_forecast.count_weather.page import Measurements
from cbc_forecast.land_cover.load import LatLon

DOWNLOAD = Path(__file__).parent / "fixtures" / "audubon_download"
PREFIX = "20990101_Example_CBC_"
NAMES = load_current_names()


def _copy(tmp_path: Path) -> Path:
    folder = tmp_path / "download"
    shutil.copytree(DOWNLOAD, folder)
    return folder


def _zipped(tmp_path: Path, folder: Path = DOWNLOAD) -> Path:
    archive = tmp_path / "download.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zipped:
        for report in sorted(folder.iterdir()):
            zipped.write(report, report.name)
    return archive


def _replace(folder: Path, report: str, old: str, new: str) -> None:
    path = folder / f"{PREFIX}{report}.csv"
    text = path.read_text(encoding="utf-8-sig")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8-sig")


def test_folder_loads_only_the_circle_with_effort_weather_and_center() -> None:
    circle = read_download(DOWNLOAD, "ZZEX", NAMES)

    results = circle.results
    assert results.circle == AudubonCircle("ZZEX")
    assert results.name == "Example Lake"
    # The latest count's center, not the first count's.
    assert results.center == LatLon(lat=45.0002, lon=-93.0002)
    # Count 126 lists a species with no number, so it found nothing and is left out. Count 124's
    # duplicate summary and car rows count once: 20.5 + 42 hours.
    assert [
        (c.count_number, c.count_year, c.count_date, c.participants, c.party_hours)
        for c in results.counts
    ] == [
        (124, 2023, date(2023, 12, 16), 31, Decimal("62.5")),
        (125, 2024, date(2024, 12, 14), 28, None),
    ]
    assert results.counts[0].species == (
        SpeciesCount("Canada Goose", "Branta canadensis", "Canada Goose", 1204, False, None, None),
        SpeciesCount(
            "Thayer's Gull", "Larus glaucoides thayeri", "Iceland Gull", None, True, None, None
        ),
        SpeciesCount(
            "Dark-eyed Junco (Gray-headed)",
            "Junco hyemalis caniceps",
            "Dark-eyed Junco",
            2,
            False,
            None,
            None,
        ),
    )
    assert results.counts[1].species[0].number_seen == 880
    assert [(w.count_number, w.year, w.weather_date) for w in circle.weather] == [
        (124, 2023, None),
        (125, 2024, None),
    ]


def test_weather_maps_each_audubon_value_to_the_count_weather_columns() -> None:
    weather = read_download(DOWNLOAD, "ZZEX", NAMES).weather

    assert [w.measurements for w in weather] == [
        Measurements(
            low_temp_f=-4,
            high_temp_f=12,
            wind_low_mph=0,
            wind_low_direction="nw",
            wind_high_mph=15,
            wind_high_direction="nw",
            snow_depth_in=Decimal("4.50"),
            lake_ice="frozen",
            stream_ice="partly_open",
            cloud_am="partly_clear",
            cloud_pm="cloudy",
            # Snow lists Heavy among the parties; PM rain is Unknown, so PM is not known.
            precipitation_am="heavy_snow",
            precipitation_pm=None,
        ),
        Measurements(
            low_temp_f=30,
            high_temp_f=35,
            # A negative speed is no reading.
            wind_low_mph=None,
            wind_low_direction="calm",
            wind_high_mph=10,
            wind_high_direction="calm",
            snow_depth_in=Decimal("0.00"),
            lake_ice="open",
            stream_ice=None,
            cloud_am="fog",
            cloud_pm="local_fog",
            precipitation_am="rain_and_snow",
            precipitation_pm="heavy_rain",
        ),
    ]


def test_a_zip_is_dated_by_its_newest_report_entry(tmp_path: Path) -> None:
    archive = tmp_path / "download.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for day, report in zip((6, 5, 4, 3), sorted(DOWNLOAD.iterdir()), strict=True):
            zipped.writestr(
                zipfile.ZipInfo(report.name, (2026, 2, day, 10, 0, 0)), report.read_bytes()
            )
        zipped.writestr(zipfile.ZipInfo("readme.txt", (2026, 3, 1, 0, 0, 0)), "not a report")

    assert read_download(archive, "ZZEX", NAMES).results.accessed_on == date(2026, 2, 6)


def test_a_folder_is_dated_by_its_newest_report_file(tmp_path: Path) -> None:
    folder = _copy(tmp_path)
    for day, report in zip((6, 5, 4, 3), sorted(folder.iterdir()), strict=True):
        changed = time.mktime((2026, 2, day, 12, 0, 0, 0, 0, -1))
        os.utime(report, (changed, changed))
    later = time.mktime((2026, 3, 1, 12, 0, 0, 0, 0, -1))
    (folder / "notes.txt").write_text("not a report", encoding="utf-8")
    os.utime(folder / "notes.txt", (later, later))

    assert read_download(folder, "ZZEX", NAMES).results.accessed_on == date(2026, 2, 6)


def test_a_zip_report_with_no_date_names_the_download(tmp_path: Path) -> None:
    archive = tmp_path / "download.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for report in sorted(DOWNLOAD.iterdir()):
            zipped.writestr(
                zipfile.ZipInfo(report.name, (1980, 1, 1, 0, 0, 0)), report.read_bytes()
            )
    data = bytearray(archive.read_bytes())
    # Zeroes the DOS date of every central directory entry, as some zip tools write.
    start = data.find(b"PK\x01\x02")
    while start != -1:
        data[start + 14 : start + 16] = b"\x00\x00"
        start = data.find(b"PK\x01\x02", start + 4)
    archive.write_bytes(bytes(data))

    with pytest.raises(AudubonDownloadError, match="has a report with no valid date"):
        read_download(archive, "ZZEX", NAMES)


def test_report_files_carry_no_audubon_date(tmp_path: Path) -> None:
    assert read_report_files(DOWNLOAD, "ZZEX", NAMES).results.accessed_on is None


def test_the_zip_loads_the_same_as_its_folder(tmp_path: Path) -> None:
    from_zip = read_download(_zipped(tmp_path), "ZZEX", NAMES)

    assert len(from_zip.results.counts) == 2
    assert from_zip == read_download(DOWNLOAD, "ZZEX", NAMES)


def test_effort_and_weather_without_loaded_species_are_skipped_and_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        read_download(DOWNLOAD, "ZZEX", NAMES)

    assert "skipped effort_summary rows for counts [127]" in caplog.text
    assert "skipped effort_types rows for counts [127]" in caplog.text
    assert "skipped weather rows for counts [126]" in caplog.text


def test_bad_rows_for_counts_that_load_no_species_do_not_stop_the_load(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    folder = _copy(tmp_path)
    # Count 126 lists a species with no number; count 127 has no species rows at all.
    _replace(
        folder,
        "Effort_Summary_Report",
        "5,ZZOT",
        "6,ZZEX,Example Lake,127,US,7,0,0,0,0.0,0.0,0.0\n"
        "7,ZZEX,Example Lake,126,US,4,0,0,0,0.0,0.0,0.0\n5,ZZOT",
    )
    _replace(folder, "Weather_Report", "North,1.0", "Breezy,1.0")  # count 126

    with caplog.at_level(logging.WARNING):
        circle = read_download(folder, "ZZEX", NAMES)

    assert [c.count_number for c in circle.results.counts] == [124, 125]
    assert "skipped effort_summary rows for counts [126, 127]" in caplog.text


def test_summary_rows_that_differ_for_one_count_stop_the_load(tmp_path: Path) -> None:
    folder = _copy(tmp_path)
    _replace(
        folder,
        "Effort_Summary_Report",
        "2,ZZEX,Example Lake,124,US,31",
        "2,ZZEX,Example Lake,124,US,30",
    )

    with pytest.raises(AudubonResultsError, match="count 124 effort summary rows give different"):
        read_download(folder, "ZZEX", NAMES)


def test_weather_rows_that_differ_for_one_count_stop_the_load(tmp_path: Path) -> None:
    folder = _copy(tmp_path)
    _replace(
        folder,
        "Weather_Report",
        "4,ZZOT,Other Place,124",
        "5,ZZEX,Example Lake,124,1.0,2.0,3.0,4.0,South,0.0,0.0,Open,Open,Clear,Clear,None,None,"
        "None,None\n4,ZZOT,Other Place,124",
    )

    with pytest.raises(AudubonResultsError, match="count 124 weather rows differ"):
        read_download(folder, "ZZEX", NAMES)


def test_a_circle_not_in_the_download_says_so() -> None:
    with pytest.raises(AudubonResultsError, match="no species rows for circle ZZNO"):
        read_download(DOWNLOAD, "ZZNO", NAMES)


def test_a_download_missing_a_report_names_it(tmp_path: Path) -> None:
    folder = _copy(tmp_path)
    (folder / f"{PREFIX}Weather_Report.csv").unlink()

    with pytest.raises(AudubonDownloadError, match=r"\*_CBC_Weather_Report.csv, found \[\]"):
        read_download(_zipped(tmp_path, folder), "ZZEX", NAMES)


def test_a_path_that_is_neither_zip_nor_folder_says_so(tmp_path: Path) -> None:
    text = tmp_path / "download.csv"
    text.write_text("abbrev\n", encoding="utf-8")

    with pytest.raises(AudubonDownloadError, match="is not a zip file or a folder"):
        read_download(text, "ZZEX", NAMES)


def test_a_weather_value_the_loader_does_not_know_names_the_column_and_row(
    tmp_path: Path,
) -> None:
    folder = _copy(tmp_path)
    _replace(folder, "Weather_Report", "Calm,", "Breezy,")

    with pytest.raises(AudubonFileError, match="row 3: WIND DIRECTION has a value") as caught:
        read_download(folder, "ZZEX", NAMES)

    assert caught.value.path == folder / f"{PREFIX}Weather_Report.csv"


def test_a_report_missing_a_column_names_it(tmp_path: Path) -> None:
    folder = _copy(tmp_path)
    _replace(folder, "Effort_Many_Types_Report", "distance_unit,hours", "distance_unit,time")

    with pytest.raises(AudubonFileError, match=r"header lacks columns \['HOURS'\]"):
        read_download(folder, "ZZEX", NAMES)


def _effort(folder: Path) -> list[tuple[int, EffortDetail]]:
    return [(c.count_number, c.effort) for c in read_download(folder, "ZZEX", NAMES).results.counts]


def test_effort_detail_comes_from_both_effort_reports() -> None:
    # Count 124's repeated car row counts once; count 125 has no travel rows, so its miles are
    # unknown, while its summary's zeros load as zeros.
    assert _effort(DOWNLOAD) == [
        (124, EffortDetail(Decimal("10"), Decimal("100"), Decimal(1), Decimal(0), Decimal(0))),
        (125, EffortDetail(None, None, Decimal(0), Decimal(0), Decimal(0))),
    ]


def test_kilometers_load_as_miles(tmp_path: Path) -> None:
    folder = _copy(tmp_path)
    _replace(
        folder,
        "Effort_Many_Types_Report",
        "foot,10.000000000000000,Miles",
        "foot,10.000000000000000,Kilometers",
    )

    assert _effort(folder)[0][1].foot_miles == Decimal("6.21")


def test_a_unit_named_for_the_way_parties_traveled_leaves_its_miles_unknown(
    tmp_path: Path,
) -> None:
    folder = _copy(tmp_path)
    _replace(folder, "Effort_Many_Types_Report", "car,100.000000000000000,Miles", "car,100,car")

    detail = _effort(folder)[0][1]
    assert (detail.foot_miles, detail.car_miles) == (Decimal("10"), None)


def test_a_count_whose_parties_traveled_but_not_by_car_has_no_car_miles(tmp_path: Path) -> None:
    folder = _copy(tmp_path)
    for row in (2, 3):
        _replace(
            folder,
            "Effort_Many_Types_Report",
            f"{row},ZZEX,Example Lake,124,US,car,100.000000000000000,Miles,42.000000000000000\n",
            "",
        )

    assert _effort(folder)[0][1].car_miles == Decimal(0)


def test_summary_rows_that_differ_on_feeder_hours_leave_them_unknown_and_log_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    folder = _copy(tmp_path)
    _replace(
        folder,
        "Effort_Summary_Report",
        "1,ZZEX,Example Lake,124,US,31,2,10,10,1.000000000000000",
        "1,ZZEX,Example Lake,124,US,31,2,10,10,3.000000000000000",
    )

    with caplog.at_level(logging.WARNING):
        detail = _effort(folder)[0][1]

    assert (detail.feeder_hours, detail.owling_hours) == (None, Decimal(0))
    assert "count 124 effort summary rows give feeder hrs" in caplog.text


def test_negative_effort_detail_loads_as_unknown_and_logs_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    folder = _copy(tmp_path)
    _replace(
        folder,
        "Effort_Summary_Report",
        "3,ZZEX,Example Lake,125,US,28,0,0,0,0.000000000000000",
        "3,ZZEX,Example Lake,125,US,28,0,0,0,-1",
    )
    _replace(folder, "Effort_Many_Types_Report", "foot,10.000000000000000", "foot,-10")

    with caplog.at_level(logging.WARNING):
        effort = _effort(folder)

    # The count still loads, with only the impossible values unknown.
    assert [(n, e.foot_miles, e.car_miles, e.feeder_hours) for n, e in effort] == [
        (124, None, Decimal("100"), Decimal(1)),
        (125, None, None, None),
    ]
    assert "count 125 effort summary rows give feeder hrs ['-1']" in caplog.text


def test_a_count_whose_only_travel_row_names_no_way_of_travel_has_unknown_miles(
    tmp_path: Path,
) -> None:
    folder = _copy(tmp_path)
    path = folder / f"{PREFIX}Effort_Many_Types_Report.csv"
    with path.open("a", encoding="utf-8") as report:
        report.write("6,ZZEX,Example Lake,125,US,,,,\n")

    detail = _effort(folder)[1][1]
    assert (detail.foot_miles, detail.car_miles) == (None, None)


def test_a_region_loads_each_circle_in_it_with_numbers_effort_and_weather() -> None:
    (circle,) = read_region(DOWNLOAD, {"US-MN"}, NAMES)

    assert (circle.code, circle.region) == ("ZZEX", "US-MN")
    # Count 126 found nothing; Thayer's Gull on count 124 was count week only.
    assert [(c.count_number, c.year, dict(c.numbers)) for c in circle.counts] == [
        (124, 2023, {"Canada Goose": 1204, "Dark-eyed Junco": 2}),
        (125, 2024, {"Canada Goose": 880}),
    ]
    first, second = circle.counts
    # The duplicate car row counts once.
    assert (first.participants, first.foot_hours, first.car_hours) == (
        31,
        Decimal("20.5"),
        Decimal("42"),
    )
    assert (first.feeder_hours, first.owling_hours) == (Decimal(1), Decimal(0))
    assert first.weather == CountDayWeather(
        low_f=-4,
        high_f=12,
        max_wind_mph=15,
        snow_depth_in=Decimal("4.50"),
        still_water="frozen",
        moving_water="partly_open",
        snow_falling="heavy",
        rain_falling="none",
        fog=False,
    )
    # No travel rows: hours unknown, not 0.
    assert (second.participants, second.foot_hours, second.car_hours) == (28, None, None)
    assert second.weather is not None
    assert (second.weather.moving_water, second.weather.rain_falling, second.weather.fog) == (
        None,
        "heavy",
        True,
    )


def test_a_region_reads_only_its_own_circles() -> None:
    circles = read_region(DOWNLOAD, {"US-NE", "US-MN"}, NAMES)

    assert [(c.code, c.region, len(c.counts)) for c in circles] == [
        ("ZZEX", "US-MN", 2),
        ("ZZOT", "US-NE", 2),
    ]
    assert read_region(DOWNLOAD, {"US-WI"}, NAMES) == ()


def test_a_region_circle_with_a_species_row_that_does_not_parse_is_left_out(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    folder = _copy(tmp_path)
    _replace(folder, "Circle_Species_Report", "US,125,12/14/2024 0:00:00", "US,125,not a date")

    with caplog.at_level(logging.WARNING):
        circles = read_region(folder, {"US-NE", "US-MN"}, NAMES)

    assert [c.code for c in circles] == ["ZZOT"]
    assert "leaving out circle ZZEX" in caplog.text


def _add_species_row(folder: Path, number: str) -> None:
    path = folder / f"{PREFIX}Circle_Species_Report.csv"
    with path.open("a", encoding="utf-8") as report:
        report.write(
            "8,ZZEX,Example Lake,45.0002,-93.0002,US-MN,US,125,12/14/2024 0:00:00,"
            f"Canada Goose,Branta canadensis,{number},1,\n"
        )


def test_a_repeated_species_row_in_a_region_counts_once(tmp_path: Path) -> None:
    folder = _copy(tmp_path)
    _add_species_row(folder, "880")

    (circle,) = read_region(folder, {"US-MN"}, NAMES)

    assert circle.counts[1].numbers == {"Canada Goose": 880}


def test_a_region_count_listing_a_species_twice_with_two_numbers_is_left_out(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    folder = _copy(tmp_path)
    _add_species_row(folder, "12")

    with caplog.at_level(logging.WARNING):
        (circle,) = read_region(folder, {"US-MN"}, NAMES)

    # The circle keeps its other count.
    assert [c.count_number for c in circle.counts] == [124]
    assert "leaving out 1 counts in 1 circles that list a name twice" in caplog.text


def test_a_blank_repeat_of_a_found_species_keeps_the_count(tmp_path: Path) -> None:
    folder = _copy(tmp_path)
    _add_species_row(folder, "")

    (circle,) = read_region(folder, {"US-MN"}, NAMES)

    assert circle.counts[1].numbers == {"Canada Goose": 880}


def test_one_bad_effort_value_leaves_only_that_value_unknown(tmp_path: Path) -> None:
    folder = _copy(tmp_path)
    _replace(
        folder, "Effort_Many_Types_Report", "foot,10.000000000000000,Miles,20.5", "foot,10,Miles,x"
    )

    (circle,) = read_region(folder, {"US-MN"}, NAMES)

    first = circle.counts[0]
    assert (first.participants, first.foot_hours, first.car_hours) == (31, None, Decimal(42))


def test_region_weather_rows_that_differ_leave_that_count_weather_unknown(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    folder = _copy(tmp_path)
    path = folder / f"{PREFIX}Weather_Report.csv"
    with path.open("a", encoding="utf-8") as report:
        report.write(
            "5,ZZEX,Example Lake,124,0,1,0,1,Calm,0,0,Open,Open,Clear,Clear,None,None,None,None\n"
        )

    with caplog.at_level(logging.WARNING):
        (circle,) = read_region(folder, {"US-MN"}, NAMES)

    assert [c.weather is None for c in circle.counts] == [True, False]
    assert "circle ZZEX count 124 weather rows differ" in caplog.text
