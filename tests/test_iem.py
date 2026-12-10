from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from conftest import CENTRAL

from cbc_forecast.airport_weather.iem import (
    DailyObservation,
    HourlyObservation,
    IemFormatError,
    Window,
    daily_url,
    hourly_url,
    parse_daily,
    parse_hourly,
)
from cbc_forecast.airport_weather.load import is_settled

FIXTURES = Path(__file__).parent / "fixtures" / "iem"
WINDOW = Window(date(2024, 12, 14), CENTRAL)
HOURLY_HEADER = b"station,valid,tmpf,sknt,drct,gust,wxcodes,skyc1,skyc2,skyc3,skyc4\n"


def _fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def test_window_runs_from_local_midnight_14_days_before_to_the_end_of_the_target_day() -> None:
    assert WINDOW.first_day == date(2024, 11, 30)
    assert WINDOW.starts_at == datetime(2024, 11, 30, 6, tzinfo=UTC)
    assert WINDOW.ends_at == datetime(2024, 12, 15, 6, tzinfo=UTC)


def test_hourly_url_asks_one_station_for_routine_reports_across_the_window() -> None:
    query = parse_qs(urlsplit(hourly_url("FCM", WINDOW)).query)

    assert query["station"] == ["FCM"]
    assert query["data"] == [
        "tmpf",
        "sknt",
        "drct",
        "gust",
        "wxcodes",
        "skyc1",
        "skyc2",
        "skyc3",
        "skyc4",
    ]
    assert (query["sts"], query["ets"]) == (["2024-11-30T06:00Z"], ["2024-12-15T06:00Z"])
    assert query["report_type"] == ["3"]


def test_daily_url_asks_for_each_station_across_the_window_days_inclusive() -> None:
    query = parse_qs(urlsplit(daily_url(("MNTDLH", "MN3303"), "MNCLIMATE", WINDOW)).query)

    assert query["stations"] == ["MNTDLH", "MN3303"]
    assert [query[k][0] for k in ("year1", "month1", "day1")] == ["2024", "11", "30"]
    assert [query[k][0] for k in ("year2", "month2", "day2")] == ["2024", "12", "14"]
    assert query["vars"] == ["snowd", "precip"]


def test_hourly_reports_read_as_utc_with_missing_values_null() -> None:
    observations = parse_hourly(_fixture("hourly_msp.csv"), "url", "MSP", WINDOW)

    assert observations == (
        HourlyObservation(
            "MSP",
            datetime(2024, 11, 30, 6, 53, tzinfo=UTC),
            17.0,
            13.0,
            330.0,
            24.0,
            "-SN BR",
            "BKN OVC",
        ),
        HourlyObservation(
            "MSP", datetime(2024, 11, 30, 7, 53, tzinfo=UTC), None, 14.0, None, None, None
        ),
        HourlyObservation(
            "MSP", datetime(2024, 12, 15, 5, 53, tzinfo=UTC), -3.0, None, 0.0, None, "FZFG", "VV"
        ),
    )


def test_daily_records_skip_comments_and_keep_trace_as_reported() -> None:
    observations = parse_daily(_fixture("daily_mntmsp.csv"), "url", ("MNTMSP",), WINDOW)

    assert observations == (
        DailyObservation("MNTMSP", date(2024, 11, 30), None, 0.0),
        DailyObservation("MNTMSP", date(2024, 12, 13), 0.0001, 0.0001),
        DailyObservation("MNTMSP", date(2024, 12, 14), 3.0, 0.25),
    )


def test_daily_records_keep_each_rows_station() -> None:
    body = (
        b"station,station_name,day,doy,snowd,precip\n"
        b"MNTDLH,Duluth Area,2024/12/14,349,12.0,0.1\n"
        b"MNTINL,International Falls Area,2024/12/14,349,M,M\n"
    )

    observations = parse_daily(body, "url", ("MNTDLH", "MNTINL"), WINDOW)

    assert observations == (
        DailyObservation("MNTDLH", date(2024, 12, 14), 12.0, 0.1),
        DailyObservation("MNTINL", date(2024, 12, 14), None, None),
    )


def test_daily_record_for_a_station_not_asked_for_is_a_format_error() -> None:
    body = b"station,station_name,day,doy,snowd,precip\nMNTMSP,x,2024/12/14,349,0.0,0.0\n"

    with pytest.raises(IemFormatError, match="station 'MNTMSP', asked for MNTDLH, MNTINL"):
        parse_daily(body, "url", ("MNTDLH", "MNTINL"), WINDOW)


def test_empty_download_has_no_reports() -> None:
    assert (
        parse_hourly(
            b"station,valid,tmpf,sknt,drct,gust,wxcodes,skyc1,skyc2,skyc3,skyc4\n",
            "url",
            "FCM",
            WINDOW,
        )
        == ()
    )


@pytest.mark.parametrize(
    ("body", "match"),
    [
        pytest.param(b"<html>Too many requests</html>", "columns", id="not csv"),
        pytest.param(
            b"station,valid,tmpf,sknt\nMSP,2024-12-01 00:53,1,2\n", "columns", id="no detail"
        ),
        pytest.param(
            HOURLY_HEADER + b"FCM,2024-12-01 00:53,1,2,M,M,M,M,M,M,M\n",
            "station 'FCM'",
            id="station",
        ),
        pytest.param(
            HOURLY_HEADER + b"MSP,2024-12-15 06:00,1,2,M,M,M,M,M,M,M\n",
            "outside",
            id="after window",
        ),
        pytest.param(
            HOURLY_HEADER + b"MSP,2024-12-01 00:53,cold,2,M,M,M,M,M,M,M\n", "'cold'", id="value"
        ),
    ],
)
def test_unexpected_hourly_download_is_a_format_error(body: bytes, match: str) -> None:
    with pytest.raises(IemFormatError, match=match):
        parse_hourly(body, "url", "MSP", WINDOW)


def test_daily_record_outside_the_window_is_a_format_error() -> None:
    body = b"station,station_name,day,doy,snowd,precip\nMNTMSP,x,2024/12/15,350,0.0,0.0\n"

    with pytest.raises(IemFormatError, match="outside"):
        parse_daily(body, "url", ("MNTMSP",), WINDOW)


def test_window_is_settled_three_days_after_it_ends() -> None:
    settled_at = WINDOW.ends_at + timedelta(days=3)

    assert not is_settled(WINDOW, settled_at - timedelta(seconds=1))
    assert is_settled(WINDOW, settled_at)
