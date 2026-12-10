import struct
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import pytest
from conftest import CENTRAL, EXAMPLE_CIRCLE

from cbc_forecast.airport_weather.iem import DailyObservation, HourlyObservation, Window
from cbc_forecast.airport_weather.load import WindowWeather
from cbc_forecast.cbc_results.load import ResultsSource
from cbc_forecast.circle import AirportStations, LakeIceSettings, NorthSnowStations
from cbc_forecast.forecast.data import MPH_PER_KNOT, Circle, NoSnowDepthError
from cbc_forecast.forecast.ebird import Sighting
from cbc_forecast.forecast.fetched import (
    BoundaryFormatError,
    FetchedReadings,
    fetch_readings,
    is_frozen,
    polygon_rings,
)
from cbc_forecast.lake_ice.dnr import Event, IceReport
from cbc_forecast.lake_ice.load import LakeIce, TrackedLake
from cbc_forecast.model.candidates import (
    GAUGES_ICED,
    LAKES_FROZEN,
    NORTH_SNOW,
    REGIONAL_LAKES_FROZEN,
)
from cbc_forecast.rivers.usgs import Gauge, Reading

COUNT_DATE = date(2026, 12, 19)
TODAY = date(2026, 12, 14)
WINDOW = Window(COUNT_DATE, CENTRAL)
STATIONS = AirportStations(hourly=("MSP", "FCM"), daily="MNTMSP", daily_network="MNCLIMATE")
JORDAN = Gauge("USGS-05330000", "Minnesota River", "Minnesota River near Jordan, MN")
ST_PAUL = Gauge("USGS-05331000", "Mississippi River", "Mississippi River at St. Paul, MN")
MANKATO = Gauge("USGS-05325000", "Minnesota River", "Mankato")
AITKIN = Gauge("USGS-05227500", "Mississippi River", "Aitkin")
NORTH, SOUTH, FAR = (
    TrackedLake("11111111", "North"),
    TrackedLake("22222222", "South"),
    TrackedLake("33333333", "Far"),
)
SETTINGS = replace(
    EXAMPLE_CIRCLE,
    north_snow=NorthSnowStations(daily=("MNTDLH", "MNTINL"), daily_network="MNCLIMATE"),
    lake_ice=LakeIceSettings("mn_dnr", (NORTH, SOUTH), (FAR,)),
    rivers=(JORDAN, ST_PAUL),
    ice_gauges=(MANKATO, AITKIN),
)
NO_WEATHER = WindowWeather(WINDOW, (), ())


def _readings(
    weather: WindowWeather = NO_WEATHER,
    north_snow: tuple[DailyObservation, ...] = (),
    rivers: tuple[Reading, ...] = (),
    lakes: tuple[LakeIce, ...] = (),
) -> FetchedReadings:
    return FetchedReadings(weather, north_snow, rivers, lakes)


def _discharge(gauge: Gauge, day: str, value: float, *qualifiers: str) -> Reading:
    return Reading(gauge.site_id, date.fromisoformat(day), "discharge_cfs", value, True, qualifiers)


def _lake(lake: TrackedLake, *reports: tuple[Event, str]) -> LakeIce:
    return LakeIce(
        lake,
        45.0,
        -93.0,
        tuple(IceReport(event, date.fromisoformat(day), "made up") for event, day in reports),
    )


def test_observed_hours_take_the_first_station_then_its_latest_report() -> None:
    noon = datetime(2026, 12, 14, 18, tzinfo=UTC)
    hourly = (
        HourlyObservation("FCM", noon, 10.0, 8.0, None, None, None),
        HourlyObservation("MSP", noon + timedelta(minutes=53), 20.0, None, None, None, None),
        HourlyObservation("MSP", noon + timedelta(minutes=5), 18.0, 4.0, None, None, None),
        # Outside the window.
        HourlyObservation("MSP", WINDOW.ends_at, 99.0, 99.0, None, None, None),
    )
    daily = (
        DailyObservation("MNTMSP", date(2026, 12, 12), 2.0, 0.0),
        DailyObservation("MNTMSP", date(2026, 12, 13), 3.0, 0.0),
        DailyObservation("MNTMSP", date(2026, 12, 14), None, None),
        # After today, so not known yet.
        DailyObservation("MNTMSP", date(2026, 12, 15), 9.0, 0.0),
    )
    readings = _readings(weather=WindowWeather(WINDOW, hourly, daily))

    observed = readings.observed(STATIONS, WINDOW, date(2026, 12, 14))

    assert observed.temperature_f == {noon: 20.0}
    # MSP's latest report in the hour has no wind, so its earlier one gives it.
    assert observed.wind_mph == {noon: pytest.approx(4.0 * MPH_PER_KNOT)}
    assert (observed.snow_depth_in, observed.snow_depth_on) == (3.0, date(2026, 12, 13))


def test_observed_with_no_snow_depth_says_which_record_and_through_when() -> None:
    daily = (DailyObservation("MNTMSP", date(2026, 12, 18), None, 0.0),)
    readings = _readings(weather=WindowWeather(WINDOW, (), daily))

    with pytest.raises(NoSnowDepthError, match="MNTMSP snow depth on or before 2026-12-18"):
        readings.observed(STATIONS, WINDOW, COUNT_DATE)


def _ewkb(*rings: list[tuple[float, float]]) -> str:
    """A polygon as PostGIS writes it: little-endian EWKB with SRID 4326, in hex."""
    data = struct.pack("<BII I", 1, 0x20000003, 4326, len(rings))
    for ring in rings:
        data += struct.pack(f"<I{2 * len(ring)}d", len(ring), *(v for p in ring for v in p))
    return data.hex().upper()


def _square(west: float, south: float, east: float, north: float) -> list[tuple[float, float]]:
    return [(west, south), (east, south), (east, north), (west, north), (west, south)]


def test_sightings_inside_the_boundary_are_kept_and_a_hole_leaves_its_points_out() -> None:
    boundary = _ewkb(_square(-94.0, 44.0, -93.0, 45.0), _square(-93.6, 44.4, -93.4, 44.6))
    circle = Circle("Example Lake", 44.5, -93.5, boundary, ResultsSource.MOU, (), None)
    inside = Sighting("Mallard", 44.2, -93.8)
    in_hole = Sighting("Smew", 44.5, -93.5)
    outside = Sighting("Snowy Owl", 45.2, -93.5)

    kept = _readings().inside_circle(circle, [inside, in_hole, outside])

    assert kept == [inside]


@pytest.mark.parametrize(
    "boundary",
    [
        pytest.param("0101000020E6100000", id="a point"),
        pytest.param("zz", id="not hex"),
        pytest.param(_ewkb(_square(0, 0, 1, 1))[:-8], id="cut short"),
    ],
)
def test_a_boundary_that_is_not_a_polygon_is_refused(boundary: str) -> None:
    with pytest.raises(BoundaryFormatError):
        polygon_rings(boundary)


@pytest.mark.parametrize(
    ("reports", "frozen"),
    [
        pytest.param((), False, id="no reports"),
        pytest.param((("ice_in", "2026-12-12"),), True, id="ice-in before"),
        pytest.param((("ice_in", "2026-12-20"),), False, id="ice-in after"),
        pytest.param((("ice_in", "2026-12-01"), ("ice_out", "2026-12-10")), False, id="ice-out"),
        pytest.param((("ice_out", "2026-12-10"), ("ice_in", "2026-12-10")), True, id="same day"),
        pytest.param((("ice_in", "2025-12-01"),), False, id="last winter"),
        pytest.param((("ice_in", "2027-01-05"),), False, id="later this winter"),
    ],
)
def test_a_lake_is_frozen_when_its_latest_report_this_winter_is_an_ice_in(
    reports: tuple[tuple[Event, str], ...], frozen: bool
) -> None:
    lake = _lake(NORTH, *reports)

    assert is_frozen(lake.reports, date(2026, 12, 18)) is frozen


def test_forecast_values_are_the_latest_before_the_count_in_its_window() -> None:
    north_snow = (
        DailyObservation("MNTDLH", date(2026, 12, 15), 3.0, None),
        DailyObservation("MNTDLH", date(2026, 12, 17), 5.0, None),
        DailyObservation("MNTDLH", date(2026, 12, 18), None, None),
        DailyObservation("MNTDLH", date(2026, 12, 19), 99.0, None),
    )
    rivers = (
        _discharge(JORDAN, "2026-12-17", 10000.0),
        _discharge(JORDAN, "2026-12-19", 1.0),
        # Before the window.
        _discharge(ST_PAUL, "2026-12-01", 500.0),
        _discharge(MANKATO, "2026-12-18", 1000.0, "ESTIMATED"),
        _discharge(AITKIN, "2026-12-18", 1000.0),
        replace(_discharge(AITKIN, "2026-12-18", 1000.0, "ESTIMATED"), is_approved=False),
    )
    lakes = (
        _lake(NORTH, ("ice_in", "2026-12-12")),
        # No ice-in yet this winter, so still open.
        _lake(SOUTH, ("ice_in", "2025-12-05")),
        _lake(FAR, ("ice_in", "2026-11-20"), ("ice_out", "2026-11-25")),
    )
    readings = _readings(north_snow=north_snow, rivers=rivers, lakes=lakes)

    values = readings.forecast_values(SETTINGS, WINDOW.first_day, COUNT_DATE)

    assert values == {
        NORTH_SNOW: pytest.approx(5.0),
        LAKES_FROZEN: pytest.approx(0.5),
        REGIONAL_LAKES_FROZEN: pytest.approx(0.0),
        GAUGES_ICED: pytest.approx(0.5),
        f"log10_discharge_cfs:{JORDAN.site_id}": pytest.approx(4.0),
    }


def test_forecast_values_without_readings_are_absent() -> None:
    assert _readings().forecast_values(SETTINGS, WINDOW.first_day, COUNT_DATE) == {}


def test_the_latest_discharge_in_the_window_is_by_gauge_in_site_order() -> None:
    rivers = (
        _discharge(ST_PAUL, "2026-12-17", 300.0),
        _discharge(JORDAN, "2026-12-16", 100.0),
        _discharge(JORDAN, "2026-12-19", 200.0),
        replace(_discharge(JORDAN, "2026-12-19", 9.0), measure="temperature_c"),
        _discharge(JORDAN, "2026-12-20", 900.0),
    )

    latest = _readings(rivers=rivers).latest_discharge(
        (ST_PAUL, JORDAN), WINDOW, {JORDAN.site_id: (150.0,)}
    )

    assert [(d.gauge, d.observed_on, d.discharge_cfs, d.past_discharges) for d in latest] == [
        (JORDAN.name, COUNT_DATE, 200.0, (150.0,)),
        (ST_PAUL.name, date(2026, 12, 17), 300.0, ()),
    ]


IEM_HOURLY = (
    "station,valid,tmpf,sknt,drct,gust,wxcodes,skyc1,skyc2,skyc3,skyc4\n"
    "MSP,2026-12-14 18:00,20.00,5.00,M,M,M,M,M,M,M\n"
)
IEM_DAILY = (
    "station,station_name,day,doy,snowd,precip\n"
    "MNTMSP,Minneapolis-St Paul Area,2026/12/13,347,3.0,0.0\n"
)
IEM_NORTH = (
    "station,station_name,day,doy,snowd,precip\nMNTDLH,Duluth Area,2026/12/17,351,12.0,0.0\n"
)


def _iem(url: str) -> bytes:
    if "asos.py" in url:
        return IEM_HOURLY.encode() if "station=MSP" in url else IEM_HOURLY.split("\n")[0].encode()
    return (IEM_NORTH if "MNTDLH" in url else IEM_DAILY).encode()


def _failing(url: str) -> bytes:
    raise OSError(f"no answer from {url}")


def test_downloads_that_fail_leave_their_measures_out_and_the_rest_in() -> None:
    readings = fetch_readings(_iem, _failing, _failing, SETTINGS, WINDOW, TODAY)

    assert [o.temperature_f for o in readings.weather.hourly] == [20.0]
    assert [o.snow_depth_in for o in readings.north_snow] == [12.0]
    assert (readings.rivers, readings.lakes) == ((), ())
    values = readings.forecast_values(SETTINGS, WINDOW.first_day, COUNT_DATE)
    assert values == {NORTH_SNOW: pytest.approx(12.0)}


def test_airport_weather_that_fails_to_download_stops_the_run() -> None:
    with pytest.raises(OSError, match="no answer"):
        fetch_readings(_failing, _failing, _failing, SETTINGS, WINDOW, TODAY)


def test_a_count_two_weeks_out_reads_snow_depth_from_before_its_window() -> None:
    window = Window(TODAY + timedelta(days=14), CENTRAL)
    asked: list[str] = []

    def iem(url: str) -> bytes:
        asked.append(url)
        header = "station,station_name,day,doy,snowd,precip\n"
        if "asos.py" in url:
            return b"station,valid,tmpf,sknt,drct,gust,wxcodes,skyc1,skyc2,skyc3,skyc4\n"
        if "day1=14" in url:
            return (header + "MNTMSP,Minneapolis-St Paul Area,2026/12/14,348,M,0.0\n").encode()
        return (
            header
            + "MNTMSP,Minneapolis-St Paul Area,2026/12/12,346,4.0,0.0\n"
            + "MNTMSP,Minneapolis-St Paul Area,2026/12/14,348,M,0.0\n"
        ).encode()

    readings = fetch_readings(
        iem, _failing, _failing, replace(SETTINGS, north_snow=None), window, TODAY
    )
    observed = readings.observed(STATIONS, window, TODAY)

    assert (observed.snow_depth_in, observed.snow_depth_on) == (4.0, date(2026, 12, 12))
    assert sum("coop.py" in url for url in asked) == 2
    assert [o.observed_on for o in readings.weather.daily].count(TODAY) == 1


def test_a_window_with_a_snow_depth_asks_for_no_earlier_record() -> None:
    asked: list[str] = []

    def iem(url: str) -> bytes:
        asked.append(url)
        return _iem(url)

    fetch_readings(iem, _failing, _failing, replace(SETTINGS, north_snow=None), WINDOW, TODAY)

    assert sum("coop.py" in url for url in asked) == 1
