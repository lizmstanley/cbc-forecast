import json
import struct
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from cbc_forecast.airport_weather.iem import IemFormatError
from cbc_forecast.cbc_results.download import CirclePlace
from cbc_forecast.circle import AudubonResults, load_circle_settings
from cbc_forecast.circle_setup.dnr_lakes import LAKES_URL, IceInLake
from cbc_forecast.circle_setup.find import (
    CheckedStation,
    FoundSources,
    Nearby,
    NoDailyRecordError,
    NoHourlyStationError,
    RiverGauge,
    count_seasons,
    find_sources,
    pick_daily,
    pick_gauges,
    pick_north_snow,
)
from cbc_forecast.circle_setup.geo import Box, around, distance_km, distance_to_box_km
from cbc_forecast.circle_setup.iem_stations import (
    NETWORKS_URL,
    CountSeasons,
    Station,
    parse_networks,
    snow_depth_share,
    snow_depth_url,
    stations_url,
)
from cbc_forecast.circle_setup.settings_file import settings_text
from cbc_forecast.circle_setup.time_zone import time_zone_url
from cbc_forecast.circle_setup.usgs_gauges import (
    DischargeRecord,
    StreamGauge,
    discharge_records_url,
    parse_stream_gauges,
    plain_name,
    river_of,
    stream_gauges_url,
)
from cbc_forecast.lake_ice.load import TrackedLake
from cbc_forecast.land_cover.load import LatLon
from cbc_forecast.rivers.usgs import Gauge, UsgsFormatError

CENTER = LatLon(lat=45.0, lon=-93.0)
TODAY = date(2026, 12, 9)
SEASONS = CountSeasons(1965, 2025)
# A degree of latitude is about 111 km.
KM_PER_DEGREE = 111.19


def _north_of(km: float, east_km: float = 0.0) -> LatLon:
    return LatLon(lat=CENTER.lat + km / KM_PER_DEGREE, lon=CENTER.lon + east_km / 78.6)


def _station(
    station_id: str,
    place: LatLon,
    network: str = "XXCLIMATE",
    begin: date | None = date(1950, 1, 1),
    is_online: bool = True,
) -> Station:
    return Station(network, station_id, f"{station_id} name", place, begin, is_online)


def _extent(box: Box) -> str:
    corners = [
        (box.west, box.south),
        (box.west, box.north),
        (box.east, box.north),
        (box.east, box.south),
        (box.west, box.south),
    ]
    header = struct.pack("<BIIII", 1, 0x20000003, 4326, 1, len(corners))
    return (header + b"".join(struct.pack("<dd", x, y) for x, y in corners)).hex()


def _networks(boxes: Mapping[str, Box]) -> bytes:
    rows: list[dict[str, str | None]] = [
        {"id": name, "extent": _extent(box)} for name, box in boxes.items()
    ]
    rows.append({"id": "NO_BOX_ASOS", "extent": None})
    return json.dumps({"data": rows}).encode()


def _geojson_stations(network: str, stations: Sequence[tuple[str, LatLon, str | None]]) -> bytes:
    return json.dumps(
        {
            "features": [
                {
                    "properties": {
                        "network": network,
                        "sid": sid,
                        "sname": f"{sid} Airport",
                        "archive_begin": begin,
                        "online": True,
                    },
                    "geometry": {"type": "Point", "coordinates": [place.lon, place.lat]},
                }
                for sid, place, begin in stations
            ]
        }
    ).encode()


def _snow_csv(station: str, seasons: CountSeasons, blank_years: int = 0) -> bytes:
    """Daily snow depth for every count-season day, blank for the first `blank_years`."""
    lines = ["# IEM", "station,station_name,day,doy,snowd"]
    for year in range(seasons.first_year, seasons.last_year + 1):
        depth = "M" if year < seasons.first_year + blank_years else "2.0"
        days = [date(year, 12, d) for d in range(14, 32)] + [
            date(year + 1, 1, d) for d in range(1, 6)
        ]
        lines += [f"{station},X,{day:%Y/%m/%d},1,{depth}" for day in days]
    return "\n".join(lines).encode()


def _gauges(gauges: Sequence[tuple[str, str, LatLon]]) -> bytes:
    return json.dumps(
        {
            "features": [
                {
                    "id": site_id,
                    "properties": {"monitoring_location_name": name},
                    "geometry": {"coordinates": [place.lon, place.lat]},
                }
                for site_id, name, place in gauges
            ],
            "links": [],
        }
    ).encode()


def _records(records: Sequence[tuple[str, str | None, str | None]]) -> bytes:
    return json.dumps(
        {
            "features": [
                {"properties": {"monitoring_location_id": site, "begin": begin, "end": end}}
                for site, begin, end in records
            ],
            "links": [],
        }
    ).encode()


def _checker(
    shares: Mapping[str, float],
) -> tuple[list[str], Callable[[Nearby[Station]], CheckedStation]]:
    checked: list[str] = []

    def check(candidate: Nearby[Station]) -> CheckedStation:
        checked.append(candidate.item.station_id)
        return CheckedStation(
            candidate.item, candidate.distance_km, shares[candidate.item.station_id]
        )

    return checked, check


def test_distance_matches_a_degree_of_latitude() -> None:
    assert distance_km(CENTER, LatLon(46.0, -93.0)) == pytest.approx(KM_PER_DEGREE, abs=0.1)


def test_distance_to_box_is_zero_inside_and_to_the_nearest_edge_outside() -> None:
    box = Box(south=44.0, west=-94.0, north=46.0, east=-92.0)

    assert distance_to_box_km(CENTER, box) == 0
    assert distance_to_box_km(LatLon(47.0, -93.0), box) == pytest.approx(KM_PER_DEGREE, abs=0.1)


def test_around_holds_points_at_its_reach() -> None:
    box = around(CENTER, 50)
    east = LatLon(CENTER.lat, box.east)

    assert distance_km(CENTER, east) == pytest.approx(50, abs=0.5)
    assert box.north - CENTER.lat == pytest.approx(50 / KM_PER_DEGREE, abs=0.001)


def test_parse_networks_reads_each_extent_as_a_box() -> None:
    box = Box(south=43.5, west=-97.2, north=49.4, east=-89.5)

    networks = parse_networks(_networks({"XX_ASOS": box}), NETWORKS_URL)

    assert [(n.network_id, n.box) for n in networks] == [("XX_ASOS", box)]


def test_parse_networks_rejects_an_extent_that_is_not_a_polygon() -> None:
    body = json.dumps({"data": [{"id": "XX_ASOS", "extent": "0101000020E6100000"}]}).encode()

    with pytest.raises(IemFormatError, match="unexpected network list"):
        parse_networks(body, NETWORKS_URL)


def test_count_seasons_end_with_the_last_finished_count_period() -> None:
    assert count_seasons(date(2026, 12, 9)).last_year == 2025
    assert count_seasons(date(2026, 1, 5)).last_year == 2024
    assert count_seasons(date(2026, 1, 6)).last_year == 2025


def test_snow_depth_share_counts_count_season_days_with_a_reading() -> None:
    seasons = CountSeasons(2000, 2009)
    station = _station("XX0001", CENTER)
    url = snow_depth_url(station, seasons)

    share = snow_depth_share(_snow_csv("XX0001", seasons, blank_years=3), url, station, seasons)

    assert share == pytest.approx(0.7)


def test_snow_depth_share_rejects_another_station() -> None:
    station = _station("XX0001", CENTER)
    url = snow_depth_url(station, SEASONS)

    with pytest.raises(IemFormatError, match="asked for XX0001"):
        snow_depth_share(_snow_csv("XX0002", CountSeasons(2000, 2000)), url, station, SEASONS)


@pytest.mark.parametrize(
    ("name", "river"),
    [
        ("MINNESOTA RIVER NEAR JORDAN, MN", "Minnesota River"),
        ("MISSISSIPPI R AT 28TH AVE NE IN MINNEAPOLIS, MN", "Mississippi River"),
        ("RED RIVER OF THE NORTH AT FARGO, ND", "Red River of the North"),
        ("NINEMILE CREEK AT BLOOMINGTON, MN", None),
        ("UM 839.1 ROBERT STREET BRIDGE AT ST. PAUL, MN", None),
    ],
    ids=["near", "abbreviated", "of", "creek", "no-river"],
)
def test_river_of_reads_the_river_before_the_place(name: str, river: str | None) -> None:
    assert river_of(name) == river


def test_plain_name_keeps_place_words_lowercase_and_the_state_code() -> None:
    assert plain_name("MISSISSIPPI RIVER AT ST. PAUL, MN") == "Mississippi River at St. Paul, MN"


def test_pick_daily_takes_a_threaded_record_before_a_nearer_coop() -> None:
    stations = [_station("XX0001", _north_of(5)), _station("XXTCTY", _north_of(20))]
    checked, check = _checker({"XX0001": 1.0, "XXTCTY": 0.95})

    chosen = pick_daily(CENTER, stations, SEASONS, check)

    assert chosen.station.station_id == "XXTCTY"
    assert checked == ["XXTCTY"]


def test_pick_daily_takes_the_best_checked_when_none_reaches_the_bar() -> None:
    stations = [_station("XXTCTY", _north_of(5)), _station("XX0001", _north_of(10))]
    _, check = _checker({"XXTCTY": 0.6, "XX0001": 0.8})

    chosen = pick_daily(CENTER, stations, SEASONS, check)

    assert (chosen.station.station_id, chosen.snow_share) == ("XX0001", 0.8)


def test_pick_daily_skips_records_too_new_too_far_or_offline() -> None:
    stations = [
        _station("XX0001", _north_of(5), begin=date(1990, 1, 1)),
        _station("XX0002", _north_of(70)),
        _station("XX0003", _north_of(5), is_online=False),
        _station("XXC001", _north_of(1)),
    ]
    _, check = _checker({})

    with pytest.raises(NoDailyRecordError, match="within 60 km"):
        pick_daily(CENTER, stations, SEASONS, check)


def test_pick_north_snow_keeps_passing_records_in_the_first_picks_network() -> None:
    stations = [
        _station("XXTAAA", _north_of(200)),
        _station("YYTCCC", _north_of(250), "YYCLIMATE"),
        _station("XXTBBB", _north_of(300)),
        _station("XX0001", _north_of(205)),
        _station("YY0007", _north_of(220), "YYCLIMATE"),
        _station("XX0006", _north_of(310)),
        _station("XX0002", _north_of(400)),
        _station("XX0003", _north_of(450)),
        _station("XX0004", _north_of(100)),
        _station("XX0005", _north_of(10, east_km=300)),
    ]
    checked, check = _checker(
        {"XXTAAA": 0.5, "YYTCCC": 0.5, "XXTBBB": 0.95, "XX0001": 0.5, "XX0002": 1.0, "XX0003": 1.0}
    )

    chosen = pick_north_snow(CENTER, stations, SEASONS, check)

    assert [c.station.station_id for c in chosen] == ["XXTBBB", "XX0002", "XX0003"]
    # YY0007 is in another network and XX0006 at XXTBBB's place, so neither is downloaded;
    # XX0004 is too near and XX0005 is east, not north.
    assert checked == ["XXTAAA", "YYTCCC", "XXTBBB", "XX0001", "XX0002", "XX0003"]


def test_pick_north_snow_stops_at_the_check_limit() -> None:
    stations = [_station(f"XX{i:04d}", _north_of(150 + 30 * i)) for i in range(1, 11)]
    checked, check = _checker({s.station_id: 0.1 for s in stations})

    assert pick_north_snow(CENTER, stations, SEASONS, check) == ()
    assert len(checked) == 8


def test_pick_gauges_takes_the_nearest_long_running_gauge_on_each_river_through_the_circle() -> (
    None
):
    gauges = [
        StreamGauge("USGS-00000001", "BIG RIVER AT TOWN, ZZ", _north_of(2)),
        StreamGauge("USGS-00000002", "BIG R NEAR UPTOWN, ZZ", _north_of(30)),
        StreamGauge("USGS-00000003", "BIG RIVER AT FARTOWN, ZZ", _north_of(40)),
        StreamGauge("USGS-00000004", "SMALL RIVER AT EDGE, ZZ", _north_of(20)),
        StreamGauge("USGS-00000005", "SMALL RIVER NEAR FAR, ZZ", _north_of(25)),
        StreamGauge("USGS-00000006", "LITTLE CREEK AT TOWN, ZZ", _north_of(1)),
    ]
    records = [
        DischargeRecord("USGS-00000001", date(2004, 1, 1), date(2026, 12, 7)),
        DischargeRecord("USGS-00000002", date(1934, 1, 1), date(2026, 12, 7)),
        DischargeRecord("USGS-00000003", date(1900, 1, 1), date(2026, 12, 7)),
        DischargeRecord("USGS-00000005", date(1950, 1, 1), date(2026, 12, 7)),
        DischargeRecord("USGS-00000006", date(1950, 1, 1), date(2026, 12, 7)),
    ]

    chosen = pick_gauges(CENTER, gauges, records, TODAY)

    assert [(g.gauge.site_id, g.river) for g in chosen] == [("USGS-00000002", "Big River")]


def test_pick_gauges_skips_a_record_that_has_stopped() -> None:
    gauges = [
        StreamGauge("USGS-00000001", "BIG RIVER AT TOWN, ZZ", _north_of(2)),
        StreamGauge("USGS-00000002", "BIG RIVER NEAR UPTOWN, ZZ", _north_of(30)),
    ]
    records = [
        DischargeRecord("USGS-00000001", date(1934, 1, 1), date(2025, 12, 8)),
        DischargeRecord("USGS-00000002", date(1934, 1, 1), date(2025, 12, 9)),
    ]

    chosen = pick_gauges(CENTER, gauges, records, TODAY)

    assert [g.gauge.site_id for g in chosen] == ["USGS-00000002"]


def test_find_sources_reads_every_listing_and_picks_from_them() -> None:
    near = around(CENTER, 100)
    urls = {
        time_zone_url(CENTER): b'{"timezone": "America/Chicago"}',
        NETWORKS_URL: _networks(
            {"XX_ASOS": near, "XXCLIMATE": around(CENTER, 600), "QQ_ASOS": Box(0, 0, 1, 1)}
        ),
        stations_url("XX_ASOS"): _geojson_stations(
            "XX_ASOS",
            [
                ("AAA", _north_of(5), "1931-01-01"),
                ("BBB", _north_of(10), "1995-01-01"),
                ("CCC", _north_of(20), None),
                ("DDD", _north_of(30), "1983-01-01"),
                ("EEE", _north_of(40), "1980-01-01"),
            ],
        ),
        stations_url("XXCLIMATE"): _geojson_stations(
            "XXCLIMATE",
            [("XXTCTY", _north_of(8), "1871-01-01"), ("XXTNTH", _north_of(250), "1900-01-01")],
        ),
        LAKES_URL: json.dumps(
            {
                "status": "SUCCESS",
                "results": [
                    {
                        "id": "12345678",
                        "name": "Clear",
                        "lat": _north_of(5).lat,
                        "lon": CENTER.lon,
                        "ice_in_number_of_entries": 30,
                    },
                    {
                        "id": "12345679",
                        "name": "Few",
                        "lat": _north_of(6).lat,
                        "lon": CENTER.lon,
                        "ice_in_number_of_entries": 24,
                    },
                ],
            }
        ).encode(),
        stream_gauges_url(around(CENTER, 50)): _gauges(
            [("USGS-00000001", "BIG RIVER AT TOWN, ZZ", _north_of(3))]
        ),
        discharge_records_url(around(CENTER, 50)): _records(
            [("USGS-00000001", "1934-10-01T06:00:00+00:00", "2026-12-07T06:00:00+00:00")]
        ),
    }
    seasons = count_seasons(TODAY)
    for sid in ("XXTCTY", "XXTNTH"):
        station = _station(sid, CENTER, "XXCLIMATE")
        urls[snow_depth_url(station, seasons)] = _snow_csv(sid, seasons)
    requested: list[str] = []

    def get_bytes(url: str) -> bytes:
        requested.append(url)
        return urls[url]

    found = find_sources(get_bytes, CENTER, TODAY)

    assert found.time_zone == ZoneInfo("America/Chicago")
    assert [n.item.station_id for n in found.hourly] == ["AAA", "DDD"]
    assert (found.daily.station.station_id, found.daily.snow_share) == ("XXTCTY", 1.0)
    assert [s.station.station_id for s in found.north_snow] == ["XXTNTH"]
    assert [n.item.name for n in found.lakes] == ["Clear"]
    assert [g.gauge.site_id for g in found.gauges] == ["USGS-00000001"]
    assert stations_url("QQ_ASOS") not in requested


def test_find_sources_stops_without_an_hourly_station() -> None:
    urls = {
        time_zone_url(CENTER): b'{"timezone": "America/Chicago"}',
        NETWORKS_URL: _networks({"XX_ASOS": around(CENTER, 100)}),
        stations_url("XX_ASOS"): _geojson_stations("XX_ASOS", [("AAA", _north_of(5), None)]),
    }

    with pytest.raises(NoHourlyStationError, match="within 60 km"):
        find_sources(urls.__getitem__, CENTER, TODAY)


def test_usgs_listing_with_a_next_page_stops_instead_of_dropping_gauges() -> None:
    body = json.dumps({"features": [], "links": [{"rel": "next", "href": "x"}]}).encode()

    with pytest.raises(UsgsFormatError, match="too big"):
        parse_stream_gauges(body, "url")


def _found(north_snow: tuple[CheckedStation, ...] = ()) -> FoundSources:
    return FoundSources(
        time_zone=ZoneInfo("America/Chicago"),
        hourly=(Nearby(_station("AAA", _north_of(5), "XX_ASOS"), 5.0),),
        daily=CheckedStation(_station("XXTCTY", _north_of(8)), 8.0, 1.0),
        north_snow=north_snow,
        lakes=(Nearby(IceInLake("12345678", 'Clear "Big"', _north_of(5), 30), 5.0),),
        gauges=(
            RiverGauge(
                StreamGauge("USGS-00000001", "BIG RIVER AT TOWN, ZZ", _north_of(3)),
                "Big River",
                3.0,
                DischargeRecord("USGS-00000001", date(1934, 1, 1), date(2026, 12, 7)),
            ),
        ),
        seasons=SEASONS,
    )


def test_settings_text_loads_as_the_circle_settings(tmp_path: Path) -> None:
    place = CirclePlace("ZZEX", "Example\nLake", LatLon(45.0002, -93.0002))
    north = (CheckedStation(_station("XXTNTH", _north_of(250)), 250.0, 0.97),)
    path = tmp_path / "zzex.toml"

    path.write_text(settings_text(place, Path("audubon/download.zip"), _found(north)), "utf-8")
    settings = load_circle_settings(path)

    assert settings.center == LatLon(45.0002, -93.0002)
    assert settings.time_zone == ZoneInfo("America/Chicago")
    assert settings.results == AudubonResults("ZZEX", Path("audubon/download.zip"), (), (), None)
    assert settings.airport.hourly == ("AAA",)
    assert (settings.airport.daily, settings.airport.daily_network) == ("XXTCTY", "XXCLIMATE")
    assert settings.north_snow is not None and settings.north_snow.daily == ("XXTNTH",)
    assert settings.lake_ice is not None
    assert settings.lake_ice.lakes == (TrackedLake("12345678", 'Clear "Big"'),)
    assert settings.rivers == (Gauge("USGS-00000001", "Big River", "Big River at Town, ZZ"),)


def test_settings_text_leaves_out_a_source_the_area_lacks(tmp_path: Path) -> None:
    found = replace(_found(), north_snow=(), lakes=(), gauges=())
    place = CirclePlace("ZZEX", "Example Lake", LatLon(45.0002, -93.0002))
    path = tmp_path / "zzex.toml"

    text = settings_text(place, Path("audubon/download.zip"), found)
    path.write_text(text, "utf-8")
    settings = load_circle_settings(path)

    assert (settings.north_snow, settings.lake_ice, settings.rivers) == (None, None, None)
    assert "None found, so load-north-snow skips this circle." in text
    assert "None found, so load-lake-ice skips this circle." in text
    assert "None found, so load-rivers skips this circle." in text


@pytest.mark.parametrize(
    ("begin", "is_kept"),
    [(date(1990, 12, 31), True), (date(1991, 1, 1), False)],
    ids=["begins-in-1990", "begins-in-1991"],
)
def test_pick_gauges_keeps_a_record_that_begins_by_1990(begin: date, is_kept: bool) -> None:
    gauges = [StreamGauge("USGS-00000001", "BIG RIVER AT TOWN, ZZ", _north_of(2))]
    records = [DischargeRecord("USGS-00000001", begin, date(2026, 12, 7))]

    chosen = pick_gauges(CENTER, gauges, records, TODAY)

    assert bool(chosen) is is_kept
