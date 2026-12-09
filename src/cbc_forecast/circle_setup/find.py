import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Protocol
from zoneinfo import ZoneInfo

from cbc_forecast.circle import DAILY_NETWORK, DAILY_STATION, HOURLY_STATION
from cbc_forecast.circle_setup.dnr_lakes import LAKES_URL, IceInLake, parse_lakes
from cbc_forecast.circle_setup.geo import (
    CIRCLE_RADIUS_KM,
    around,
    distance_km,
    distance_to_box_km,
)
from cbc_forecast.circle_setup.iem_stations import (
    ASOS_NETWORK,
    CLIMATE_NETWORK,
    COOP_STATION,
    NETWORKS_URL,
    THREADED_RECORD,
    CountSeasons,
    Network,
    Station,
    parse_networks,
    parse_stations,
    snow_depth_share,
    snow_depth_url,
    stations_url,
)
from cbc_forecast.circle_setup.time_zone import parse_time_zone, time_zone_url
from cbc_forecast.circle_setup.usgs_gauges import (
    DischargeRecord,
    StreamGauge,
    discharge_records_url,
    parse_discharge_records,
    parse_stream_gauges,
    river_of,
    stream_gauges_url,
)
from cbc_forecast.land_cover.load import LatLon

logger = logging.getLogger(__name__)

HOURLY_REACH_KM = 60.0
HOURLY_STATIONS = 2
HOURLY_BEGINS_BY = date(1990, 12, 31)
DAILY_REACH_KM = 60.0
SNOW_SINCE = 1965
SNOW_SHARE = 0.9
NORTH_NEAREST_KM = 150.0
NORTH_FARTHEST_KM = 500.0
# 150 km of latitude, so a station far to the east or west doesn't count as north.
NORTH_DEGREES = 1.35
NORTH_STATIONS = 3
# Two records this close report the same place's snow.
SAME_PLACE_KM = 25.0
# Each check downloads a station's whole record since 1965.
MAX_SNOW_CHECKS = 8
LAKE_REACH_KM = 20.0
LAKE_REPORTS = 25
GAUGE_REACH_KM = 50.0
GAUGE_BEGINS_BY = date(1990, 12, 31)
GAUGE_RUNNING_DAYS = 365


class _Placed(Protocol):
    @property
    def place(self) -> LatLon: ...


class NoHourlyStationError(LookupError):
    """No airport station with a long hourly record near the center; the settings need one."""

    def __init__(self, center: LatLon) -> None:
        super().__init__(
            f"circle setup: no IEM airport station within {HOURLY_REACH_KM:.0f} km of"
            f" {center.lat},{center.lon} with hourly reports since {HOURLY_BEGINS_BY.year}"
        )
        self.center = center


class NoDailyRecordError(LookupError):
    """No daily climate record near the center that covers every count season."""

    def __init__(self, center: LatLon) -> None:
        super().__init__(
            f"circle setup: no online IEM daily climate record within {DAILY_REACH_KM:.0f} km"
            f" of {center.lat},{center.lon} that begins by {SNOW_SINCE}"
        )
        self.center = center


@dataclass(frozen=True)
class Nearby[T]:
    item: T
    distance_km: float


@dataclass(frozen=True)
class CheckedStation:
    """A climate record and its share of count-season days with a snow depth reading."""

    station: Station
    distance_km: float
    snow_share: float


@dataclass(frozen=True)
class RiverGauge:
    gauge: StreamGauge
    river: str
    distance_km: float
    record: DischargeRecord


@dataclass(frozen=True)
class FoundSources:
    """The public sources found for a circle; an empty tuple means the area has none."""

    time_zone: ZoneInfo
    hourly: tuple[Nearby[Station], ...]
    daily: CheckedStation
    north_snow: tuple[CheckedStation, ...]
    lakes: tuple[Nearby[IceInLake], ...]
    gauges: tuple[RiverGauge, ...]
    seasons: CountSeasons


def find_sources(get_bytes: Callable[[str], bytes], center: LatLon, today: date) -> FoundSources:
    """Searches IEM, USGS, and DNR listings near the center, and Open-Meteo for its zone.

    @raises NoHourlyStationError, NoDailyRecordError: the settings would lack airport weather.
    @raises IemFormatError, UsgsFormatError, DnrFormatError, OpenMeteoFormatError: a listing
        does not parse.
    """
    url = time_zone_url(center)
    zone = parse_time_zone(get_bytes(url), url)
    networks = parse_networks(get_bytes(NETWORKS_URL), NETWORKS_URL)
    seasons = count_seasons(today)

    def check(candidate: Nearby[Station]) -> CheckedStation:
        snow_url = snow_depth_url(candidate.item, seasons)
        share = snow_depth_share(get_bytes(snow_url), snow_url, candidate.item, seasons)
        logger.info(
            "%s %s: snow depth on %.0f%% of count-season days since %d",
            candidate.item.station_id,
            candidate.item.name,
            share * 100,
            seasons.first_year,
        )
        return CheckedStation(candidate.item, candidate.distance_km, share)

    asos = _stations(get_bytes, asos_networks(networks, center))
    climate = _stations(get_bytes, climate_networks(networks, center))
    return FoundSources(
        time_zone=zone,
        hourly=pick_hourly(center, asos),
        daily=pick_daily(center, climate, seasons, check),
        north_snow=pick_north_snow(center, climate, seasons, check),
        lakes=pick_lakes(center, parse_lakes(get_bytes(LAKES_URL), LAKES_URL)),
        gauges=_gauges(get_bytes, center, today),
        seasons=seasons,
    )


def count_seasons(today: date) -> CountSeasons:
    """Seasons from 1965 through the last one whose count period has ended."""
    last = today.year - 1 if today > date(today.year, 1, 5) else today.year - 2
    return CountSeasons(SNOW_SINCE, last)


def asos_networks(networks: Iterable[Network], center: LatLon) -> tuple[Network, ...]:
    return tuple(
        n
        for n in networks
        if ASOS_NETWORK.fullmatch(n.network_id)
        and distance_to_box_km(center, n.box) <= HOURLY_REACH_KM
    )


def climate_networks(networks: Iterable[Network], center: LatLon) -> tuple[Network, ...]:
    """State climate networks near enough for the daily record or the north snow search."""
    return tuple(
        n
        for n in networks
        if CLIMATE_NETWORK.fullmatch(n.network_id)
        and (
            distance_to_box_km(center, n.box) <= DAILY_REACH_KM
            or (
                distance_to_box_km(center, n.box) <= NORTH_FARTHEST_KM
                and n.box.north >= center.lat + NORTH_DEGREES
            )
        )
    )


def pick_hourly(center: LatLon, stations: Iterable[Station]) -> tuple[Nearby[Station], ...]:
    """The nearest online airports whose hourly archive begins by 1990.

    @raises NoHourlyStationError: none within reach.
    """
    candidates = _by_distance(
        center,
        (
            s
            for s in stations
            if s.is_online
            and s.archive_begin is not None
            and s.archive_begin <= HOURLY_BEGINS_BY
            and HOURLY_STATION.fullmatch(s.station_id)
        ),
    )
    chosen = tuple(c for c in candidates if c.distance_km <= HOURLY_REACH_KM)[:HOURLY_STATIONS]
    if not chosen:
        raise NoHourlyStationError(center)
    return chosen


def pick_daily(
    center: LatLon,
    stations: Iterable[Station],
    seasons: CountSeasons,
    check: Callable[[Nearby[Station]], CheckedStation],
) -> CheckedStation:
    """The first record within reach, threaded records first, with snow depth on 90% of
    count-season days; failing that, the one checked with the most.

    Where snow is rare, a record often leaves a snowless day blank, so none may reach 90%.

    @raises NoDailyRecordError: no record within reach to check.
    """
    candidates = [
        c for c in _climate_candidates(center, stations, seasons) if c.distance_km <= DAILY_REACH_KM
    ]
    if not candidates:
        raise NoDailyRecordError(center)
    checked: list[CheckedStation] = []
    for candidate in candidates[:MAX_SNOW_CHECKS]:
        checked.append(check(candidate))
        if checked[-1].snow_share >= SNOW_SHARE:
            break
    return max(checked, key=lambda c: c.snow_share)


def pick_north_snow(
    center: LatLon,
    stations: Iterable[Station],
    seasons: CountSeasons,
    check: Callable[[Nearby[Station]], CheckedStation],
) -> tuple[CheckedStation, ...]:
    """Up to 3 records well north, threaded records first, each with count-season snow
    depth, all in the first pick's network, since the settings name one network."""
    candidates = [
        c
        for c in _climate_candidates(center, stations, seasons)
        if NORTH_NEAREST_KM <= c.distance_km <= NORTH_FARTHEST_KM
        and c.item.place.lat >= center.lat + NORTH_DEGREES
    ]
    kept: list[CheckedStation] = []
    checks = 0
    for candidate in candidates:
        if len(kept) == NORTH_STATIONS or checks == MAX_SNOW_CHECKS:
            break
        if kept and _is_left_out(candidate.item, kept):
            continue
        checks += 1
        checked = check(candidate)
        if checked.snow_share >= SNOW_SHARE:
            kept.append(checked)
    return tuple(kept)


def pick_lakes(center: LatLon, lakes: Iterable[IceInLake]) -> tuple[Nearby[IceInLake], ...]:
    return tuple(
        n
        for n in _by_distance(
            center, (lake for lake in lakes if lake.ice_in_reports >= LAKE_REPORTS)
        )
        if n.distance_km <= LAKE_REACH_KM
    )


def pick_gauges(
    center: LatLon,
    gauges: Sequence[StreamGauge],
    records: Iterable[DischargeRecord],
    today: date,
) -> tuple[RiverGauge, ...]:
    """For each river with a gauge inside the circle, the nearest gauge on it with a long
    daily discharge record still running."""
    nearby = [n for n in _by_distance(center, gauges) if n.distance_km <= GAUGE_REACH_KM]
    rivers = dict.fromkeys(
        river
        for n in nearby
        if n.distance_km <= CIRCLE_RADIUS_KM and (river := river_of(n.item.name)) is not None
    )
    running_since = today - timedelta(days=GAUGE_RUNNING_DAYS)
    long_records = {
        r.site_id: r for r in records if r.begin <= GAUGE_BEGINS_BY and r.end >= running_since
    }
    chosen = (
        next(
            (
                RiverGauge(n.item, river, n.distance_km, long_records[n.item.site_id])
                for n in nearby
                if n.item.site_id in long_records and river_of(n.item.name) == river
            ),
            None,
        )
        for river in rivers
    )
    return tuple(sorted((c for c in chosen if c is not None), key=lambda c: c.distance_km))


def _gauges(
    get_bytes: Callable[[str], bytes], center: LatLon, today: date
) -> tuple[RiverGauge, ...]:
    box = around(center, GAUGE_REACH_KM)
    gauges_url, records_url = stream_gauges_url(box), discharge_records_url(box)
    return pick_gauges(
        center,
        parse_stream_gauges(get_bytes(gauges_url), gauges_url),
        parse_discharge_records(get_bytes(records_url), records_url),
        today,
    )


def _stations(
    get_bytes: Callable[[str], bytes], networks: Iterable[Network]
) -> tuple[Station, ...]:
    return tuple(
        station
        for network in networks
        for station in parse_stations(
            get_bytes(stations_url(network.network_id)),
            stations_url(network.network_id),
            network.network_id,
        )
    )


def _climate_candidates(
    center: LatLon, stations: Iterable[Station], seasons: CountSeasons
) -> list[Nearby[Station]]:
    """Online records old enough to cover every season, threaded records first, each group
    nearest first."""
    usable = [
        s
        for s in stations
        if s.is_online
        and s.archive_begin is not None
        and s.archive_begin <= seasons.first_day
        and DAILY_STATION.fullmatch(s.station_id)
        and DAILY_NETWORK.fullmatch(s.network)
    ]
    threaded = [s for s in usable if THREADED_RECORD.fullmatch(s.station_id)]
    coop = [s for s in usable if COOP_STATION.fullmatch(s.station_id)]
    return [*_by_distance(center, threaded), *_by_distance(center, coop)]


def _is_left_out(station: Station, kept: Sequence[CheckedStation]) -> bool:
    return station.network != kept[0].station.network or any(
        distance_km(station.place, k.station.place) < SAME_PLACE_KM for k in kept
    )


def _by_distance[T: _Placed](center: LatLon, items: Iterable[T]) -> list[Nearby[T]]:
    return sorted(
        (Nearby(item, distance_km(center, item.place)) for item in items),
        key=lambda n: n.distance_km,
    )
