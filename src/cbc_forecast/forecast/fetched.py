import http.client
import logging
import math
import struct
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from statistics import fmean

from cbc_forecast.airport_weather.iem import (
    DailyObservation,
    HourlyObservation,
    IemFormatError,
    Window,
    daily_url,
    parse_daily,
)
from cbc_forecast.airport_weather.load import WindowWeather, fetch_window
from cbc_forecast.circle import AirportStations, CircleSettings
from cbc_forecast.forecast.count_day import Observed
from cbc_forecast.forecast.data import MPH_PER_KNOT, Circle, NoSnowDepthError
from cbc_forecast.forecast.ebird import Sighting
from cbc_forecast.lake_ice.dnr import DnrFormatError, IceReport, NoIceInError
from cbc_forecast.lake_ice.load import LakeIce, TrackedLake, fetch_lake_ice
from cbc_forecast.model.candidates import named_values
from cbc_forecast.north_snow import load as north_snow
from cbc_forecast.rivers import load as rivers
from cbc_forecast.rivers.load import LatestDischarge
from cbc_forecast.rivers.usgs import Gauge, Reading, UsgsFormatError

logger = logging.getLogger(__name__)

DISCHARGE = "discharge_cfs"
ICE_MARK = "ESTIMATED"
WKB_POLYGON = 3
WKB_SRID_FLAG = 0x20000000


class BoundaryFormatError(ValueError):
    """A circle's boundary is not a 2D polygon in hex EWKB."""

    def __init__(self, detail: str) -> None:
        super().__init__(f"circle boundary: {detail}")
        self.detail = detail


@dataclass(frozen=True)
class FetchedReadings:
    """The public readings for one count's window, fetched for a forecast run without a
    database. Each answer matches what `DatabaseReadings` gives for the same readings stored.

    @param north_snow: empty when the circle has no stations up north or the download failed.
    @param rivers: daily means of the circle's river and ice gauges; empty when a download
        failed.
    @param lakes: every tracked lake's ice reports; empty when any lake's download failed.
    """

    weather: WindowWeather
    north_snow: tuple[DailyObservation, ...]
    rivers: tuple[Reading, ...]
    lakes: tuple[LakeIce, ...]

    def observed(self, stations: AirportStations, window: Window, today: date) -> Observed:
        """@raises NoSnowDepthError: the daily record has no snow depth in the span."""
        hourly = [
            o for o in self.weather.hourly if window.starts_at <= o.observed_at < window.ends_at
        ]
        temperatures = _by_hour(hourly, stations.hourly, lambda o: o.temperature_f)
        knots = _by_hour(hourly, stations.hourly, lambda o: o.wind_speed_kt)
        through = min(today, window.target - timedelta(days=1))
        depths = [
            (o.observed_on, depth)
            for o in self.weather.daily
            if o.station == stations.daily
            and o.observed_on <= through
            and (depth := o.snow_depth_in) is not None
        ]
        if not depths:
            raise NoSnowDepthError(stations.daily, through)
        observed_on, depth = max(depths)
        return Observed(
            temperatures,
            {hour: value * MPH_PER_KNOT for hour, value in knots.items()},
            snow_depth_in=depth,
            snow_depth_on=observed_on,
        )

    def inside_circle(self, circle: Circle, sightings: Sequence[Sighting]) -> list[Sighting]:
        """@raises BoundaryFormatError: the circle's boundary doesn't parse."""
        rings = polygon_rings(circle.boundary)
        return [s for s in sightings if covers(rings, s.lon, s.lat)]

    def latest_discharge(
        self, gauges: Sequence[Gauge], window: Window, past: Mapping[str, tuple[float, ...]]
    ) -> tuple[LatestDischarge, ...]:
        """One entry per gauge with a discharge in the count's window, in site order."""
        latest = (
            (gauge, self._latest(gauge.site_id, window.first_day, window.target))
            for gauge in sorted(gauges, key=lambda g: g.site_id)
        )
        return tuple(
            LatestDischarge(gauge.name, r.observed_on, r.value, past.get(gauge.site_id, ()))
            for gauge, r in latest
            if r is not None
        )

    def forecast_values(
        self, settings: CircleSettings, first_day: date, count_date: date
    ) -> dict[str, float]:
        """The latest value of each candidate before the count, from `first_day` on; a
        candidate with no reading in that time is absent."""
        day_before = count_date - timedelta(days=1)
        lakes = settings.lake_ice
        latest = (self._latest(g.site_id, first_day, day_before) for g in settings.rivers or ())
        return named_values(
            settings,
            self._north_snow(settings, first_day, day_before),
            self._frozen_share(lakes.lakes if lakes else (), day_before),
            self._frozen_share(lakes.regional_lakes if lakes else (), day_before),
            self._iced_share(settings.ice_gauges, day_before),
            [None if r is None or r.value <= 0 else math.log10(r.value) for r in latest],
        )

    def _latest(self, site_id: str, first_day: date, last_day: date) -> Reading | None:
        readings = [
            r
            for r in self.rivers
            if r.site_id == site_id
            and r.measure == DISCHARGE
            and first_day <= r.observed_on <= last_day
        ]
        return max(readings, key=lambda r: r.observed_on, default=None)

    def _north_snow(
        self, settings: CircleSettings, first_day: date, day_before: date
    ) -> float | None:
        stations = settings.north_snow.daily if settings.north_snow else ()
        latest = (
            max(
                (
                    o
                    for o in self.north_snow
                    if o.station == station
                    and o.snow_depth_in is not None
                    and first_day <= o.observed_on <= day_before
                ),
                key=lambda o: o.observed_on,
                default=None,
            )
            for station in stations
        )
        return _mean(o.snow_depth_in for o in latest if o is not None)

    def _frozen_share(self, tracked: Iterable[TrackedLake], day_before: date) -> float | None:
        ids = {lake.dnr_lake_id for lake in tracked}
        return _mean(
            float(is_frozen(ice.reports, day_before))
            for ice in self.lakes
            if ice.lake.dnr_lake_id in ids
        )

    def _iced_share(self, gauges: Sequence[Gauge], day_before: date) -> float | None:
        """Ice gauges are those whose approved records mark ice from the 1991 winter on, so an
        approved reading on a count-season day says whether ice reached the gauge."""
        sites = {gauge.site_id for gauge in gauges}
        return _mean(
            float(ICE_MARK in r.qualifiers)
            for r in self.rivers
            if r.site_id in sites
            and r.measure == DISCHARGE
            and r.observed_on == day_before
            and r.is_approved
        )


def fetch_readings(
    iem: Callable[[str], bytes],
    usgs: Callable[[str], bytes],
    dnr: Callable[[str], bytes],
    settings: CircleSettings,
    window: Window,
    today: date,
) -> FetchedReadings:
    """The airport weather must download; snow up north, rivers, or lake ice that doesn't
    leaves its measures out, and a species whose added measure has no reading takes its
    chance without it.

    @param today: the local day in the circle.
    @raises IemFormatError: an airport weather download does not parse.
    """
    return FetchedReadings(
        _fetch_airport_weather(iem, settings.airport, window, today),
        _fetch_north_snow(iem, settings, window),
        _fetch_rivers(usgs, settings, window),
        _fetch_lakes(dnr, settings),
    )


def _fetch_airport_weather(
    iem: Callable[[str], bytes], stations: AirportStations, window: Window, today: date
) -> WindowWeather:
    """The window's weather. A count two weeks out has a window that starts about today, before
    the daily record reports a snow depth, so the record is also fetched for the 14 days
    before the latest day `observed` can read."""
    weather = fetch_window(iem, stations, window)
    through = min(today, window.target - timedelta(days=1))
    if any(o.observed_on <= through and o.snow_depth_in is not None for o in weather.daily):
        return weather
    earlier = Window(through, window.zone)
    url = daily_url((stations.daily,), stations.daily_network, earlier)
    before = parse_daily(iem(url), url, (stations.daily,), earlier)
    return replace(
        weather, daily=(*(o for o in before if o.observed_on < window.first_day), *weather.daily)
    )


def _fetch_north_snow(
    iem: Callable[[str], bytes], settings: CircleSettings, window: Window
) -> tuple[DailyObservation, ...]:
    if settings.north_snow is None:
        return ()
    try:
        return north_snow.fetch_window(iem, settings.north_snow, window).depths
    except (OSError, http.client.HTTPException, IemFormatError) as err:
        logger.warning("snow depth up north not downloaded, so it is left out: %s", err)
        return ()


def _fetch_rivers(
    usgs: Callable[[str], bytes], settings: CircleSettings, window: Window
) -> tuple[Reading, ...]:
    by_site = {g.site_id: g for g in (*(settings.rivers or ()), *settings.ice_gauges)}
    try:
        return rivers.fetch_window(usgs, tuple(by_site.values()), window).readings
    except (OSError, http.client.HTTPException, UsgsFormatError) as err:
        logger.warning("river readings not downloaded, so they are left out: %s", err)
        return ()


def _fetch_lakes(dnr: Callable[[str], bytes], settings: CircleSettings) -> tuple[LakeIce, ...]:
    if settings.lake_ice is None:
        return ()
    tracked = {
        lake.dnr_lake_id: lake
        for lake in (*settings.lake_ice.lakes, *settings.lake_ice.regional_lakes)
    }
    try:
        return tuple(fetch_lake_ice(dnr, lake) for lake in tracked.values())
    except (OSError, http.client.HTTPException, DnrFormatError, NoIceInError) as err:
        logger.warning("lake ice not downloaded, so it is left out: %s", err)
        return ()


def winter(day: date) -> int:
    """Six months back puts a December or January ice-in and the next spring's ice-out in one
    winter, numbered like the count year."""
    return day.year if day.month > 6 else day.year - 1


def is_frozen(reports: Iterable[IceReport], day: date) -> bool:
    """Whether the lake's latest report on or before the day, in the day's winter, is an
    ice-in. A lake with no ice-in reported yet this winter is open."""
    this_winter = [r for r in reports if winter(r.reported_on) == winter(day)]
    if not any(r.event == "ice_in" for r in this_winter):
        return False
    so_far = [r for r in this_winter if r.reported_on <= day]
    if not so_far:
        return False
    last_day = max(r.reported_on for r in so_far)
    return any(r.event == "ice_in" for r in so_far if r.reported_on == last_day)


def polygon_rings(boundary: str) -> list[list[tuple[float, float]]]:
    """The rings of a polygon in hex EWKB, as PostGIS writes it, each as (lon, lat) points.

    @raises BoundaryFormatError: not a 2D polygon.
    """
    try:
        data = bytes.fromhex(boundary)
        order = "<" if data[:1] == b"\x01" else ">"
        (kind,) = struct.unpack_from(f"{order}I", data, 1)
    except (ValueError, struct.error) as err:
        raise BoundaryFormatError(str(err)) from err
    if kind & ~WKB_SRID_FLAG != WKB_POLYGON:
        raise BoundaryFormatError(f"geometry type {kind:#x} is not a 2D polygon")
    try:
        return _rings(data, order, 9 if kind & WKB_SRID_FLAG else 5)
    except struct.error as err:
        raise BoundaryFormatError(str(err)) from err


def _rings(data: bytes, order: str, offset: int) -> list[list[tuple[float, float]]]:
    (ring_count,) = struct.unpack_from(f"{order}I", data, offset)
    offset += 4
    rings = []
    for _ in range(ring_count):
        (point_count,) = struct.unpack_from(f"{order}I", data, offset)
        values = struct.unpack_from(f"{order}{2 * point_count}d", data, offset + 4)
        rings.append(list(zip(values[::2], values[1::2], strict=True)))
        offset += 4 + 16 * point_count
    return rings


def covers(rings: Sequence[Sequence[tuple[float, float]]], x: float, y: float) -> bool:
    """Whether the point is inside the polygon, by the even-odd rule over all its rings, so a
    hole leaves its points out."""
    crossings = 0
    for ring in rings:
        for (x1, y1), (x2, y2) in zip(ring, ring[1:], strict=False):
            if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                crossings += 1
    return crossings % 2 == 1


def _by_hour(
    observations: Sequence[HourlyObservation],
    stations: Sequence[str],
    value: Callable[[HourlyObservation], float | None],
) -> dict[datetime, float]:
    """Each hour's value from the first station in the circle's order that reported one, its
    latest report in the hour."""
    rank = {station: i for i, station in enumerate(stations)}
    reported = sorted(
        (rank[o.station], -o.observed_at.timestamp(), _hour(o.observed_at), reading)
        for o in observations
        if o.station in rank and (reading := value(o)) is not None
    )
    by_hour: dict[datetime, float] = {}
    for *_, hour, reading in reported:
        by_hour.setdefault(hour, reading)
    return by_hour


def _hour(moment: datetime) -> datetime:
    return moment.astimezone(UTC).replace(minute=0, second=0, microsecond=0)


def _mean(values: Iterable[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return fmean(present) if present else None
