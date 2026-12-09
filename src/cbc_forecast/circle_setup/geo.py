import math
from dataclasses import dataclass

from cbc_forecast.land_cover.load import LatLon

EARTH_RADIUS_KM = 6371.0088
# A count circle is 15 miles across.
CIRCLE_RADIUS_KM = 12.07


@dataclass(frozen=True)
class Box:
    """A latitude and longitude bounding box, in degrees."""

    south: float
    west: float
    north: float
    east: float


def distance_km(a: LatLon, b: LatLon) -> float:
    """Great-circle distance."""
    lat_a, lat_b = math.radians(a.lat), math.radians(b.lat)
    half = (
        math.sin((lat_b - lat_a) / 2) ** 2
        + math.cos(lat_a) * math.cos(lat_b) * math.sin(math.radians(b.lon - a.lon) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(half))


def distance_to_box_km(point: LatLon, box: Box) -> float:
    """Distance to the box's nearest point; 0 inside it."""
    nearest = LatLon(
        lat=min(max(point.lat, box.south), box.north),
        lon=min(max(point.lon, box.west), box.east),
    )
    return distance_km(point, nearest)


def around(center: LatLon, reach_km: float) -> Box:
    """A box holding every point within `reach_km` of the center, away from the poles."""
    lat_degrees = math.degrees(reach_km / EARTH_RADIUS_KM)
    lon_degrees = lat_degrees / max(math.cos(math.radians(center.lat)), 0.01)
    return Box(
        south=center.lat - lat_degrees,
        west=center.lon - lon_degrees,
        north=center.lat + lat_degrees,
        east=center.lon + lon_degrees,
    )
