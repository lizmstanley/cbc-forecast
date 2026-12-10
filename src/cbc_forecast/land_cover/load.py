import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import psycopg

from cbc_forecast.fetch import CachedFetcher, Fetcher, PoliteDownloader, retrying
from cbc_forecast.land_cover.mrlc import (
    Bounds,
    Coverage,
    TruncatedDescriptionError,
    cache_file_name,
    check_exception_report,
    coverage_description_url,
    is_land_cover_url,
    land_cover_url,
    parse_coverage_description,
    snapped_bounds,
)
from cbc_forecast.land_cover.nlcd import CLASSES, LandCoverClass
from cbc_forecast.land_cover.raster import (
    Circle,
    Raster,
    RasterFormatError,
    TruncatedRasterError,
    class_pixel_counts,
    read_geotiff,
)

logger = logging.getLogger(__name__)

CIRCLE_RADIUS_M = 7.5 * 1609.344
# Buffers run in EPSG:5070 (meters, equal-area), the grid the shares are counted on.
# 256 segments keep the stored polygon's area within 0.02% of the circle's.
BUFFER_STYLE = "quad_segs=64"


# The service often takes half a minute to start a response, and sometimes fails one.
MRLC_TIMEOUT_S = 180.0
MRLC_ATTEMPTS = 4
MRLC_RETRY_WAIT_S = 15.0
MRLC_RETRY_ON = (TruncatedRasterError, TruncatedDescriptionError)
# The service's transform carries float error well under a millimeter; half a pixel is 15 m.
GRID_TOLERANCE_M = 1.0


class CircleNotLoadedError(LookupError):
    """The circle has no row in cbc_circle, so its land cover has nothing to attach to."""

    def __init__(self, circle_id: int) -> None:
        super().__init__(f"land cover: circle {circle_id} is not loaded; run load-cbc first")
        self.circle_id = circle_id


@dataclass(frozen=True)
class LatLon:
    lat: float
    lon: float


@dataclass(frozen=True)
class ClassShare:
    year: int
    land_cover: LandCoverClass
    pixel_count: int
    share: float


def mrlc_fetcher(cache_dir: Path) -> CachedFetcher:
    """Fetches from MRLC through `cache_dir`, caching only complete, valid responses."""
    download = retrying(
        validated(PoliteDownloader(timeout_s=MRLC_TIMEOUT_S)),
        attempts=MRLC_ATTEMPTS,
        wait_s=MRLC_RETRY_WAIT_S,
        retry_on=MRLC_RETRY_ON,
    )
    return CachedFetcher(cache_dir, download, cache_file_name)


def validated(download: Callable[[str], bytes]) -> Callable[[str], bytes]:
    """Wraps `download` so a response that does not parse raises before it is cached.

    @raises WcsExceptionError: the service sent an exception report.
    @raises RasterFormatError: a land cover response is not a complete expected GeoTIFF.
    @raises CoverageFormatError: a coverage description is cut off or malformed.
    """

    def checked(url: str) -> bytes:
        body = download(url)
        check_exception_report(body, url)
        if is_land_cover_url(url):
            read_geotiff(body, url)
        else:
            parse_coverage_description(body, url)
        return body

    return checked


def projected_circle(conn: psycopg.Connection, circle_id: int, center: LatLon) -> Circle:
    """The count circle in EPSG:5070, the grid Annual NLCD is published on.

    @raises CircleNotLoadedError: no cbc_circle row for `circle_id`.
    """
    row = conn.execute(
        "SELECT ST_X(p.center), ST_Y(p.center)"
        " FROM public.cbc_circle c,"
        " LATERAL (SELECT ST_Transform("
        "ST_SetSRID(ST_MakePoint(%(lon)s, %(lat)s), 4326), 5070) AS center) p"
        " WHERE c.circle_id = %(circle_id)s",
        {"circle_id": circle_id, "lat": center.lat, "lon": center.lon},
    ).fetchone()
    if row is None:
        raise CircleNotLoadedError(circle_id)
    return Circle(x=row[0], y=row[1], radius_m=CIRCLE_RADIUS_M)


def fetch_class_shares(fetcher: Fetcher, circle: Circle) -> tuple[ClassShare, ...]:
    """Each NLCD class's share of the circle, for every year Annual NLCD covers.

    @raises CoverageFormatError: the coverage description does not parse.
    @raises RasterFormatError: a year's GeoTIFF is not the expected grid, or is resampled
        off it.
    @raises UnknownLandCoverError: a pixel inside the circle is not an NLCD class.
    """
    coverage = fetch_coverage(fetcher)
    shares: list[ClassShare] = []
    for year in coverage.years:
        counts = year_class_counts(fetcher, coverage, circle, year)
        total = sum(counts.values())
        shares.extend(
            ClassShare(year, CLASSES[code], count, count / total)
            for code, count in sorted(counts.items())
        )
    return tuple(shares)


def fetch_coverage(fetcher: Fetcher) -> Coverage:
    """The years Annual NLCD covers and its grid.

    @raises CoverageFormatError: the coverage description does not parse.
    """
    url = coverage_description_url()
    return parse_coverage_description(fetcher.get_bytes(url), url)


def year_class_counts(
    fetcher: Fetcher, coverage: Coverage, circle: Circle, year: int
) -> dict[int, int]:
    """Pixels per NLCD class code inside the circle in one year.

    @raises RasterFormatError: the GeoTIFF is not the expected grid, or is resampled off it.
    @raises UnknownLandCoverError: a pixel inside the circle is not an NLCD class.
    """
    bounds = snapped_bounds(coverage, circle.x, circle.y, circle.radius_m)
    url = land_cover_url(year, bounds)
    raster = read_geotiff(fetcher.get_bytes(url), url)
    _check_on_grid(raster, bounds, url)
    return class_pixel_counts(raster, circle, url)


def projected_centers(conn: psycopg.Connection, centers: Sequence[LatLon]) -> list[Circle]:
    """Count circles around each center, in EPSG:5070, in the order given."""
    rows = conn.execute(
        "SELECT ST_X(p.center), ST_Y(p.center)"
        " FROM unnest(%(lons)s::float8[], %(lats)s::float8[]) WITH ORDINALITY AS c(lon, lat, n),"
        " LATERAL (SELECT ST_Transform("
        "ST_SetSRID(ST_MakePoint(c.lon, c.lat), 4326), 5070) AS center) p"
        " ORDER BY c.n",
        {"lons": [c.lon for c in centers], "lats": [c.lat for c in centers]},
    ).fetchall()
    return [Circle(x=x, y=y, radius_m=CIRCLE_RADIUS_M) for x, y in rows]


def store_center(conn: psycopg.Connection, circle_id: int, center: LatLon) -> None:
    """Sets the circle's center and its boundary, the circle around it. A moved center drops
    the class shares, which were counted inside the old boundary.

    @raises CircleNotLoadedError: no cbc_circle row for `circle_id`.
    """
    point = {"circle_id": circle_id, "lat": center.lat, "lon": center.lon}
    with conn.transaction():
        conn.execute(
            "DELETE FROM public.land_cover_share s USING public.cbc_circle c"
            " WHERE s.circle_id = c.circle_id AND c.circle_id = %(circle_id)s"
            " AND NOT ST_Equals(c.center, ST_SetSRID(ST_MakePoint(%(lon)s, %(lat)s), 4326))",
            point,
        )
        updated = conn.execute(
            "UPDATE public.cbc_circle c SET center = p.center,"
            " boundary = ST_Transform("
            "ST_Buffer(ST_Transform(p.center, 5070), %(radius_m)s, %(buffer_style)s), 4326)"
            " FROM (SELECT ST_SetSRID(ST_MakePoint(%(lon)s, %(lat)s), 4326) AS center) p"
            " WHERE c.circle_id = %(circle_id)s",
            {**point, "radius_m": CIRCLE_RADIUS_M, "buffer_style": BUFFER_STYLE},
        )
        if updated.rowcount != 1:
            raise CircleNotLoadedError(circle_id)


def store_land_cover(
    conn: psycopg.Connection, circle_id: int, center: LatLon, shares: Sequence[ClassShare]
) -> None:
    """Sets the circle's center and boundary and replaces its class shares, in one transaction.

    @raises CircleNotLoadedError: no cbc_circle row for `circle_id`.
    """
    with conn.transaction():
        store_center(conn, circle_id, center)
        conn.execute("DELETE FROM public.land_cover_share WHERE circle_id = %s", (circle_id,))
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO public.land_cover_share"
                " (circle_id, year, nlcd_class, class_name, pixel_count, share)"
                " VALUES (%s, %s, %s, %s, %s, %s)",
                [
                    (
                        circle_id,
                        s.year,
                        s.land_cover.code,
                        s.land_cover.name,
                        s.pixel_count,
                        s.share,
                    )
                    for s in shares
                ],
            )


def stored_class_shares(conn: psycopg.Connection, circle_id: int) -> tuple[ClassShare, ...]:
    rows = conn.execute(
        "SELECT year, nlcd_class, pixel_count, share FROM public.land_cover_share"
        " WHERE circle_id = %s ORDER BY year, nlcd_class",
        (circle_id,),
    ).fetchall()
    return tuple(ClassShare(year, CLASSES[code], count, share) for year, code, count, share in rows)


def circle_name(conn: psycopg.Connection, circle_id: int) -> str:
    """@raises CircleNotLoadedError: no cbc_circle row for `circle_id`."""
    row = conn.execute(
        "SELECT name FROM public.cbc_circle WHERE circle_id = %s", (circle_id,)
    ).fetchone()
    if row is None:
        raise CircleNotLoadedError(circle_id)
    name: str = row[0]
    return name


def _check_on_grid(raster: Raster, bounds: Bounds, url: str) -> None:
    if (
        abs(raster.left - bounds.left) > GRID_TOLERANCE_M
        or abs(raster.top - bounds.top) > GRID_TOLERANCE_M
    ):
        raise RasterFormatError(
            url, f"corner ({raster.left}, {raster.top}), requested ({bounds.left}, {bounds.top})"
        )
