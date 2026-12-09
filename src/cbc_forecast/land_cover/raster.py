import io
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import tifffile

from cbc_forecast.land_cover.mrlc import ALBERS_SRID, PIXEL_SIZE_M
from cbc_forecast.land_cover.nlcd import CLASSES

PIXEL_SIZE_TOLERANCE_M = 1e-3


class RasterFormatError(ValueError):
    """A land cover GeoTIFF is not the single-band EPSG:5070 grid the reader expects."""

    def __init__(self, url: str, detail: str) -> None:
        super().__init__(f"land cover raster {url}: {detail}")
        self.url = url
        self.detail = detail


class UnknownLandCoverError(ValueError):
    """Pixels inside the circle hold no data or a code outside the NLCD legend."""

    def __init__(self, url: str, codes: frozenset[int]) -> None:
        super().__init__(f"land cover raster {url}: codes {sorted(codes)} inside the circle")
        self.url = url
        self.codes = codes


class TruncatedRasterError(RasterFormatError):
    """A land cover GeoTIFF ends before its last tile; the download was cut off."""

    def __init__(self, url: str, size: int, expected: int) -> None:
        super().__init__(url, f"{size} bytes, tiles end at byte {expected}")
        self.size = size
        self.expected = expected


@dataclass(frozen=True)
class Raster:
    values: npt.NDArray[np.uint8]
    left: float
    top: float


@dataclass(frozen=True)
class Circle:
    """A circle in EPSG:5070 meters."""

    x: float
    y: float
    radius_m: float


def read_geotiff(body: bytes, url: str) -> Raster:
    """Pixel values and the upper-left corner of a north-up, 30 m GeoTIFF in EPSG:5070.

    @raises TruncatedRasterError: `body` ends before the last tile.
    @raises RasterFormatError: another CRS, pixel size, rotation, or band layout.
    """
    try:
        tif = tifffile.TiffFile(io.BytesIO(body))
    except tifffile.TiffFileError as err:
        raise RasterFormatError(url, "not a TIFF") from err
    with tif:
        page = tif.pages.first
        data_end = max(
            (o + n for o, n in zip(page.dataoffsets, page.databytecounts, strict=True)),
            default=0,
        )
        # tifffile pads a short tile with zeros instead of failing.
        if data_end > len(body):
            raise TruncatedRasterError(url, len(body), data_end)
        geo = tif.geotiff_metadata
        if not geo or geo.get("ProjectedCSTypeGeoKey") != ALBERS_SRID:
            raise RasterFormatError(url, f"not in EPSG:{ALBERS_SRID}")
        transform = geo.get("ModelTransformation")
        if transform is None:
            raise RasterFormatError(url, "no ModelTransformation tag")
        values = tif.asarray()
    (scale_x, skew_x, _, left), (skew_y, scale_y, _, top) = transform[0], transform[1]
    if skew_x or skew_y:
        raise RasterFormatError(url, "rotated grid")
    if not _is_pixel_size(scale_x) or not _is_pixel_size(-scale_y):
        raise RasterFormatError(url, f"pixel size {scale_x} by {-scale_y} m")
    if values.dtype != np.uint8 or values.ndim != 2:
        raise RasterFormatError(url, f"{values.ndim}-D {values.dtype} pixels")
    return Raster(values=values, left=float(left), top=float(top))


def class_pixel_counts(raster: Raster, circle: Circle, url: str) -> dict[int, int]:
    """Pixels per NLCD class code whose centers fall inside the circle.

    @raises RasterFormatError: the raster does not cover the whole circle.
    @raises UnknownLandCoverError: a pixel inside the circle is not an NLCD class.
    """
    rows, cols = raster.values.shape
    right = raster.left + cols * PIXEL_SIZE_M
    bottom = raster.top - rows * PIXEL_SIZE_M
    if not (
        raster.left <= circle.x - circle.radius_m
        and circle.x + circle.radius_m <= right
        and bottom <= circle.y - circle.radius_m
        and circle.y + circle.radius_m <= raster.top
    ):
        raise RasterFormatError(url, "does not cover the circle")
    xs = raster.left + (np.arange(cols) + 0.5) * PIXEL_SIZE_M - circle.x
    ys = raster.top - (np.arange(rows) + 0.5) * PIXEL_SIZE_M - circle.y
    inside = xs[np.newaxis, :] ** 2 + ys[:, np.newaxis] ** 2 <= circle.radius_m**2
    codes, counts = np.unique(raster.values[inside], return_counts=True)
    by_code = {int(code): int(count) for code, count in zip(codes, counts, strict=True)}
    unknown = frozenset(by_code.keys() - CLASSES.keys())
    if unknown:
        raise UnknownLandCoverError(url, unknown)
    return by_code


def _is_pixel_size(scale: float) -> bool:
    return abs(scale - PIXEL_SIZE_M) < PIXEL_SIZE_TOLERANCE_M
