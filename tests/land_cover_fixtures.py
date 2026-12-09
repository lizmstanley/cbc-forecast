import io
from collections.abc import Mapping, Sequence

import numpy as np
import tifffile

GEO_KEYS_5070 = (1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 5070)
GEO_KEYS_4326 = (1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326)


def geotiff(
    rows: Sequence[Sequence[int]],
    left: float,
    top: float,
    pixel_size: float = 30.0,
    geo_keys: Sequence[int] = GEO_KEYS_5070,
) -> bytes:
    """A made-up single-band GeoTIFF tagged the way the MRLC service tags its rasters."""
    transform = (pixel_size, 0, 0, left, 0, -pixel_size, 0, top, 0, 0, 0, 0, 0, 0, 0, 1)
    buffer = io.BytesIO()
    tifffile.imwrite(
        buffer,
        np.array(rows, dtype=np.uint8),
        extratags=[
            (34264, "d", 16, transform, True),
            (34735, "H", len(geo_keys), geo_keys, True),
        ],
    )
    return buffer.getvalue()


def coverage_description(years: Sequence[int], left: float = 0.0, top: float = 300.0) -> bytes:
    positions = "".join(
        f'<gml:TimeInstant gml:id="t{year}">'
        f"<gml:timePosition>{year}-01-01T00:00:00.000Z</gml:timePosition></gml:TimeInstant>"
        for year in years
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<wcs:CoverageDescriptions xmlns:wcs="http://www.opengis.net/wcs/2.0"'
        ' xmlns:gml="http://www.opengis.net/gml/3.2"'
        ' xmlns:wcsgs="http://www.geoserver.org/wcsgs/2.0"><wcs:CoverageDescription>'
        "<gml:boundedBy><gml:EnvelopeWithTimePeriod"
        ' srsName="http://www.opengis.net/def/crs/EPSG/0/5070">'
        f"<gml:lowerCorner>{left} -1000.0</gml:lowerCorner>"
        f"<gml:upperCorner>1000.0 {top}</gml:upperCorner>"
        "</gml:EnvelopeWithTimePeriod></gml:boundedBy>"
        f"<wcsgs:TimeDomain>{positions}</wcsgs:TimeDomain>"
        "</wcs:CoverageDescription></wcs:CoverageDescriptions>"
    ).encode()


class MapFetcher:
    """Serves made-up responses by URL."""

    def __init__(self, responses: Mapping[str, bytes]) -> None:
        self._responses = dict(responses)

    def get_bytes(self, url: str) -> bytes:
        return self._responses[url]
