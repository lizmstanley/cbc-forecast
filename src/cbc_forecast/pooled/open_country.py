import logging
from collections.abc import Mapping
from dataclasses import dataclass

from cbc_forecast.fetch import Fetcher
from cbc_forecast.land_cover.load import fetch_coverage, year_class_counts
from cbc_forecast.land_cover.raster import Circle, UnknownLandCoverError

logger = logging.getLogger(__name__)

# Cultivated crops, pasture and hay, and grassland: the cover open-country winter birds use.
OPEN_COUNTRY_CLASSES = frozenset({71, 81, 82})


@dataclass(frozen=True)
class OpenCountry:
    """@param year: the Annual NLCD year the shares come from.
    @param shares: by circle code, its open-country share; a circle without a center, or
        with pixels outside the NLCD legend, is absent.
    """

    year: int
    shares: Mapping[str, float]


def open_country_share(counts: Mapping[int, int]) -> float:
    """The share of the pixels in `OPEN_COUNTRY_CLASSES`.

    @param counts: pixels by NLCD class code.
    """
    return sum(n for code, n in counts.items() if code in OPEN_COUNTRY_CLASSES) / sum(
        counts.values()
    )


def region_open_country(fetcher: Fetcher, circles: Mapping[str, Circle]) -> OpenCountry:
    """Each circle's open-country share in the latest Annual NLCD year.

    @param circles: by circle code, its count circle in EPSG:5070.
    @raises CoverageFormatError: the coverage description does not parse.
    @raises RasterFormatError: a GeoTIFF is not the expected grid.
    """
    coverage = fetch_coverage(fetcher)
    year = coverage.years[-1]
    shares = {}
    for done, (code, circle) in enumerate(circles.items(), start=1):
        try:
            counts = year_class_counts(fetcher, coverage, circle, year)
        except UnknownLandCoverError as err:
            logger.info("%s: no open-country share; %s", code, err)
            continue
        shares[code] = open_country_share(counts)
        logger.info("land cover %d of %d: %s", done, len(circles), code)
    return OpenCountry(year, shares)
