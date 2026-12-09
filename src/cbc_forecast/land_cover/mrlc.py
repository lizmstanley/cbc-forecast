import hashlib
import math
import re
import warnings
from dataclasses import dataclass
from urllib.parse import parse_qs, urlencode, urlsplit

from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning

WORKSPACE = "mrlc_Land-Cover-Native_conus_year_data"
COVERAGE = "Land-Cover-Native_conus_year_data"
WCS_URL = f"https://www.mrlc.gov/geoserver/{WORKSPACE}/wcs"
# CONUS Albers Equal Area, the grid Annual NLCD is published on.
ALBERS_SRID = 5070
PIXEL_SIZE_M = 30.0
TIME_POSITION = re.compile(r"([0-9]{4})-01-01T00:00:00(?:\.0+)?Z")
DESCRIPTION_END = b"</wcs:CoverageDescriptions>"
EXCEPTION_REPORT = re.compile(rb"<(?:[A-Za-z]+:)?(?:Service)?ExceptionReport\b")


class CoverageFormatError(ValueError):
    """The MRLC coverage description no longer has the structure the parser expects."""

    def __init__(self, url: str, detail: str) -> None:
        super().__init__(f"MRLC coverage {url}: {detail}")
        self.url = url
        self.detail = detail


class TruncatedDescriptionError(CoverageFormatError):
    """The coverage description ends before its closing tag; the download was cut off."""

    def __init__(self, url: str) -> None:
        super().__init__(url, f"ends before {DESCRIPTION_END.decode()}")


class WcsExceptionError(ValueError):
    """The MRLC web coverage service answered a request with an exception report."""

    def __init__(self, url: str, report: str) -> None:
        super().__init__(f"MRLC service {url}: {report}")
        self.url = url
        self.report = report


@dataclass(frozen=True)
class Coverage:
    years: tuple[int, ...]
    left: float
    top: float


@dataclass(frozen=True)
class Bounds:
    left: float
    bottom: float
    right: float
    top: float


def coverage_description_url() -> str:
    return f"{WCS_URL}?" + urlencode(
        {
            "service": "WCS",
            "version": "2.0.1",
            "request": "DescribeCoverage",
            "CoverageId": f"{WORKSPACE}__{COVERAGE}",
        }
    )


def land_cover_url(year: int, bounds: Bounds) -> str:
    """GetCoverage for one year's land cover inside `bounds`, as a GeoTIFF.

    WCS 1.0.0 because this server fails time subsets under 2.0.1.
    """
    return f"{WCS_URL}?" + urlencode(
        {
            "service": "WCS",
            "version": "1.0.0",
            "request": "GetCoverage",
            "coverage": f"{WORKSPACE}:{COVERAGE}",
            "format": "GeoTIFF",
            "crs": f"EPSG:{ALBERS_SRID}",
            "bbox": f"{bounds.left:.0f},{bounds.bottom:.0f},{bounds.right:.0f},{bounds.top:.0f}",
            "resx": f"{PIXEL_SIZE_M:.0f}",
            "resy": f"{PIXEL_SIZE_M:.0f}",
            "time": f"{year}-01-01T00:00:00.000Z",
        }
    )


def parse_coverage_description(xml: bytes, url: str) -> Coverage:
    """The years the coverage holds and the upper-left corner of its grid.

    @raises TruncatedDescriptionError: `xml` ends before its closing tag.
    @raises CoverageFormatError: the envelope or time domain is missing or malformed.
    """
    # The HTML parser reads a cut-off document without complaint, losing the later years.
    if not xml.rstrip().endswith(DESCRIPTION_END):
        raise TruncatedDescriptionError(url)
    with warnings.catch_warnings():
        # The stdlib HTML parser reads this flat XML fine and expands no XML entities.
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(xml, "html.parser")
    envelope = soup.find("gml:envelopewithtimeperiod")
    if not isinstance(envelope, Tag) or not str(envelope.get("srsname", "")).endswith(
        f"/EPSG/0/{ALBERS_SRID}"
    ):
        raise CoverageFormatError(url, f"no envelope in EPSG:{ALBERS_SRID}")
    left = _corner(envelope, "gml:lowercorner", url)[0]
    top = _corner(envelope, "gml:uppercorner", url)[1]
    years = []
    for position in soup.select("wcsgs\\:timedomain gml\\:timeposition"):
        match = TIME_POSITION.fullmatch(position.get_text(strip=True))
        if match is None:
            raise CoverageFormatError(url, f"time {position.get_text(strip=True)!r} is not a year")
        years.append(int(match[1]))
    if not years:
        raise CoverageFormatError(url, "no years in the time domain")
    return Coverage(years=tuple(sorted(set(years))), left=left, top=top)


def snapped_bounds(coverage: Coverage, x: float, y: float, radius_m: float) -> Bounds:
    """The smallest box on the coverage's pixel grid that holds the circle.

    On-grid bounds make the service return native pixels, not resampled ones.
    """

    def down(value: float, origin: float) -> float:
        return origin + math.floor((value - origin) / PIXEL_SIZE_M) * PIXEL_SIZE_M

    def up(value: float, origin: float) -> float:
        return origin + math.ceil((value - origin) / PIXEL_SIZE_M) * PIXEL_SIZE_M

    return Bounds(
        left=down(x - radius_m, coverage.left),
        bottom=down(y - radius_m, coverage.top),
        right=up(x + radius_m, coverage.left),
        top=up(y + radius_m, coverage.top),
    )


def check_exception_report(body: bytes, url: str) -> None:
    """The service answers a failed request with HTTP 200 and an XML exception report.

    @raises WcsExceptionError: `body` is an exception report.
    """
    if EXCEPTION_REPORT.search(body[:1024]):
        raise WcsExceptionError(url, body.decode("utf-8", errors="replace"))


def is_land_cover_url(url: str) -> bool:
    return parse_qs(urlsplit(url).query).get("request") == ["GetCoverage"]


def cache_file_name(url: str) -> str:
    """A short file name per URL; the full query is too long for most file systems."""
    query = parse_qs(urlsplit(url).query)
    request = query.get("request", ["request"])[0]
    year = query.get("time", [""])[0][:4]
    digest = hashlib.sha256(url.encode()).hexdigest()[:16]
    return "_".join(part for part in (request, year, digest) if part.isalnum())


def _corner(envelope: Tag, name: str, url: str) -> tuple[float, float]:
    corner = envelope.find(name)
    text = corner.get_text(strip=True) if isinstance(corner, Tag) else ""
    try:
        x, y = (float(value) for value in text.split())
    except ValueError as err:
        raise CoverageFormatError(url, f"envelope corner {text!r} is not two numbers") from err
    return x, y
