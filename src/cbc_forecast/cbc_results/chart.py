import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning

from cbc_forecast.cbc_results.pages import MOU_CBC_URL

PARTICIPANT_COLOR = "darkred"
YEAR_AXIS_COLOR = "rgb(0,0,0)"
YEAR_LABEL_COLOR = "#000"
NUMBER = r"[0-9]+(?:\.[0-9]+)?"
YEAR_TICKS = re.compile(rf"(?:M{NUMBER} {NUMBER}v-{NUMBER})+")
PARTICIPANT_TICKS = re.compile(rf"(?:M{NUMBER} {NUMBER}h{NUMBER})+")
LINE = re.compile(rf"M{NUMBER} {NUMBER}(?:L{NUMBER} {NUMBER}(?: {NUMBER} {NUMBER})*)?")
TICK_START = re.compile(rf"M({NUMBER}) ({NUMBER})")
AXIS_TOLERANCE = 1e-3
WHOLE_NUMBER_TOLERANCE = 0.05
NOT_ENOUGH_VALUES = re.compile(r"^Not enough values")


class ChartFormatError(ValueError):
    """A MOU species chart no longer has the structure the decoder expects."""

    def __init__(self, url: str, detail: str) -> None:
        super().__init__(f"MOU chart {url}: {detail}")
        self.url = url
        self.detail = detail


@dataclass(frozen=True)
class Axis:
    """Linear map from a pixel coordinate to a value, fitted to labeled ticks."""

    origin_pixel: float
    origin_value: float
    value_per_pixel: float

    def value_at(self, pixel: float) -> float:
        return self.origin_value + (pixel - self.origin_pixel) * self.value_per_pixel


def species_chart_url(circle_id: int, mou_bird_id: int) -> str:
    return f"{MOU_CBC_URL}count_specific_location.php?cid={circle_id}&bid={mou_bird_id}&smooth=1"


def decode_participants(svg: bytes, url: str) -> dict[int, int]:
    """Participants per count year, read from the chart's participant line.

    @param svg: the species chart SVG.
    @param url: where the chart came from, for error messages.
    @returns: count year to participants, for each year the chart plots; empty when the
        chart has too few points to draw.
    @raises ChartFormatError: an element is missing or an axis does not match its labels.
    """
    with warnings.catch_warnings():
        # The stdlib HTML parser reads these flat SVGs fine and expands no XML entities.
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(svg, "html.parser")
    if soup.find("text", string=NOT_ENOUGH_VALUES):
        return {}
    year_axis = _fit_axis(
        [x for x, _ in _ticks(soup, YEAR_AXIS_COLOR, YEAR_TICKS, url)],
        _labels(soup, YEAR_LABEL_COLOR, url),
        url,
    )
    participant_axis = _fit_axis(
        [y for _, y in _ticks(soup, PARTICIPANT_COLOR, PARTICIPANT_TICKS, url)],
        _labels(soup, PARTICIPANT_COLOR, url),
        url,
    )
    participants: dict[int, int] = {}
    for x, y in _line_points(soup, url):
        year = _whole_number(year_axis.value_at(x), "year", url)
        if year in participants:
            raise ChartFormatError(url, f"year {year} plotted twice")
        participants[year] = _whole_number(participant_axis.value_at(y), "participants", url)
    return participants


def _single_path(soup: BeautifulSoup, color: str, pattern: re.Pattern[str], url: str) -> str:
    paths = [
        str(path["d"])
        for path in soup.find_all("path", stroke=color)
        if path.has_attr("d") and pattern.fullmatch(str(path["d"]))
    ]
    if len(paths) != 1:
        raise ChartFormatError(url, f"found {len(paths)} {color} paths like {pattern.pattern}")
    return paths[0]


def _ticks(
    soup: BeautifulSoup, color: str, pattern: re.Pattern[str], url: str
) -> list[tuple[float, float]]:
    d = _single_path(soup, color, pattern, url)
    return [(float(x), float(y)) for x, y in TICK_START.findall(d)]


def _labels(soup: BeautifulSoup, color: str, url: str) -> list[float]:
    groups = [group for group in soup.find_all("g", fill=color) if group.find("text")]
    if len(groups) != 1:
        raise ChartFormatError(url, f"found {len(groups)} {color} label groups")
    texts = [text.get_text(strip=True).replace(",", "") for text in groups[0].find_all("text")]
    if not all(re.fullmatch(NUMBER, text) for text in texts):
        raise ChartFormatError(url, f"non-numeric {color} labels {texts}")
    return [float(text) for text in texts]


def _fit_axis(ticks: Sequence[float], labels: Sequence[float], url: str) -> Axis:
    """Pairs ticks with labels in order; the axis may end in one unlabeled tick."""
    if len(labels) < 2 or len(ticks) not in (len(labels), len(labels) + 1):
        raise ChartFormatError(url, f"{len(ticks)} ticks for {len(labels)} labels")
    pairs = list(zip(ticks, labels, strict=False))
    (first_pixel, first_value), (last_pixel, last_value) = pairs[0], pairs[-1]
    axis = Axis(first_pixel, first_value, (last_value - first_value) / (last_pixel - first_pixel))
    tolerance = AXIS_TOLERANCE * abs(last_value - first_value)
    for pixel, value in pairs:
        if abs(axis.value_at(pixel) - value) > tolerance:
            raise ChartFormatError(url, f"tick at {pixel} labeled {value} is off the axis")
    return axis


def _line_points(soup: BeautifulSoup, url: str) -> list[tuple[float, float]]:
    lines = [
        path
        for path in soup.find_all("path", stroke=PARTICIPANT_COLOR, fill="none")
        if isinstance(path, Tag) and LINE.fullmatch(str(path.get("d", "")))
    ]
    if len(lines) != 1:
        raise ChartFormatError(url, f"found {len(lines)} participant lines")
    numbers = [float(n) for n in re.findall(NUMBER, str(lines[0]["d"]))]
    return list(zip(numbers[::2], numbers[1::2], strict=True))


def _whole_number(value: float, quantity: str, url: str) -> int:
    nearest = round(value)
    if abs(value - nearest) > WHOLE_NUMBER_TOLERANCE:
        raise ChartFormatError(url, f"{quantity} value {value:.3f} is not a whole number")
    return nearest
