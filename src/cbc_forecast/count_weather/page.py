import re
from dataclasses import astuple, dataclass
from datetime import date
from decimal import Decimal
from urllib.parse import parse_qs, urlsplit

from bs4 import BeautifulSoup, Tag

from cbc_forecast.cbc_results.pages import MOU_CBC_URL, UNKNOWN_DATE, PageFormatError
from cbc_forecast.count_weather.codes import CodeField, WeatherCodes

WEATHER_COLUMNS = 13
TEMPERATURE_PATTERN = re.compile(r"-?[0-9]+")
WIND_PATTERN = re.compile(r"(?P<mph>[0-9]+)(?:\s+(?P<direction>\S+))?")
SNOW_PATTERN = re.compile(r"(?P<low>[0-9]+(?:\.[0-9]+)?)(?:-(?P<high>[0-9]+(?:\.[0-9]+)?))?")


@dataclass(frozen=True)
class Measurements:
    """What counters recorded on one count day; None where nothing was recorded."""

    low_temp_f: int | None
    high_temp_f: int | None
    wind_low_mph: int | None
    wind_low_direction: str | None
    wind_high_mph: int | None
    wind_high_direction: str | None
    snow_depth_in: Decimal | None
    lake_ice: str | None
    stream_ice: str | None
    cloud_am: str | None
    cloud_pm: str | None
    precipitation_am: str | None
    precipitation_pm: str | None

    def recorded_count(self) -> int:
        """How many values hold something other than zero or nothing."""
        return sum(1 for value in astuple(self) if value is not None and value != 0)


@dataclass(frozen=True)
class PublishedWeather:
    count_number: int
    year: int
    weather_date: date | None
    measurements: Measurements


def weather_summary_url(circle_id: int) -> str:
    return f"{MOU_CBC_URL}weather_locations_summary.php?cid={circle_id}"


def parse_weather_summary(
    html: bytes, url: str, codes: WeatherCodes
) -> tuple[PublishedWeather, ...]:
    """Every row of the circle's weather summary, in page order, with codes normalized.

    @raises PageFormatError: the page no longer has the expected table or cell shapes.
    @raises UnknownWeatherCodeError: a code is not in the mapping file.
    """
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table", class_="tableBeige")
    if table is None:
        raise PageFormatError(url, "no weather table")
    return tuple(
        _parse_row(row, url, codes)
        for row in table.find_all("tr")
        if "tableBeigeRowHeader" not in (row.get("class") or [])
    )


def _parse_row(row: Tag, url: str, codes: WeatherCodes) -> PublishedWeather:
    cells = [cell.get_text(" ", strip=True) for cell in row.find_all("td", recursive=False)]
    if len(cells) != WEATHER_COLUMNS:
        raise PageFormatError(url, f"weather row has {len(cells)} cells, expected 13")
    count_number, year = _parse_year_link(row, url)
    (_, date_text, low, high, wind_low, wind_high, snow, *coded) = cells
    lake_ice, stream_ice, cloud_am, cloud_pm, precip_am, precip_pm = coded
    wind_low_mph, wind_low_direction = _parse_wind(wind_low, url, codes, year)
    wind_high_mph, wind_high_direction = _parse_wind(wind_high, url, codes, year)
    return PublishedWeather(
        count_number=count_number,
        year=year,
        weather_date=_parse_date(date_text, url),
        measurements=Measurements(
            low_temp_f=_parse_temperature(low, url),
            high_temp_f=_parse_temperature(high, url),
            wind_low_mph=wind_low_mph,
            wind_low_direction=wind_low_direction,
            wind_high_mph=wind_high_mph,
            wind_high_direction=wind_high_direction,
            snow_depth_in=_parse_snow(snow, url),
            lake_ice=codes.normalize(CodeField.ICE, lake_ice, year),
            stream_ice=codes.normalize(CodeField.ICE, stream_ice, year),
            cloud_am=codes.normalize(CodeField.CLOUD, cloud_am, year),
            cloud_pm=codes.normalize(CodeField.CLOUD, cloud_pm, year),
            precipitation_am=codes.normalize(CodeField.PRECIPITATION, precip_am, year),
            precipitation_pm=codes.normalize(CodeField.PRECIPITATION, precip_pm, year),
        ),
    )


def _parse_year_link(row: Tag, url: str) -> tuple[int, int]:
    anchor = row.find("a", href=re.compile(r"^years_summary\.php\?"))
    count_numbers = parse_qs(urlsplit(str(anchor["href"])).query).get("cy") if anchor else None
    year_text = anchor.get_text(strip=True) if anchor else ""
    if not count_numbers or not count_numbers[0].isdigit() or not year_text.isdigit():
        raise PageFormatError(url, f"weather row has no count year link: {row.get_text(' ')!r}")
    return int(count_numbers[0]), int(year_text)


def _parse_date(text: str, url: str) -> date | None:
    if text == UNKNOWN_DATE:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError as err:
        raise PageFormatError(url, f"unexpected weather date {text!r}") from err


def _parse_temperature(text: str, url: str) -> int | None:
    if not text:
        return None
    if TEMPERATURE_PATTERN.fullmatch(text) is None:
        raise PageFormatError(url, f"unexpected temperature {text!r}")
    return int(text)


def _parse_wind(
    text: str, url: str, codes: WeatherCodes, year: int
) -> tuple[int | None, str | None]:
    if not text:
        return None, None
    match = WIND_PATTERN.fullmatch(text)
    if match is None:
        raise PageFormatError(url, f"unexpected wind {text!r}")
    direction = codes.normalize(CodeField.WIND_DIRECTION, match["direction"] or "", year)
    return int(match["mph"]), direction


def _parse_snow(text: str, url: str) -> Decimal | None:
    """Snow depth in inches; a range such as 6-8 becomes its midpoint."""
    if not text:
        return None
    match = SNOW_PATTERN.fullmatch(text)
    if match is None:
        raise PageFormatError(url, f"unexpected snow depth {text!r}")
    low = Decimal(match["low"])
    if match["high"] is None:
        return low
    return (low + Decimal(match["high"])) / 2
