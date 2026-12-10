import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import date, timedelta

from cbc_forecast.cbc_results.download import RegionCircle, RegionCount
from cbc_forecast.land_cover.load import LatLon

IEMRE_URL = "https://mesonet.agron.iastate.edu/iemre/multiday"
CREDIT = (
    "Temperature before the count: the Iowa Environmental Mesonet's daily reanalysis (IEMRE),"
    " Iowa State University (https://mesonet.agron.iastate.edu/iemre/)"
)
FREEZING_F = 32.0
DAYS_BEFORE_COUNT = 28
FREEZING_SPANS = (7, 14, 28)
THAW_DAYS = 7
BEFORE_TERMS = (
    *(f"freezing_degree_days_{days}" for days in FREEZING_SPANS),
    f"thaw_degree_days_{THAW_DAYS}",
)


class IemreFormatError(ValueError):
    """An IEMRE response no longer has the structure the parser expects."""

    def __init__(self, url: str, detail: str) -> None:
        super().__init__(f"IEMRE response {url}: {detail}")
        self.url = url
        self.detail = detail


def before_count_url(center: LatLon, count_date: date) -> str:
    """The daily request for the `DAYS_BEFORE_COUNT` days before the count, at the center."""
    first = count_date - timedelta(days=DAYS_BEFORE_COUNT)
    last = count_date - timedelta(days=1)
    return f"{IEMRE_URL}/{first}/{last}/{center.lat:.4f}/{center.lon:.4f}/json"


def daily_means(body: bytes, url: str) -> dict[date, float]:
    """Each day's mean of its high and low, °F; a day missing either is absent.

    @raises IemreFormatError: the body does not parse.
    """
    try:
        days = json.loads(body)["data"]
        return {
            date.fromisoformat(day["date"]): (day["daily_high_f"] + day["daily_low_f"]) / 2
            for day in days
            if day["daily_high_f"] is not None and day["daily_low_f"] is not None
        }
    except (ValueError, KeyError, TypeError) as err:
        raise IemreFormatError(url, str(err)) from err


def fetch_before_count(
    get_bytes: Callable[[str], bytes], center: LatLon, count_date: date
) -> dict[date, float]:
    """`daily_means` over the days before the count.

    @raises IemreFormatError: the response does not parse.
    """
    url = before_count_url(center, count_date)
    return daily_means(get_bytes(url), url)


def region_before_count(
    get_bytes: Callable[[str], bytes], circles: Sequence[RegionCircle], code: str
) -> dict[tuple[str, int], dict[str, float]]:
    """`before_count` by circle code and count year, for each dated count at a circle with a
    center that recorded water ice, and every dated count of the circle `code`.

    @raises IemreFormatError: a response does not parse.
    """
    values = {}
    for circle in circles:
        if circle.center is None:
            continue
        for count in circle.counts:
            if count.count_date is None or not (circle.code == code or _records_ice(count)):
                continue
            means = fetch_before_count(get_bytes, circle.center, count.count_date)
            before = before_count(means, count.count_date)
            if before is not None:
                values[circle.code, count.year] = before
    return values


def _records_ice(count: RegionCount) -> bool:
    weather = count.weather
    return weather is not None and (
        weather.still_water is not None or weather.moving_water is not None
    )


def before_count(means: Mapping[date, float], count_date: date) -> dict[str, float] | None:
    """`BEFORE_TERMS` by name: freezing degree-days over each span before the count, and thaw
    degree-days over the last `THAW_DAYS`. None when a day is missing.

    @param means: daily mean temperature, °F, by day.
    """
    days = [count_date - timedelta(days=n) for n in range(1, DAYS_BEFORE_COUNT + 1)]
    if any(day not in means for day in days):
        return None
    recent_first = [means[day] for day in days]
    values = {
        f"freezing_degree_days_{span}": _degree_days(FREEZING_F - m for m in recent_first[:span])
        for span in FREEZING_SPANS
    }
    values[f"thaw_degree_days_{THAW_DAYS}"] = _degree_days(
        m - FREEZING_F for m in recent_first[:THAW_DAYS]
    )
    return values


def _degree_days(differences: Iterable[float]) -> float:
    return math.fsum(max(0.0, d) for d in differences)
