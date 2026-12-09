from collections.abc import Mapping
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures" / "moumn"
CIRCLE_ID = 900
CHART = "https://moumn.org/CBC/count_specific_location.php?cid=900&bid={bid}&smooth=1"
GOOSE_CHART = CHART.format(bid=1065)
MALLARD_CHART = CHART.format(bid=1125)
WARBLER_CHART = CHART.format(bid=9999)
COUNT_2025 = "https://moumn.org/CBC/count_data.php?cid=900&cy=126"
WEATHER_SUMMARY = "https://moumn.org/CBC/weather_locations_summary.php?cid=900"
NOT_ENOUGH_VALUES_SVG = (
    b'<?xml version="1.0" encoding="UTF-8" standalone="no"?><svg version="1.1" width="400"'
    b' height="450" xmlns="http://www.w3.org/2000/svg"><g font-family="Courier New"'
    b' font-size="11px" fill="blue"><text>Not enough values for chart</text></g></svg>'
)
FIXTURE_URLS = {
    "https://moumn.org/CBC/locations.php?cid=900": "locations.html",
    "https://moumn.org/CBC/count_data.php?cid=900&cy=124": "count_2023.html",
    "https://moumn.org/CBC/count_data.php?cid=900&cy=125": "count_2024.html",
    COUNT_2025: "count_2025.html",
    GOOSE_CHART: "chart_goose.svg",
    MALLARD_CHART: "chart_mallard.svg",
    WEATHER_SUMMARY: "weather_summary.html",
}


def read_fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


class FixtureFetcher:
    """Serves made-up pages shaped like the MOU's, recording each URL requested."""

    def __init__(self, overrides: Mapping[str, bytes] | None = None) -> None:
        self._pages = {url: read_fixture(name) for url, name in FIXTURE_URLS.items()}
        self._pages.update(overrides or {})
        self.requested: list[str] = []

    def get_bytes(self, url: str) -> bytes:
        self.requested.append(url)
        return self._pages[url]


@pytest.fixture
def fixture_fetcher() -> FixtureFetcher:
    return FixtureFetcher()
