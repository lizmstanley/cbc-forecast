import json
from datetime import date, timedelta

import pytest

from cbc_forecast.cbc_results.download import CountDayWeather, RegionCircle, RegionCount
from cbc_forecast.land_cover.load import LatLon
from cbc_forecast.pooled.iemre import (
    DAYS_BEFORE_COUNT,
    IemreFormatError,
    before_count,
    before_count_url,
    daily_means,
    region_before_count,
)

COUNT_DATE = date(2024, 12, 14)
CENTER = LatLon(45.0002, -93.0002)


def _body(days: dict[date, tuple[float | None, float | None]]) -> bytes:
    return json.dumps(
        {
            "data": [
                {"date": day.isoformat(), "daily_high_f": high, "daily_low_f": low}
                for day, (high, low) in days.items()
            ]
        }
    ).encode()


def test_the_request_covers_the_days_before_the_count() -> None:
    assert before_count_url(CENTER, COUNT_DATE) == (
        "https://mesonet.agron.iastate.edu/iemre/multiday/2024-11-16/2024-12-13/45.0002/-93.0002/json"
    )


def test_each_day_reads_as_the_mean_of_its_high_and_low_and_a_gap_is_absent() -> None:
    body = _body({date(2024, 12, 1): (30.0, 10.0), date(2024, 12, 2): (None, 5.0)})

    assert daily_means(body, "url") == {date(2024, 12, 1): 20.0}


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(b"<html>", id="not json"),
        pytest.param(b'{"rows": []}', id="no data"),
        pytest.param(
            b'{"data": [{"date": "soon", "daily_high_f": 1, "daily_low_f": 1}]}', id="date"
        ),
    ],
)
def test_a_response_that_does_not_parse_raises(body: bytes) -> None:
    with pytest.raises(IemreFormatError, match="IEMRE response url"):
        daily_means(body, "url")


def _days(means: list[float]) -> dict[date, float]:
    """Means from the day before the count backward."""
    return {COUNT_DATE - timedelta(days=n + 1): m for n, m in enumerate(means)}


def test_degree_days_sum_each_span_back_from_the_day_before_the_count() -> None:
    # The last 7 days at 22 °F, the 7 before at 42 °F, the rest at 30 °F.
    means = _days([22.0] * 7 + [42.0] * 7 + [30.0] * 14)

    assert before_count(means, COUNT_DATE) == {
        "freezing_degree_days_7": 70.0,
        "freezing_degree_days_14": 70.0,
        "freezing_degree_days_28": 98.0,
        "thaw_degree_days_7": 0.0,
    }


def test_a_mild_week_counts_as_thaw() -> None:
    values = before_count(_days([36.0] * 7 + [20.0] * 21), COUNT_DATE)

    assert values is not None
    assert values["thaw_degree_days_7"] == 28.0
    assert values["freezing_degree_days_7"] == 0.0


def test_a_missing_day_leaves_the_weather_before_unknown() -> None:
    means = _days([20.0] * DAYS_BEFORE_COUNT)
    del means[COUNT_DATE - timedelta(days=DAYS_BEFORE_COUNT)]

    assert before_count(means, COUNT_DATE) is None


def _weather(still: str | None) -> CountDayWeather:
    return CountDayWeather(0, 10, 5, None, still, None, None, None, None)


def test_the_region_fetches_only_dated_counts_that_record_ice_or_are_the_circles_own() -> None:
    fetched: list[str] = []
    full = _body({COUNT_DATE - timedelta(days=n): (40.0, 20.0) for n in range(1, 29)})

    def get_bytes(url: str) -> bytes:
        fetched.append(url)
        return full

    other = RegionCircle(
        "ZZOT",
        "US-MN",
        (
            RegionCount(124, {}, weather=_weather("frozen"), count_date=COUNT_DATE),
            RegionCount(125, {}, weather=_weather(None), count_date=date(2025, 12, 14)),
            RegionCount(126, {}, weather=_weather("open")),
        ),
        CENTER,
    )
    own = RegionCircle(
        "ZZEX", "US-MN", (RegionCount(124, {}, weather=None, count_date=COUNT_DATE),), CENTER
    )
    no_center = RegionCircle(
        "ZZNC", "US-MN", (RegionCount(124, {}, weather=_weather("open"), count_date=COUNT_DATE),)
    )

    values = region_before_count(get_bytes, [other, own, no_center], "ZZEX")

    assert set(values) == {("ZZOT", 2023), ("ZZEX", 2023)}
    assert fetched == [before_count_url(CENTER, COUNT_DATE)] * 2
    assert values["ZZOT", 2023]["freezing_degree_days_28"] == pytest.approx(56.0)
