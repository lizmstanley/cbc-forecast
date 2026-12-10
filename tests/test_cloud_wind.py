import math
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import numpy as np
import pytest
from conftest import CENTRAL

from cbc_forecast.cbc_results.download import CountDayWeather, RegionCircle, RegionCount
from cbc_forecast.pooled.fit import transferred_terms
from cbc_forecast.pooled.stand_in_checks import check_stand_ins
from cbc_forecast.pooled.stand_ins import (
    CLOUDY,
    NONE,
    PARTLY_CLOUDY,
    Conditions,
    DirectionCheck,
    Hour,
    check_direction,
    count_day_stand_ins,
    metar_sky,
    percent_sky,
)
from cbc_forecast.pooled.table import (
    ADDED_WEATHER,
    EFFORT_TERMS,
    SHARED_TERMS,
    WEATHER_TERMS,
    pooled_terms,
    region_table,
)

COUNT_DATE = date(2024, 12, 14)
HALF = math.sqrt(0.5)


def _count(year: int, weather: CountDayWeather) -> RegionCount:
    return RegionCount(year - 1900, {"Mallard": 1}, participants=10, weather=weather)


def _weather(
    cloud: tuple[str | None, str | None], direction: str | None, min_wind: int | None
) -> CountDayWeather:
    return CountDayWeather(
        10, 20, 15, Decimal(2), None, None, None, None, None, min_wind, direction, cloud
    )


def test_pooled_terms_add_the_named_weather_after_the_base_weather_and_before_effort() -> None:
    terms = pooled_terms(["min_wind", "cloud_cover"])

    assert terms == (*WEATHER_TERMS, "cloud_cover", "min_wind_mph", *EFFORT_TERMS)
    assert pooled_terms() == SHARED_TERMS


def test_the_table_reads_cloud_wind_direction_and_the_weakest_wind_as_counters_recorded() -> None:
    counts = (
        _count(2000, _weather(("clear", "cloudy"), "ne", 3)),
        _count(2001, _weather(("fog", None), "calm", None)),
        _count(2002, _weather((None, None), None, 0)),
        _count(2003, _weather(("partly_clear", "partly_cloudy"), "w", 8)),
    )
    table = region_table(
        [RegionCircle("ZZ00", "US-MN", counts)], ["Mallard"], pooled_terms(ADDED_WEATHER)
    )

    assert table.column("cloud_cover").tolist()[::3] == [1.0, 1.0]
    assert table.column("cloud_cover")[1] == CLOUDY
    assert math.isnan(table.column("cloud_cover")[2])
    assert table.column("wind_from_north")[0] == pytest.approx(HALF)
    assert table.column("wind_from_east")[0] == pytest.approx(HALF)
    assert (table.column("wind_from_north")[1], table.column("wind_from_east")[1]) == (0.0, 0.0)
    assert math.isnan(table.column("wind_from_north")[2])
    assert table.column("wind_from_east")[3] == pytest.approx(-1.0)
    assert table.column("min_wind_mph")[2] == 0.0
    assert math.isnan(table.column("min_wind_mph")[1])


def test_a_table_without_added_weather_keeps_the_base_columns() -> None:
    counts = (_count(2000, _weather(("clear", "cloudy"), "ne", 3)),)

    table = region_table([RegionCircle("ZZ00", "US-MN", counts)], ["Mallard"])

    assert table.terms == SHARED_TERMS
    assert table.shared.shape == (1, len(SHARED_TERMS))


def test_a_water_species_interacts_every_weather_term_of_the_fit_with_open_water() -> None:
    terms = pooled_terms(["cloud_cover"])

    transferred = transferred_terms(terms, is_water=True, has_open_country=False)

    assert "cloud_cover_x_open_water" in transferred
    assert not any(t.startswith("log_") and t.endswith("_x_open_water") for t in transferred)
    assert len(transferred) == len(terms) + len(WEATHER_TERMS) + 1


@pytest.mark.parametrize(
    ("codes", "expected"),
    [
        pytest.param("FEW", NONE, id="few is clear"),
        pytest.param("CLR", NONE, id="clear"),
        pytest.param("FEW SCT", PARTLY_CLOUDY, id="scattered"),
        pytest.param("SCT BKN", CLOUDY, id="most covered layer"),
        pytest.param("VV", CLOUDY, id="sky hidden"),
        pytest.param(None, None, id="no report"),
        pytest.param("SCT ///", None, id="unknown code"),
    ],
)
def test_metar_sky_reads_the_most_covered_layer(codes: str | None, expected: float | None) -> None:
    assert metar_sky(codes) == expected


@pytest.mark.parametrize(
    ("percent", "expected"),
    [(0.0, NONE), (25.0, NONE), (26.0, PARTLY_CLOUDY), (50.0, PARTLY_CLOUDY), (51.0, CLOUDY)],
)
def test_forecast_sky_percent_reads_in_the_same_eighths(percent: float, expected: float) -> None:
    assert percent_sky(percent) == expected


def _hours(
    skies: Sequence[float | None],
    winds: Sequence[float | None],
    directions: Sequence[float | None],
    foggy_at: int | None = None,
) -> list[Hour]:
    first = datetime(2024, 12, 14, 7, tzinfo=CENTRAL).astimezone(UTC)
    return [
        Hour(
            first + timedelta(hours=i),
            None,
            wind,
            Conditions(NONE, NONE, is_foggy=i == foggy_at),
            sky,
            direction,
        )
        for i, (sky, wind, direction) in enumerate(zip(skies, winds, directions, strict=True))
    ]


def test_cloud_cover_rounds_each_half_day_and_reads_fog_as_cloudy() -> None:
    morning = [NONE, NONE, PARTLY_CLOUDY, PARTLY_CLOUDY, CLOUDY]
    afternoon = [NONE, NONE, NONE, PARTLY_CLOUDY, PARTLY_CLOUDY]
    skies = [*morning, *afternoon]

    clear = count_day_stand_ins(_hours(skies, [None] * 10, [None] * 10), COUNT_DATE, CENTRAL, None)
    foggy = count_day_stand_ins(
        _hours(skies, [None] * 10, [None] * 10, foggy_at=5), COUNT_DATE, CENTRAL, None
    )

    assert clear["cloud_cover"] == (PARTLY_CLOUDY + NONE) / 2
    assert foggy["cloud_cover"] == (PARTLY_CLOUDY + PARTLY_CLOUDY) / 2


def test_a_foggy_hour_with_no_sky_reported_is_still_cloudy() -> None:
    skies = [NONE] * 5 + [None, NONE, NONE, NONE, PARTLY_CLOUDY]

    values = count_day_stand_ins(
        _hours(skies, [None] * 10, [None] * 10, foggy_at=5), COUNT_DATE, CENTRAL, None
    )

    assert values["cloud_cover"] == (NONE + PARTLY_CLOUDY) / 2


def test_too_few_hours_with_a_sky_leave_cloud_cover_unknown() -> None:
    hours = _hours([CLOUDY] * 7 + [None] * 3, [None] * 10, [None] * 10)

    assert "cloud_cover" not in count_day_stand_ins(hours, COUNT_DATE, CENTRAL, None)


def test_wind_direction_adds_up_the_hours_winds_and_snaps_to_a_compass_point() -> None:
    winds = [10.0] * 6 + [2.0] * 4
    directions = [350.0] * 6 + [180.0] * 4

    values = count_day_stand_ins(_hours([None] * 10, winds, directions), COUNT_DATE, CENTRAL, None)

    assert values["wind_from_north"] == 1.0
    assert values["wind_from_east"] == pytest.approx(0.0)
    assert values["min_wind_mph"] == 2.0


def test_a_day_of_calm_hours_is_calm_and_a_wind_with_no_direction_does_not_count() -> None:
    calm = _hours([None] * 10, [0.0] * 10, [None] * 10)
    undirected = _hours([None] * 10, [5.0] * 10, [None] * 3 + [90.0] * 7)

    calm_values = count_day_stand_ins(calm, COUNT_DATE, CENTRAL, None)

    assert (calm_values["wind_from_north"], calm_values["wind_from_east"]) == (0.0, 0.0)
    assert "wind_from_north" not in count_day_stand_ins(undirected, COUNT_DATE, CENTRAL, None)


def test_the_direction_check_counts_matches_one_point_misses_and_calm() -> None:
    north, northeast, south, calm = (1.0, 0.0), (HALF, HALF), (-1.0, 0.0), (0.0, 0.0)

    check = check_direction(
        [north, north, north, calm, calm], [north, northeast, south, calm, north]
    )

    assert check == DirectionCheck(
        counts=5, matched=2, within_one=3, recorded_calm=2, stand_in_calm=1
    )


def test_stand_in_checks_cover_only_the_terms_the_table_has() -> None:
    recorded = {
        2000: {"low_f": 1.0, "cloud_cover": 1.0, "wind_from_north": 1.0, "wind_from_east": 0.0}
    }
    past = {2000: {"low_f": 2.0, "cloud_cover": 1.0, "wind_from_north": 1.0, "wind_from_east": 0.0}}
    base = {2000: {"low_f": 1.0}}

    checks = check_stand_ins(recorded, past, {}, pooled_terms(ADDED_WEATHER))
    without = check_stand_ins(base, past, {}, SHARED_TERMS)

    assert checks.levels["cloud_cover"].matched == 1
    assert checks.direction == DirectionCheck(1, 1, 1, 0, 0)
    assert "cloud_cover" not in without.levels
    assert without.direction is None
    assert "min_wind_mph" not in without.terms
    assert np.isnan(checks.terms["low_f"].mean_difference)
