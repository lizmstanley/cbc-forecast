import math
from decimal import Decimal

import numpy as np
import pytest
from land_cover_fixtures import MapFetcher, coverage_description, geotiff

from cbc_forecast.cbc_results.download import CountDayWeather, RegionCircle, RegionCount
from cbc_forecast.land_cover.mrlc import (
    Coverage,
    coverage_description_url,
    land_cover_url,
    snapped_bounds,
)
from cbc_forecast.land_cover.raster import Circle
from cbc_forecast.pooled.fit import (
    OPEN_COUNTRY_TERM,
    SNOW_TERM,
    circle_data,
    make_fold,
    regional_fit,
    transferred_row,
    transferred_terms,
)
from cbc_forecast.pooled.forecast_model import OpenCountryModelError, build_pooled_model
from cbc_forecast.pooled.open_country import OpenCountry, open_country_share, region_open_country
from cbc_forecast.pooled.report import pooled_summary
from cbc_forecast.pooled.solve import Family
from cbc_forecast.pooled.stand_in_checks import check_stand_ins, recorded_weather
from cbc_forecast.pooled.table import SHARED_TERMS, region_table
from cbc_forecast.pooled.validate import (
    chance_species,
    circle_rows,
    number_species,
    pooled_validation,
)

RNG_SEED = 11
BUNTING = "Snow Bunting"
LONGSPUR = "Lapland Longspur"
SHARES = (0.1, 0.3, 0.5, 0.7, 0.2, 0.8)
# A 3 by 3 pixel box whose middle row and column fall inside the circle and corners outside.
CIRCLE = Circle(x=75.0, y=225.0, radius_m=40.0)
COVERAGE = Coverage(years=(2023, 2025), left=0.0, top=300.0)


def test_open_country_is_cropland_pasture_and_grassland() -> None:
    counts = {82: 3, 81: 1, 71: 1, 22: 4, 41: 1}

    assert open_country_share(counts) == pytest.approx(0.5)


def test_region_shares_come_from_the_latest_year_and_skip_a_circle_off_the_legend() -> None:
    bounds = snapped_bounds(COVERAGE, CIRCLE.x, CIRCLE.y, CIRCLE.radius_m)
    farm = [[250, 82, 250], [81, 22, 71], [250, 23, 250]]
    border = [[11, 250, 11], [11, 11, 11], [11, 11, 11]]
    shifted = Circle(x=CIRCLE.x + 300.0, y=CIRCLE.y, radius_m=CIRCLE.radius_m)
    shifted_bounds = snapped_bounds(COVERAGE, shifted.x, shifted.y, shifted.radius_m)
    fetcher = MapFetcher(
        {
            coverage_description_url(): coverage_description(COVERAGE.years),
            land_cover_url(2025, bounds): geotiff(farm, bounds.left, bounds.top),
            land_cover_url(2025, shifted_bounds): geotiff(
                border, shifted_bounds.left, shifted_bounds.top
            ),
        }
    )

    result = region_open_country(fetcher, {"ZZ00": CIRCLE, "ZZ01": shifted})

    assert result.year == 2025
    assert result.shares == {"ZZ00": pytest.approx(3 / 5)}


def _weather(snow: float, low: int) -> CountDayWeather:
    return CountDayWeather(
        low_f=low,
        high_f=low + 10,
        max_wind_mph=10,
        snow_depth_in=Decimal(str(snow)),
        still_water="frozen",
        moving_water="open",
        snow_falling="none",
        rain_falling=None,
        fog=False,
    )


def _circles(interaction: float, counts: int = 30) -> tuple[RegionCircle, ...]:
    """Synthetic circles where snow raises the bunting number in open country and lowers it
    in developed circles, by `interaction` per inch per unit of share from the mean."""
    rng = np.random.default_rng(RNG_SEED)
    mean = float(np.mean(SHARES))
    made = []
    for c, share in enumerate(SHARES):
        rows = []
        for i in range(counts):
            snow = float(rng.integers(0, 13))
            log_number = 2 + interaction * (share - mean) * snow + rng.normal(scale=0.3)
            longspur = {LONGSPUR: 1} if rng.random() < 0.5 else {}
            rows.append(
                RegionCount(
                    count_number=60 + i,
                    numbers={BUNTING: int(np.exp(log_number))} | longspur,
                    participants=int(rng.integers(5, 40)),
                    weather=_weather(snow, int(rng.integers(-20, 30))),
                    foot_hours=Decimal(int(rng.integers(5, 50))),
                    car_hours=Decimal(int(rng.integers(5, 50))),
                    feeder_hours=Decimal(int(rng.integers(0, 5))),
                    owling_hours=Decimal(0),
                )
            )
        made.append(RegionCircle(f"ZZ{c:02d}", "US-MN", tuple(rows)))
    return tuple(made)


def _shares() -> dict[str, float]:
    return {f"ZZ{c:02d}": share for c, share in enumerate(SHARES)}


def test_each_count_takes_its_circle_share_from_the_mean_and_an_unknown_one_at_it() -> None:
    circles = _circles(1.0, counts=12)
    shares = {"ZZ00": 0.2, "ZZ01": 0.6}

    table = region_table(circles[:3], [BUNTING], open_country=shares)

    share = make_fold(table, None).country_share

    assert share is not None
    by_circle = {c: float(share[table.circle == c][0]) for c in range(3)}
    assert by_circle == pytest.approx({0: -0.2, 1: 0.2, 2: 0.0})


def test_a_table_without_shares_has_no_open_country_term() -> None:
    table = region_table(_circles(1.0, counts=12)[:2], [BUNTING])

    assert make_fold(table, None).country_share is None
    assert OPEN_COUNTRY_TERM not in transferred_terms(table.terms, False, False)


@pytest.mark.parametrize("interaction", [0.3, -0.3], ids=["open-country-more", "developed-more"])
def test_the_regional_fit_finds_snow_acting_differently_with_open_country(
    interaction: float,
) -> None:
    table = region_table(_circles(interaction), [BUNTING], open_country=_shares())
    fold = make_fold(table, None)

    effects = regional_fit(table, fold, 0, Family.GAUSSIAN, is_water=False)

    terms = transferred_terms(table.terms, False, True)
    assert terms[-1] == OPEN_COUNTRY_TERM
    # True: 1.1 per standard deviation of snow per unit of share, before the penalty.
    assert math.copysign(1, interaction) * effects[-1] > 0.4
    assert abs(effects[terms.index(SNOW_TERM)]) < 0.15


def test_the_forecast_row_takes_snow_times_the_share_as_the_fit_does() -> None:
    table = region_table(_circles(0.3), [BUNTING], open_country=_shares())
    fold = make_fold(table, None)
    own = table.circle == 3
    row = int(np.flatnonzero(own)[4])

    data = circle_data(table, fold, 3, 0, Family.GAUSSIAN, is_water=False)
    assert fold.country_share is not None
    forecast = transferred_row(
        table.shared[row],
        fold.mean,
        fold.spread,
        float(fold.open_share[row]),
        False,
        table.terms,
        float(fold.country_share[row]),
    )

    np.testing.assert_allclose(forecast, data.transferred[4])
    snow = SHARED_TERMS.index(SNOW_TERM)
    assert forecast[-1] == pytest.approx(fold.z[row, snow] * (0.7 - np.mean(SHARES)))


def test_validation_reports_each_species_snow_effect_and_its_open_country_effect() -> None:
    table = region_table(_circles(0.3, counts=16), [BUNTING, LONGSPUR], open_country=_shares())
    own = circle_rows(table, "ZZ00")
    recorded = recorded_weather(table, "ZZ00")

    result = pooled_validation(
        table, "ZZ00", chance_species(table, own), number_species(table, own), {}, {}
    )
    summary = pooled_summary(
        result,
        table,
        ["US-MN"],
        {},
        {},
        check_stand_ins(recorded, recorded, {}, table.terms),
        OpenCountry(2025, _shares()),
    )

    assert result.numbers.terms[0][-1] == OPEN_COUNTRY_TERM
    section = summary["open_country"]
    assert (section["year"], section["circles_with_share"]) == (2025, len(SHARES))
    assert section["circle_share"] == 0.1
    assert section["region_mean"] == round(float(np.mean(SHARES)), 4)
    assert set(section["chances"]) == {LONGSPUR}
    assert set(section["numbers"][BUNTING]) == {SNOW_TERM, OPEN_COUNTRY_TERM}
    assert section["numbers"][BUNTING][OPEN_COUNTRY_TERM]["effect"] > 0


def test_a_fit_with_open_country_is_not_stored_for_the_forecast() -> None:
    table = region_table(_circles(0.3, counts=12)[:2], [BUNTING], open_country=_shares())
    own = circle_rows(table, "ZZ00")
    result = pooled_validation(
        table, "ZZ00", chance_species(table, own), number_species(table, own), {}, {}
    )

    with pytest.raises(OpenCountryModelError):
        build_pooled_model(table, result, ({}, {}), ({}, {}), {})
