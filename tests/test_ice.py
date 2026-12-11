import math
from collections.abc import Callable
from decimal import Decimal

import numpy as np
import pytest

from cbc_forecast.cbc_results.audubon import COUNT_NUMBER_OFFSET
from cbc_forecast.cbc_results.download import CountDayWeather, RegionCircle, RegionCount
from cbc_forecast.forecast.choose import TotalCheck
from cbc_forecast.pooled.forecast_model import PooledFamily, PooledModel
from cbc_forecast.pooled.ice import (
    ICE_INPUTS,
    WEATHER_INPUTS,
    IceCheck,
    IceChoice,
    IceEstimate,
    IceForm,
    IceModel,
    IceRows,
    LakesSlope,
    check_ice,
    fit_ice,
    ice_rows,
    lakes_slope,
    row_usual_levels,
    usual_levels,
)
from cbc_forecast.pooled.iemre import BEFORE_TERMS
from cbc_forecast.pooled.solve import Array
from cbc_forecast.pooled.stand_in_checks import own_ice_weather, with_ice
from cbc_forecast.pooled.table import FREEZE_LEVEL, SHARED_TERMS, RegionTable, region_table

RNG_SEED = 7
STILL = "still_water_frozen"
LEVEL_NAMES = {level: name for name, level in FREEZE_LEVEL.items()}
YEARS = range(1990, 2016)


def test_a_linear_fit_follows_its_input_and_stays_on_the_scale() -> None:
    x = np.linspace(0, 400, 41)
    inputs = np.column_stack([x, np.ones_like(x)])

    model = fit_ice(IceForm.LINEAR, inputs, x / 100)

    assert model.predict(np.array([[200.0, 1.0]]))[0] == pytest.approx(2.0)
    assert model.predict(np.array([[1000.0, 1.0], [-500.0, 1.0]])).tolist() == [3.0, 0.0]
    # An unknown input sits at its mean.
    assert model.predict(np.array([[math.nan, 1.0]]))[0] == pytest.approx(2.0)


def test_a_logistic_fit_reads_as_an_expected_level_between_its_levels() -> None:
    x = np.linspace(0, 300, 61)
    inputs = x[:, None]

    model = fit_ice(IceForm.LOGISTIC, inputs, np.floor(x / 100.01))

    cold, mild, middle = model.predict(np.array([[300.0], [0.0], [150.0]]))
    assert model.levels == (0.0, 1.0, 2.0)
    assert cold > 1.8 and mild < 0.2
    assert mild < middle < cold


def test_a_logistic_fit_on_two_levels_scores_each() -> None:
    x = np.linspace(0, 100, 21)

    model = fit_ice(IceForm.LOGISTIC, x[:, None], np.where(x > 50, 3.0, 0.0))

    assert model.levels == (0.0, 3.0)
    cold, mild = model.predict(np.array([[100.0], [0.0]]))
    assert cold > 2.5 and mild < 0.5


def _count(year: int, low: int, level: float) -> RegionCount:
    weather = CountDayWeather(
        low_f=low,
        high_f=low + 10,
        max_wind_mph=10,
        snow_depth_in=Decimal(2),
        still_water=LEVEL_NAMES[level],
        moving_water=None,
        snow_falling=None,
        rain_falling=None,
        fog=None,
    )
    return RegionCount(year - COUNT_NUMBER_OFFSET, {"Mallard": 1}, participants=10, weather=weather)


def _region(
    level_of: Callable[[float, float], float], circles: int = 20
) -> tuple[RegionTable, dict[tuple[str, int], dict[str, float]]]:
    """Synthetic circles whose still water level is `level_of(freezing degree-days, noise)`,
    each circle a steady amount colder."""
    rng = np.random.default_rng(RNG_SEED)
    made, before = [], {}
    for c in range(circles):
        code = f"ZZ{c:02d}"
        counts = []
        for year in YEARS:
            freezing = float(rng.uniform(0, 300)) + 20 * c
            level = float(np.clip(round(level_of(freezing, float(rng.normal())), 0), 0, 3))
            counts.append(_count(year, int(30 - freezing / 14), level))
            before[code, year] = {
                "freezing_degree_days_7": freezing / 4,
                "freezing_degree_days_14": freezing / 2,
                "freezing_degree_days_28": freezing,
                "thaw_degree_days_7": 0.0,
            }
        made.append(RegionCircle(code, "US-MN", tuple(counts)))
    return region_table(made, ["Mallard"]), before


def _own_weather(rows: IceRows, circle: int) -> dict[int, Array]:
    own = rows.circle == circle
    return dict(zip(rows.year[own].tolist(), rows.weather[own], strict=True))


def _open_or_frozen_at_random(_freezing: float, noise: float) -> float:
    """Open or frozen by a coin toss: no estimate gets nearer on average than the mean."""
    return 3.0 if noise > 0 else 0.0


def _check(
    level_of: Callable[[float, float], float], own_lakes: dict[int, float] | None = None
) -> IceCheck:
    table, before = _region(level_of)
    rows = ice_rows(table, before, STILL)
    return check_ice(table, rows, "ZZ00", STILL, _own_weather(rows, 0), own_lakes or {})


def test_ice_that_follows_the_cold_before_the_count_is_estimable_and_noise_is_not() -> None:
    tracked = _check(lambda freezing, noise: freezing / 100 + 0.2 * noise)
    unrelated = _check(_open_or_frozen_at_random)

    assert tracked.counts == len(YEARS)
    assert set(tracked.estimates) == {"linear", "logistic"}
    assert tracked.best is not None
    assert tracked.estimates[tracked.best.name] == min(tracked.estimates.values())
    assert tracked.is_estimable
    # The cold before the count, not the usual level, carries the gain.
    assert tracked.estimates[tracked.best.name] < 0.8 * tracked.usual_only
    assert unrelated.is_estimable is False


def test_a_held_out_years_levels_never_reach_its_own_estimate() -> None:
    table, before = _region(lambda freezing, noise: freezing / 100 + 0.2 * noise)
    held_out = 2001
    year_rows = table.year == held_out
    still = SHARED_TERMS.index(STILL)
    shared = table.shared.copy()
    shared[year_rows, still] = 3.0 - shared[year_rows, still]
    flipped = RegionTable(**{**table.__dict__, "shared": shared})

    checks = []
    for t in (table, flipped):
        rows = ice_rows(t, before, STILL)
        checks.append(
            check_ice(
                t,
                rows,
                "ZZ00",
                STILL,
                _own_weather(ice_rows(table, before, STILL), 0),
                {},
            )
        )

    assert checks[0].held_out[held_out] == pytest.approx(checks[1].held_out[held_out])
    assert checks[0].held_out[held_out + 1] != pytest.approx(checks[1].held_out[held_out + 1])


def test_too_few_counts_leave_the_check_empty() -> None:
    table, before = _region(lambda freezing, _noise: freezing / 100)
    rows = ice_rows(table, before, STILL)

    check = check_ice(table, rows, "ZZ00", STILL, {}, {})

    assert (check.counts, check.estimates, check.best, check.is_estimable) == (0, {}, None, False)
    assert math.isnan(check.usual_only)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        pytest.param(0.95, False, id="5% better"),
        pytest.param(0.9, True, id="10% better"),
    ],
)
def test_ice_needs_a_tenth_less_error_than_the_mean_to_count_as_estimable(
    error: float, expected: bool
) -> None:
    assert (
        IceCheck(40, 1.0, 1.0, {"linear": error}, IceChoice(IceForm.LINEAR, False), {}).is_estimable
        is expected
    )


def test_a_circles_usual_level_leaves_out_the_year_and_one_with_none_takes_the_mean() -> None:
    counts = (_count(2000, 0, 3.0), _count(2001, 0, 1.0))
    unknown = RegionCount(
        100,
        {"Mallard": 1},
        participants=10,
        weather=CountDayWeather(0, 5, 5, Decimal(0), None, None, None, None, None),
    )
    table = region_table(
        [RegionCircle("ZZ00", "US-MN", counts), RegionCircle("ZZ01", "US-MN", (unknown,))],
        ["Mallard"],
    )

    assert usual_levels(table, STILL, None).tolist() == [2.0, 2.0]
    assert usual_levels(table, STILL, 2001).tolist() == [3.0, 3.0]


def test_only_estimable_terms_feed_their_held_out_estimates_into_the_stand_ins() -> None:
    stand_ins = {2000: np.full(len(SHARED_TERMS), math.nan)}
    ice = {
        STILL: IceCheck(
            10, 1.0, 1.0, {"linear": 0.5}, IceChoice(IceForm.LINEAR, False), {2000: 2.5}
        ),
        "moving_water_frozen": IceCheck(
            10, 1.0, 1.0, {"linear": 0.99}, IceChoice(IceForm.LINEAR, False), {2000: 1.0}
        ),
    }

    fed = with_ice(stand_ins, ice, SHARED_TERMS)[2000]

    assert fed[SHARED_TERMS.index(STILL)] == 2.5
    assert math.isnan(fed[SHARED_TERMS.index("moving_water_frozen")])
    assert math.isnan(stand_ins[2000][SHARED_TERMS.index(STILL)])


def test_the_circles_ice_weather_takes_the_stand_ins_for_count_day() -> None:
    values = np.arange(len(SHARED_TERMS), dtype=np.float64)
    before = {2000: {t: float(i + 100) for i, t in enumerate(BEFORE_TERMS)}}

    weather = own_ice_weather({2000: values, 2001: values}, before, SHARED_TERMS)

    assert set(weather) == {2000}
    low, high, depth = (SHARED_TERMS.index(t) for t in ("low_f", "high_f", "snow_depth_in"))
    assert weather[2000].tolist() == [100.0, 101.0, 102.0, 103.0, low, high, depth]
    assert len(weather[2000]) == len(WEATHER_INPUTS)


def test_the_pooled_model_estimates_ice_from_its_stand_ins_with_offsets() -> None:
    weights = dict.fromkeys(ICE_INPUTS, 0.0) | {"low_f": -0.1, "usual_level": 1.0}
    zeros, ones = (0.0,) * len(ICE_INPUTS), (1.0,) * len(ICE_INPUTS)
    model = IceModel(IceForm.LINEAR, zeros, ones, (tuple(weights.values()),), (0.0,), ())
    family = PooledFamily(1.0, {}, {}, {})
    pooled = PooledModel(
        terms=SHARED_TERMS,
        term_mean=(0.0,) * len(SHARED_TERMS),
        term_spread=(1.0,) * len(SHARED_TERMS),
        open_share=0.0,
        offsets={"low_f": -2.0},
        effort={},
        chances=family,
        numbers=family,
        total=TotalCheck(1, 0.0, 0.0, 0.0, 0.0),
        ice={STILL: IceEstimate(model, 1.5, None)},
        when_found=None,
    )

    levels = pooled.water_ice({"low_f": 7.0}, dict.fromkeys(BEFORE_TERMS, 0.0), None)

    # The low is 7 - 2 = 5 °F on the counters' scale.
    assert levels == {STILL: pytest.approx(1.5 - 0.5)}


def test_a_rows_usual_level_leaves_out_its_own_count() -> None:
    counts = (_count(2000, 0, 3.0), _count(2001, 0, 1.0), _count(2002, 0, 2.0))
    lone = (_count(2000, 0, 0.0),)
    table = region_table(
        [RegionCircle("ZZ00", "US-MN", counts), RegionCircle("ZZ01", "US-MN", lone)], ["Mallard"]
    )
    before = {
        (code, year): dict.fromkeys(BEFORE_TERMS, 0.0)
        for code in ("ZZ00", "ZZ01")
        for year in (2000, 2001, 2002)
    }
    rows = ice_rows(table, before, STILL)
    kept = rows.year != 2002
    training = IceRows(rows.circle[kept], rows.year[kept], rows.level[kept], rows.weather[kept])

    usual = row_usual_levels(table, training, STILL, 2002)

    # ZZ00 in 2000 reads its 2001 level, and 2001 its 2000 level; ZZ01 has no other count, so
    # it takes the mean over circles without 2002: (2 + 0) / 2.
    assert usual.tolist() == [1.0, 3.0, 1.0]


def test_a_year_with_no_recorded_level_still_gets_an_estimate_but_no_score() -> None:
    table, before = _region(lambda freezing, noise: freezing / 100 + 0.2 * noise)
    rows = ice_rows(table, before, STILL)
    own_weather = _own_weather(rows, 0)
    still = SHARED_TERMS.index(STILL)
    shared = table.shared.copy()
    shared[(table.circle == 0) & (table.year == 2001), still] = math.nan
    unrecorded = RegionTable(**{**table.__dict__, "shared": shared})

    check = check_ice(
        unrecorded, ice_rows(unrecorded, before, STILL), "ZZ00", STILL, own_weather, {}
    )

    assert check.counts == len(YEARS) - 1
    assert 2001 in check.held_out


def test_a_year_takes_no_estimate_when_the_other_years_find_no_gain() -> None:
    check = _check(_open_or_frozen_at_random)

    assert check.held_out == {}


def test_the_lakes_slope_follows_the_misses_and_needs_years_and_spread() -> None:
    shares = {year: (year % 4) / 3 for year in YEARS}
    misses = {year: 1.5 * (share - 0.5) for year, share in shares.items()}

    fitted = lakes_slope(misses, shares)
    flat = lakes_slope(misses, dict.fromkeys(YEARS, 1.0))
    few = lakes_slope({1990: 1.0}, {1990: 0.0})

    assert fitted.slope == pytest.approx(1.5)
    assert (flat.slope, few) == (0.0, LakesSlope(0.0, 0.0))
    assert fitted.adjust(2.9, 1.0) == 3.0
    assert fitted.adjust(1.0, None) == 1.0


def test_a_circles_own_lake_share_wins_when_it_tells_what_the_region_cant() -> None:
    table, _ = _region(_open_or_frozen_at_random)
    own = table.circle == 0
    levels = table.shared[own, SHARED_TERMS.index(STILL)]
    shares = {int(y): level / 3 for y, level in zip(table.year[own], levels, strict=True)}

    check = _check(_open_or_frozen_at_random, shares)

    assert set(check.estimates) == {
        "linear",
        "logistic",
        "linear+lakes_frozen_share",
        "logistic+lakes_frozen_share",
    }
    assert check.best is not None
    assert check.best.uses_lakes
    assert check.is_estimable


def test_an_estimate_with_a_lakes_slope_moves_with_the_share() -> None:
    zeros, ones = (0.0,) * len(ICE_INPUTS), (1.0,) * len(ICE_INPUTS)
    model = IceModel(
        IceForm.LINEAR, zeros, ones, (tuple(dict.fromkeys(ICE_INPUTS, 0.0).values()),), (1.0,), ()
    )
    estimate = IceEstimate(model, 1.0, LakesSlope(2.0, 0.5))
    weather = np.zeros(len(WEATHER_INPUTS))

    assert estimate.level(weather, 1.0) == pytest.approx(2.0)
    assert estimate.level(weather, None) == pytest.approx(1.0)


def test_a_held_out_years_level_never_reaches_its_lakes_slope() -> None:
    table, before = _region(lambda freezing, noise: freezing / 100 + 0.2 * noise)
    held_out = 2001
    own_year = (table.circle == 0) & (table.year == held_out)
    still = SHARED_TERMS.index(STILL)
    shared = table.shared.copy()
    shared[own_year, still] = 3.0 - shared[own_year, still]
    flipped = RegionTable(**{**table.__dict__, "shared": shared})
    own_weather = _own_weather(ice_rows(table, before, STILL), 0)
    shares = {year: (year % 3) / 2 for year in YEARS}

    checks = [
        check_ice(t, ice_rows(t, before, STILL), "ZZ00", STILL, own_weather, shares)
        for t in (table, flipped)
    ]

    assert checks[0].held_out[held_out] == pytest.approx(checks[1].held_out[held_out])
