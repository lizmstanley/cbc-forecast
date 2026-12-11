import math
from collections.abc import Callable
from dataclasses import replace
from decimal import Decimal

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression, Ridge

from cbc_forecast.cbc_results.download import CountDayWeather, Cutoff, RegionCircle, RegionCount
from cbc_forecast.pooled.fit import (
    circle_data,
    circle_predict,
    make_fold,
    regional_fit,
    transferred_terms,
)
from cbc_forecast.pooled.forecast_model import (
    build_pooled_model,
    raised_stand_ins,
    recent_histories,
    ships,
)
from cbc_forecast.pooled.report import pooled_summary
from cbc_forecast.pooled.solve import (
    Array,
    Design,
    Family,
    Penalty,
    fit,
    fit_one,
    mean_response,
)
from cbc_forecast.pooled.stand_in_checks import check_stand_ins, recorded_weather
from cbc_forecast.pooled.table import SHARED_TERMS, RegionTable, region_table
from cbc_forecast.pooled.validate import (
    ALONE,
    NESTED,
    STRENGTHS,
    WITHOUT_WEATHER,
    FamilyResult,
    benjamini_hochberg,
    chance_species,
    circle_rows,
    forecast_strength,
    jackknife_error,
    number_species,
    pooled_validation,
    pooled_version,
    regional_effects,
    stand_in_version,
)

RNG_SEED = 7
GOOSE = "Canada Goose"
JUNCO = "Dark-eyed Junco"


def _one_group(x: Array, y: Array, strength: float, family: Family) -> Array:
    rows, inputs = x.shape
    design = Design(x, np.ones((rows, 1)), np.zeros(rows, np.intp), y)
    penalty = Penalty(np.full(inputs, strength), np.zeros(inputs), np.zeros(1), np.zeros((1, 1)))
    result = fit(design, penalty, family)
    return np.asarray(np.r_[result.shared, result.local[0]])


def test_a_gaussian_fit_matches_scikit_learn_ridge() -> None:
    rng = np.random.default_rng(RNG_SEED)
    x = rng.normal(size=(40, 3))
    y = x @ [1.0, -2.0, 0.5] + 3 + rng.normal(size=40)

    ridge = Ridge(alpha=10.0).fit(x, y)

    np.testing.assert_allclose(
        _one_group(x, y, 10.0, Family.GAUSSIAN), [*ridge.coef_, ridge.intercept_], atol=1e-8
    )


def test_a_logistic_fit_matches_scikit_learn_at_c_one_tenth() -> None:
    rng = np.random.default_rng(RNG_SEED)
    x = rng.normal(size=(60, 3))
    y = (x @ [1.5, -1.0, 0.0] + rng.logistic(size=60) > 0).astype(np.float64)

    logistic = LogisticRegression(C=0.1, tol=1e-12, max_iter=10_000).fit(x, y)

    np.testing.assert_allclose(
        _one_group(x, y, 10.0, Family.LOGISTIC),
        [*logistic.coef_[0], logistic.intercept_[0]],
        atol=1e-5,
    )


@pytest.mark.parametrize("family", list(Family))
def test_group_blocks_give_the_fit_of_one_column_per_group(family: Family) -> None:
    rng = np.random.default_rng(RNG_SEED)
    group = np.repeat(np.arange(4), [8, 12, 10, 15]).astype(np.intp)
    rows = len(group)
    x = rng.normal(size=(rows, 2))
    effort = rng.normal(size=rows)
    link = x @ [0.8, -0.4] + np.array([-1.0, 0.0, 0.5, 1.0])[group] + 0.3 * effort
    y = link + rng.normal(size=rows)
    if family is Family.LOGISTIC:
        y = (link + rng.logistic(size=rows) > 0).astype(np.float64)
    blocks = Design(x, np.column_stack([np.ones(rows), effort]), group, y)
    penalty = Penalty(
        np.full(2, 10.0), np.array([0.2, 0.1]), np.array([0.1, 10.0]), np.zeros((4, 2))
    )
    # The same problem with every group's columns written out, as one group with no locals.
    one_hot = np.eye(4)[group]
    wide = np.column_stack([x, one_hot, one_hot * effort[:, None]])
    flat = Penalty(
        np.r_[penalty.shared, np.full(4, 0.1), np.full(4, 10.0)],
        np.r_[penalty.shared_prior, np.zeros(8)],
        np.zeros(0),
        np.zeros((1, 0)),
    )
    expected = fit(Design(wide, np.zeros((rows, 0)), np.zeros(rows, np.intp), y), flat, family)

    result = fit(blocks, penalty, family)

    np.testing.assert_allclose(result.shared, expected.shared[:2], atol=1e-8)
    np.testing.assert_allclose(result.local[:, 0], expected.shared[2:6], atol=1e-8)
    np.testing.assert_allclose(result.local[:, 1], expected.shared[6:], atol=1e-8)


def test_a_strong_penalty_holds_coefficients_at_their_prior() -> None:
    rng = np.random.default_rng(RNG_SEED)
    x = rng.normal(size=(30, 2))
    y = x @ [3.0, 3.0] + rng.normal(size=30)
    design = Design(x, np.ones((30, 1)), np.zeros(30, np.intp), y)
    prior = np.array([-1.0, 0.5])

    result = fit(
        design, Penalty(np.full(2, 1e9), prior, np.zeros(1), np.zeros((1, 1))), Family.GAUSSIAN
    )

    np.testing.assert_allclose(result.shared, prior, atol=1e-6)


@pytest.mark.parametrize("family", list(Family))
def test_the_one_circle_solver_matches_the_group_solver(family: Family) -> None:
    rng = np.random.default_rng(RNG_SEED)
    x = rng.normal(size=(50, 3))
    link = x @ [0.6, -0.3, 0.2] + 0.4
    y = link + rng.normal(size=50)
    if family is Family.LOGISTIC:
        y = (link + rng.logistic(size=50) > 0).astype(np.float64)
    strength, prior = np.array([100.0, 100.0, 10.0]), np.array([0.5, -0.5, 0.0])
    design = Design(x, np.ones((50, 1)), np.zeros(50, np.intp), y)
    expected = fit(design, Penalty(strength, prior, np.zeros(1), np.zeros((1, 1))), family)

    coefficients, intercept = fit_one(x, y, strength, prior, family)

    np.testing.assert_allclose(coefficients, expected.shared, atol=1e-8)
    assert intercept == pytest.approx(expected.local[0, 0])


def test_the_one_circle_solver_settles_from_a_prior_far_from_the_counts() -> None:
    # A full Newton step from this prior overshoots until every chance is 0 or 1.
    x = np.array([[-3.0], [-3.0], [-3.0], [-3.0], [-3.0], [3.0]])
    y = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    strength, prior = np.array([1.0]), np.array([-5.0])

    coefficients, intercept = fit_one(x, y, strength, prior, Family.LOGISTIC)

    chances = mean_response(x @ coefficients + intercept, Family.LOGISTIC)
    gradient = x.T @ (chances - y) + strength * (coefficients - prior)
    np.testing.assert_allclose(gradient, 0.0, atol=1e-6)
    assert np.sum(chances - y) == pytest.approx(0.0, abs=1e-6)


def _weather(low: int, still: str = "frozen", moving: str | None = "open") -> CountDayWeather:
    return CountDayWeather(
        low_f=low,
        high_f=low + 10,
        max_wind_mph=10,
        snow_depth_in=Decimal(2),
        still_water=still,
        moving_water=moving,
        snow_falling="none",
        rain_falling=None,
        fog=False,
    )


def _circles(counts: int = 24, circles: int = 4) -> tuple[RegionCircle, ...]:
    """Synthetic circles where cold lowers the goose number and the chance of a junco."""
    rng = np.random.default_rng(RNG_SEED)
    made = []
    for c in range(circles):
        rows = []
        for i in range(counts):
            low = int(rng.integers(-20, 30))
            geese = int(np.exp(3 + 0.05 * low + rng.normal(scale=0.3)))
            junco = rng.random() < 1 / (1 + math.exp(-(0.1 * low + rng.normal())))
            rows.append(
                RegionCount(
                    count_number=60 + i,
                    numbers={GOOSE: geese} | ({JUNCO: 1} if junco else {}),
                    participants=int(rng.integers(5, 40)),
                    weather=_weather(low, moving="open" if c % 2 else "frozen"),
                    foot_hours=Decimal(int(rng.integers(5, 50))),
                    car_hours=Decimal(int(rng.integers(5, 50))),
                    feeder_hours=Decimal(int(rng.integers(0, 5))),
                    owling_hours=Decimal(0),
                )
            )
        made.append(RegionCircle(f"ZZ{c:02d}", "US-MN" if c < 2 else "US-WI", tuple(rows)))
    return tuple(made)


def test_a_count_missing_a_required_input_is_not_fitted_but_counts_in_history() -> None:
    circle = _circles(counts=6, circles=1)[0]
    gap = RegionCount(count_number=59, numbers={GOOSE: 1}, participants=10, weather=None)
    table = region_table([RegionCircle("ZZ00", "US-MN", (gap, *circle.counts))], [GOOSE])

    rates, _ = table.histories()

    assert table.year.tolist() == [1959 + i for i in range(6)]
    # The first fitted count's history is the count with no weather.
    assert rates[0, 0] == 1.0


def test_a_held_out_year_leaves_every_circle_and_every_history() -> None:
    table = region_table(_circles(counts=14), [GOOSE, JUNCO])
    held_out = 1965

    fold = make_fold(table, held_out)
    rates, _ = table.histories((held_out,))

    assert not fold.fitted[table.year == held_out].any()
    assert fold.fitted[table.year != held_out].sum() == len(table.codes) * 12
    after = table.year == held_out + 1
    # The count after the held-out year averages its last 10 counts without that year.
    expected = table.found[(table.year >= 1955) & (table.year < held_out) & (table.circle == 0)]
    assert rates[after & (table.circle == 0), 1][0] == pytest.approx(expected[:, 1].mean())


def _with_held_out_year(
    circles: tuple[RegionCircle, ...], year: int, change: Callable[[RegionCount], RegionCount]
) -> tuple[RegionCircle, ...]:
    return tuple(
        RegionCircle(c.code, c.region, tuple(change(n) if n.year == year else n for n in c.counts))
        for c in circles
    )


def test_nothing_fitted_reads_the_held_out_year_of_any_circle() -> None:
    circles = _circles(counts=14)
    held_out = 1966
    changed = _with_held_out_year(
        circles,
        held_out,
        lambda n: RegionCount(
            n.count_number,
            {s: 50 * k for s, k in n.numbers.items()} | {JUNCO: 1},
            3 * (n.participants or 1),
            _weather(200, still="open", moving="frozen"),
            Decimal(400),
            Decimal(400),
            None,
            None,
        ),
    )
    tables = [region_table(c, [GOOSE, JUNCO]) for c in (circles, changed)]

    folds = [make_fold(t, held_out) for t in tables]

    kept = tables[0].year != held_out
    np.testing.assert_allclose(folds[0].mean, folds[1].mean)
    np.testing.assert_allclose(folds[0].spread, folds[1].spread)
    np.testing.assert_allclose(folds[0].open_share, folds[1].open_share)
    np.testing.assert_allclose(folds[0].z[kept], folds[1].z[kept])
    np.testing.assert_allclose(folds[0].log_numbers[kept], folds[1].log_numbers[kept])
    for family in Family:
        np.testing.assert_allclose(
            regional_fit(tables[0], folds[0], 0, family, is_water=True),
            regional_fit(tables[1], folds[1], 0, family, is_water=True),
        )


def test_a_held_out_count_is_predicted_without_its_own_numbers() -> None:
    circles = _circles(counts=14)
    held_out = 1966
    changed = _with_held_out_year(
        circles, held_out, lambda n: replace(n, numbers={GOOSE: 5000, JUNCO: 1})
    )

    predictions = []
    for version in (circles, changed):
        table = region_table(version, [GOOSE, JUNCO])
        fold = make_fold(table, held_out)
        data = circle_data(table, fold, 0, 0, Family.GAUSSIAN, is_water=True)
        regional = regional_fit(table, fold, 0, Family.GAUSSIAN, is_water=True)
        history = fold.log_numbers[table.circle == 0, 0]
        held = int(np.searchsorted(data.years, held_out))
        fitted = (data.years != held_out) & ~np.isnan(history)
        predictions.append(
            circle_predict(data, history, fitted, held, Family.GAUSSIAN, [None, (10.0, regional)])
        )

    assert predictions[0] == pytest.approx(predictions[1])


def test_the_regional_fit_finds_the_shared_cold_effect() -> None:
    table = region_table(_circles(counts=40, circles=6), [GOOSE, JUNCO])
    fold = make_fold(table, None)

    geese = regional_fit(table, fold, 0, Family.GAUSSIAN, is_water=True)
    junco = regional_fit(table, fold, 1, Family.LOGISTIC, is_water=False)

    assert len(geese) == len(transferred_terms(SHARED_TERMS, True, False))
    assert len(junco) == len(SHARED_TERMS)
    # Low and high temperature move together, so their effects share the warm-day rise.
    assert geese[0] + geese[1] > 0.3
    assert junco[0] + junco[1] > 0.3


def test_the_found_only_fit_predicts_the_number_seen_on_the_counts_that_found_it() -> None:
    # Every count that finds a junco sees exactly one.
    circles = _circles(counts=16)
    table = region_table(circles, [GOOSE, JUNCO])
    own = circle_rows(table, "ZZ00")

    result = pooled_validation(
        table,
        "ZZ00",
        chance_species(table, own),
        number_species(table, own),
        {GOOSE: "waterfowl"},
        _recorded_stand_ins(table, "ZZ00"),
    )

    found, numbers = result.when_found, result.numbers
    junco = numbers.species.index(JUNCO)
    missed = numbers.actual[:, junco] == 0
    assert missed.any() and not missed.all()
    assert np.isnan(found.actual[missed, junco]).all()
    assert found.actual[~missed, junco] == pytest.approx(math.log(2))
    for version in (WITHOUT_WEATHER, ALONE, *(stand_in_version(x) for x in STRENGTHS)):
        assert found.versions[version][:, junco] == pytest.approx(math.log(2), abs=0.03)
    # The fit over every count averages in the misses, so it mostly predicts fewer.
    overall = numbers.versions[stand_in_version(forecast_strength(numbers))][:, junco]
    assert (overall < math.log(2)).sum() > len(overall) / 2
    raised = raised_stand_ins(result)
    assert raised[:, junco] == pytest.approx(np.maximum(overall, math.log(2)), abs=0.03)
    assert found.scores(WITHOUT_WEATHER, np.array([False, True])) == pytest.approx(0.0, abs=1e-3)
    recorded = recorded_weather(table, "ZZ00")
    checks = check_stand_ins(recorded, recorded, {}, table.terms)
    summary = pooled_summary(result, table, ["US-MN"], {}, {GOOSE: "waterfowl"}, checks)[
        "when_found"
    ]
    assert summary["held_out_counts_found"] == int((~np.isnan(found.actual)).sum())
    assert summary["scores"]["found_only_raised"] <= summary["scores"]["number_over_every_count"]
    assert summary["with_pooled_chance"]["species"] == 1


def _recorded_stand_ins(table: RegionTable, code: str) -> dict[int, Array]:
    own = table.circle == table.code_index(code)
    return dict(zip(table.year[own].tolist(), table.shared[own], strict=True))


def test_validation_scores_every_scored_year_and_summarizes_without_count_values() -> None:
    circles = _circles(counts=16)
    table = region_table(circles, [GOOSE, JUNCO])
    own = circle_rows(table, "ZZ00")
    chances, numbers = chance_species(table, own), number_species(table, own)
    recorded = recorded_weather(table, "ZZ00")

    result = pooled_validation(
        table, "ZZ00", chances, numbers, {GOOSE: "waterfowl"}, _recorded_stand_ins(table, "ZZ00")
    )
    summary = pooled_summary(
        result,
        table,
        ["US-MN", "US-WI"],
        {"US-WI": Cutoff(44.5, frozenset({"ZZ09", "ZZ10"}))},
        {GOOSE: "waterfowl"},
        check_stand_ins(recorded, recorded, {}, table.terms),
    )

    assert (result.chances.species, result.numbers.species) == ((JUNCO,), (GOOSE, JUNCO))
    assert result.chances.years == tuple(range(1960, 1975))
    assert result.numbers.jackknife[0].shape == (
        16,
        len(transferred_terms(SHARED_TERMS, True, False)),
    )
    assert not np.isnan(result.numbers.versions[ALONE]).any()
    assert summary["region"] == {
        "circles": 4,
        "counts": 60,
        "by_region": {"US-MN": {"circles": 2, "counts": 30}, "US-WI": {"circles": 2, "counts": 30}},
        "years": [1960, 1974],
    }
    assert summary["north_of"] == {"US-WI": {"latitude": 44.5, "circles_left_out": 2}}
    assert summary["numbers"]["scores"][WITHOUT_WEATHER] > summary["numbers"]["scores"][ALONE]
    # Each version's per-year scores average to its total, so two runs compare year by year.
    for name, family in (("chances", result.chances), ("numbers", result.numbers)):
        for version in ("history", *family.versions):
            per_year = family.year_scores(version)
            assert list(per_year) == list(family.years)
            assert np.mean(list(per_year.values())) == pytest.approx(family.scores(version))
        assert set(summary[name]["year_scores"]) == {"history", *family.versions}
        assert summary[name]["year_scores"][ALONE]["1960"] == round(
            family.year_scores(ALONE)[1960], 4
        )
    # The years differ, so a per-year score is not the total repeated.
    assert len(set(result.numbers.year_scores(ALONE).values())) > 1
    assert "Canada Goose" not in str(summary["region"])
    # Each held-out year takes the predictions of the strength its inner errors picked.
    numbers_result = result.numbers
    assert len(numbers_result.chosen) == len(numbers_result.years)
    for row, strength in enumerate(numbers_result.chosen):
        np.testing.assert_array_equal(
            numbers_result.versions[NESTED][row],
            numbers_result.versions[pooled_version(strength)][row],
        )
    assert sum(summary["numbers"]["nested_strengths"].values()) == len(numbers_result.years)
    # Stand-ins equal to what the counters recorded predict as the recorded weather does.
    for family in (result.chances, result.numbers):
        for strength in STRENGTHS:
            np.testing.assert_allclose(
                family.versions[stand_in_version(strength)],
                family.versions[pooled_version(strength)],
            )
    assert summary["forecast"]["numbers"]["strength"] in STRENGTHS
    assert summary["forecast"]["stand_ins"]["low_f"]["mean_absolute_error"] == 0.0


def test_a_circle_history_can_leave_out_two_years() -> None:
    table = region_table(_circles(counts=14, circles=1), [GOOSE])

    rates, logs = table.circle_histories(0, (1965, 1967))

    years = table.year.tolist()
    expected = table.log_numbers[[y not in (1965, 1967) and y < 1968 for y in years], 0][-10:]
    assert logs[years.index(1968), 0] == pytest.approx(expected.mean())
    assert rates.shape == logs.shape == (14, 1)


def test_jackknife_error_matches_its_formula() -> None:
    folds = np.array([[1.0], [2.0], [4.0]])

    error = jackknife_error(folds)

    mean = 7 / 3
    expected = math.sqrt(2 / 3 * ((1 - mean) ** 2 + (2 - mean) ** 2 + (4 - mean) ** 2))
    assert error[0] == pytest.approx(expected)


def test_benjamini_hochberg_adjusts_in_rank_order() -> None:
    assert benjamini_hochberg([0.04, 0.01, 0.03, 0.5]) == pytest.approx(
        [0.04 * 4 / 3, 0.04, 0.04 * 4 / 3, 0.5]
    )


def test_the_circle_side_never_fits_the_held_out_count() -> None:
    circles = _circles(counts=16)
    held_out = 1966
    changed = _with_held_out_year(
        circles, held_out, lambda n: replace(n, numbers={GOOSE: 5000, JUNCO: 1})
    )
    results = []
    for version in (circles, changed):
        table = region_table(version, [GOOSE, JUNCO])
        own = circle_rows(table, "ZZ00")
        results.append(
            pooled_validation(
                table, "ZZ00", chance_species(table, own), number_species(table, own), {}, {}
            ).numbers
        )

    row = results[0].years.index(held_out)
    assert results[0].actual[row, 0] != results[1].actual[row, 0]
    # The pick itself can move: the inner fits' regional effects are first order, and the
    # held-out year reaches them through the fits on every year.
    for name in (WITHOUT_WEATHER, ALONE, *(pooled_version(s) for s in STRENGTHS)):
        np.testing.assert_allclose(
            results[0].versions[name][row], results[1].versions[name][row], err_msg=name
        )


def test_the_stored_pooled_fit_predicts_as_the_circle_fit_on_every_year() -> None:
    table = region_table(_circles(counts=16), [GOOSE, JUNCO])
    own = circle_rows(table, "ZZ00")
    result = pooled_validation(
        table,
        "ZZ00",
        chance_species(table, own),
        number_species(table, own),
        {GOOSE: "waterfowl"},
        {},
    )
    fold = make_fold(table, None)
    last = int(np.flatnonzero(table.circle == 0)[-1])
    histories = ({JUNCO: float(fold.rates[last, 1])}, {GOOSE: float(fold.log_numbers[last, 0])})
    values = dict(zip(SHARED_TERMS, table.shared[last], strict=True))
    weather = {t: v for t, v in values.items() if not t.startswith("log_")}
    effort = {t: v for t, v in values.items() if t.startswith("log_")}

    model = build_pooled_model(table, result, ({}, effort), histories, {})
    chances, numbers = model.predict(
        weather, round(math.exp(table.log_participants[last])), int(table.year[last])
    )

    data = circle_data(table, fold, 0, 0, Family.GAUSSIAN, is_water=True)
    history = fold.log_numbers[table.circle == 0, 0]
    pull = (model.numbers.strength, result.numbers.effects[0])
    (expected,) = circle_predict(
        data, history, ~np.isnan(history), len(data.years) - 1, Family.GAUSSIAN, [pull]
    )
    assert numbers[GOOSE][0] == pytest.approx(expected)
    assert numbers[GOOSE][1] < numbers[GOOSE][0] < numbers[GOOSE][2]
    assert 0 < chances[JUNCO] < 1
    assert model.total.years == len(result.chances.years)


def test_the_stored_pooled_fit_keeps_each_regional_effect_s_adjusted_p_value() -> None:
    table = region_table(_circles(counts=16), [GOOSE, JUNCO])
    own = circle_rows(table, "ZZ00")
    result = pooled_validation(
        table,
        "ZZ00",
        chance_species(table, own),
        number_species(table, own),
        {GOOSE: "waterfowl"},
        {},
    )

    model = build_pooled_model(table, result, ({}, {}), ({}, {}), {})

    for stored, family in ((model.chances, result.chances), (model.numbers, result.numbers)):
        kept = {
            (species, term): p
            for species, fitted in stored.species.items()
            for term, p in fitted.adjusted_p_values.items()
        }
        expected = {(e.species, e.term): e.adjusted_p_value for e in regional_effects(family)}
        assert kept == expected
        assert len(expected) > len(family.species)


def test_recent_histories_use_the_last_ten_counts_before_the_year() -> None:
    found = {year: frozenset({GOOSE} if year % 2 else set()) for year in range(2000, 2020)}
    numbers = {year: {GOOSE: 3} for year in range(2001, 2020, 2)}

    rates, logs = recent_histories(found, numbers, 2015)

    assert rates == {GOOSE: 0.5}
    assert logs == {GOOSE: pytest.approx(math.log(4) / 2)}


def _without_weather(family: FamilyResult, predicted: Array) -> FamilyResult:
    return replace(family, versions={**family.versions, WITHOUT_WEATHER: predicted})


def test_the_pooled_fit_ships_only_when_its_stand_in_scores_beat_without_weather() -> None:
    table = region_table(_circles(counts=16), [GOOSE, JUNCO])
    own = circle_rows(table, "ZZ00")
    result = pooled_validation(
        table, "ZZ00", chance_species(table, own), number_species(table, own), {}, {}
    )
    chances, numbers = result.chances, result.numbers

    perfect = replace(
        result,
        chances=_without_weather(chances, chances.actual),
        numbers=_without_weather(numbers, numbers.actual),
    )
    worst = replace(
        result,
        chances=_without_weather(chances, 1 - chances.actual),
        numbers=_without_weather(numbers, numbers.actual + 5),
    )
    one_worse = replace(worst, numbers=perfect.numbers)

    assert (ships(perfect), ships(worst), ships(one_worse)) == (False, True, False)
