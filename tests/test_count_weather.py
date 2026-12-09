from dataclasses import replace
from datetime import date
from decimal import Decimal

import pytest
from conftest import CIRCLE_ID, WEATHER_SUMMARY, read_fixture

from cbc_forecast.cbc_results.pages import PageFormatError
from cbc_forecast.count_weather.codes import (
    CodeField,
    UnknownWeatherCodeError,
    load_weather_codes,
)
from cbc_forecast.count_weather.load import (
    ConflictingWeatherError,
    CountsNotLoadedError,
    CountWeather,
    LoadedCount,
    WeatherYearMismatchError,
    resolve_weather,
)
from cbc_forecast.count_weather.page import (
    Measurements,
    PublishedWeather,
    parse_weather_summary,
)

LOADED_COUNTS = {
    124: LoadedCount(2023, None),
    125: LoadedCount(2024, date(2024, 12, 21)),
    126: LoadedCount(2025, date(2025, 12, 20)),
}
ROW = (
    '<tr><td><a href="years_summary.php?cy=126">2025</a></td><td>2025-12-20</td>'
    "<td>12</td><td>22</td><td>18 Northwest</td><td>40 Northwest</td><td>{snow}</td>"
    "<td>f</td><td>pf</td><td>cl</td><td>cl</td><td>{precipitation}</td><td>no</td></tr>"
)
NOTHING = Measurements(*([None] * 13))


def _page(*rows: str) -> bytes:
    return f'<table class="tableBeige">{"".join(rows)}</table>'.encode()


def _parse(html: bytes) -> tuple[PublishedWeather, ...]:
    return parse_weather_summary(html, WEATHER_SUMMARY, load_weather_codes())


def _published(
    count_number: int, year: int, day: date | None, low_temp_f: int, wind_low_mph: int | None = None
) -> PublishedWeather:
    measurements = replace(NOTHING, low_temp_f=low_temp_f, wind_low_mph=wind_low_mph)
    return PublishedWeather(count_number, year, day, measurements)


def test_summary_resolves_to_one_row_per_count_with_real_values() -> None:
    weather = resolve_weather(
        _parse(read_fixture("weather_summary.html")), LOADED_COUNTS, CIRCLE_ID
    )

    assert weather == (
        # Two rows for 2023 differ; the one recording cloud cover and precipitation wins.
        CountWeather(
            124,
            Measurements(
                -5, 15, 0, "calm", 5, "calm", Decimal("1.75"),
                "open", "mostly_open", "fog", "clear", "light_snow", "heavy_snow",
            ),
        ),
        # The exact repeat and the all-zero placeholder collapse into one row.
        CountWeather(
            125,
            Measurements(
                14, 30, 9, None, 21, "e", Decimal("0"),
                "partly_frozen", "partly_open", "overcast", "overcast", "none", "none",
            ),
        ),
        # The row on the loaded count date wins over a later row that records more.
        CountWeather(
            126,
            Measurements(
                12, 22, 18, "nw", 40, "nw", Decimal("7"),
                "frozen", "partly_frozen", "clear", "clear", None, None,
            ),
        ),
    )  # fmt: skip


@pytest.mark.parametrize(
    ("snow", "inches"),
    [
        pytest.param("0", Decimal("0"), id="zero"),
        pytest.param("14", Decimal("14"), id="whole"),
        pytest.param("6-8", Decimal("7"), id="range"),
        pytest.param("0-1", Decimal("0.5"), id="range-from-zero"),
        pytest.param("1-2.50", Decimal("1.75"), id="decimal-range"),
        pytest.param("", None, id="blank"),
    ],
)
def test_snow_depth_takes_the_midpoint_of_a_range(snow: str, inches: Decimal | None) -> None:
    (row,) = _parse(_page(ROW.format(snow=snow, precipitation="no")))

    assert row.measurements.snow_depth_in == inches


def test_unknown_code_fails_with_year_field_and_value() -> None:
    with pytest.raises(UnknownWeatherCodeError, match="unknown precipitation code 'xs'") as err:
        _parse(_page(ROW.format(snow="0", precipitation="xs")))

    assert (err.value.year, err.value.field, err.value.code) == (
        2025,
        CodeField.PRECIPITATION,
        "xs",
    )


def test_malformed_snow_fails_the_parse() -> None:
    with pytest.raises(PageFormatError, match="unexpected snow depth '6 to 8'"):
        _parse(_page(ROW.format(snow="6 to 8", precipitation="no")))


def test_page_without_weather_table_fails() -> None:
    with pytest.raises(PageFormatError, match="no weather table"):
        _parse(b"<html><body>Not found</body></html>")


def test_repeats_that_differ_equally_fail_rather_than_guess() -> None:
    rows = (
        _published(126, 2025, date(2025, 12, 27), low_temp_f=10),
        _published(126, 2025, date(2025, 12, 28), low_temp_f=12),
    )

    with pytest.raises(ConflictingWeatherError, match="2025"):
        resolve_weather(rows, LOADED_COUNTS, CIRCLE_ID)


def test_weather_for_a_count_not_loaded_names_the_years() -> None:
    rows = (_published(127, 2026, None, low_temp_f=8), _published(126, 2025, None, low_temp_f=9))

    with pytest.raises(CountsNotLoadedError, match="load-cbc") as err:
        resolve_weather(rows, {}, CIRCLE_ID)

    assert err.value.years == (2025, 2026)


def test_placeholder_for_a_count_not_loaded_is_ignored() -> None:
    rows = (_published(127, 2026, None, low_temp_f=0, wind_low_mph=0),)

    assert resolve_weather(rows, LOADED_COUNTS, CIRCLE_ID) == ()


def test_weather_year_must_match_the_loaded_count() -> None:
    rows = (_published(126, 2024, None, low_temp_f=9),)

    with pytest.raises(WeatherYearMismatchError, match="count 126 is shown as 2024"):
        resolve_weather(rows, LOADED_COUNTS, CIRCLE_ID)
