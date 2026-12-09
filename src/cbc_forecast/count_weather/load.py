from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import astuple, dataclass
from datetime import date

import psycopg

from cbc_forecast.count_weather.page import Measurements, PublishedWeather


class CountsNotLoadedError(ValueError):
    """Weather was published for count years that have no `cbc_count` row."""

    def __init__(self, circle_id: int, years: Sequence[int]) -> None:
        super().__init__(
            f"count weather: circle {circle_id} has no CBC results loaded for {list(years)};"
            " run `cbc-forecast load-cbc` first"
        )
        self.circle_id = circle_id
        self.years = tuple(years)


class WeatherYearMismatchError(ValueError):
    """A weather row links to a count whose loaded results give a different year."""

    def __init__(self, count_number: int, weather_year: int, count_year: int) -> None:
        super().__init__(
            f"MOU weather: count {count_number} is shown as {weather_year},"
            f" its loaded results say {count_year}"
        )
        self.count_number = count_number
        self.weather_year = weather_year
        self.count_year = count_year


class ConflictingWeatherError(ValueError):
    """Repeated rows for one year differ, and no rule picks one."""

    def __init__(self, year: int) -> None:
        super().__init__(f"MOU weather for {year}: repeated rows differ and no rule picks one")
        self.year = year


@dataclass(frozen=True)
class LoadedCount:
    count_year: int
    count_date: date | None


@dataclass(frozen=True)
class CountWeather:
    count_number: int
    measurements: Measurements


def resolve_weather(
    published: Sequence[PublishedWeather], counts: Mapping[int, LoadedCount], circle_id: int
) -> tuple[CountWeather, ...]:
    """One weather record per count that has real values, ordered by count number.

    Rows that record nothing but zeros are placeholders and are dropped. Among repeated
    rows for a count, a row dated on the loaded count date wins; then the row recording
    the most values.

    @param counts: the circle's loaded counts, keyed by count number.
    @raises CountsNotLoadedError: a count with weather has no loaded results.
    @raises WeatherYearMismatchError: a row's year differs from its loaded count's year.
    @raises ConflictingWeatherError: repeated rows differ and no rule picks one.
    """
    rows_by_count: defaultdict[int, list[PublishedWeather]] = defaultdict(list)
    for row in published:
        if row.measurements.recorded_count() > 0:
            rows_by_count[row.count_number].append(row)
    missing = sorted({rows[0].year for n, rows in rows_by_count.items() if n not in counts})
    if missing:
        raise CountsNotLoadedError(circle_id, missing)
    return tuple(
        CountWeather(number, _pick(rows_by_count[number], counts[number]))
        for number in sorted(rows_by_count)
    )


def read_loaded_counts(conn: psycopg.Connection, circle_id: int) -> dict[int, LoadedCount]:
    rows = conn.execute(
        "SELECT count_number, count_year, count_date FROM public.cbc_count WHERE circle_id = %s",
        (circle_id,),
    ).fetchall()
    return {number: LoadedCount(year, count_date) for number, year, count_date in rows}


def load_circle_weather(
    conn: psycopg.Connection, circle_id: int, published: Sequence[PublishedWeather]
) -> tuple[CountWeather, ...]:
    """Replaces the circle's stored weather with the resolved rows, in one transaction.

    @returns: the rows stored.
    @raises CountsNotLoadedError: the circle's CBC results are not loaded for a year.
    @raises WeatherYearMismatchError: a row's year differs from its loaded count's year.
    @raises ConflictingWeatherError: repeated rows differ and no rule picks one.
    """
    with conn.transaction(), conn.cursor() as cur:
        weather = resolve_weather(published, read_loaded_counts(conn, circle_id), circle_id)
        cur.execute("DELETE FROM public.cbc_count_weather WHERE circle_id = %s", (circle_id,))
        cur.executemany(
            "INSERT INTO public.cbc_count_weather"
            " (circle_id, count_number, low_temp_f, high_temp_f,"
            "  wind_low_mph, wind_low_direction, wind_high_mph, wind_high_direction,"
            "  snow_depth_in, lake_ice, stream_ice, cloud_am, cloud_pm,"
            "  precipitation_am, precipitation_pm)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            [(circle_id, w.count_number, *astuple(w.measurements)) for w in weather],
        )
    return weather


def _pick(rows: Sequence[PublishedWeather], count: LoadedCount) -> Measurements:
    for row in rows:
        if row.year != count.count_year:
            raise WeatherYearMismatchError(row.count_number, row.year, count.count_year)
    year = count.count_year
    on_count_date = [
        r for r in rows if count.count_date is not None and r.weather_date == count.count_date
    ]
    candidates = on_count_date or rows
    most = max(r.measurements.recorded_count() for r in candidates)
    best = {r.measurements for r in candidates if r.measurements.recorded_count() == most}
    if len(best) > 1:
        raise ConflictingWeatherError(year)
    return best.pop()
