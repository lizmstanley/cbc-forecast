import http.client
import json
import logging
import math
import urllib.request
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import psycopg
import pytest
from conftest import EXAMPLE_CIRCLE

from cbc_forecast.airport_weather.iem import DailyObservation, HourlyObservation, Window
from cbc_forecast.airport_weather.load import WindowWeather
from cbc_forecast.db import database_url, migrate
from cbc_forecast.effort import PARTY_HOURS
from cbc_forecast.fetch import PoliteDownloader
from cbc_forecast.forecast.choose import ChanceSource, TotalCheck
from cbc_forecast.forecast.count_day import CountDayWeather, TooFarAheadError
from cbc_forecast.forecast.data import CenterNotLoadedError, Circle, load_circle
from cbc_forecast.forecast.discussion import PastTotal
from cbc_forecast.forecast.ebird import keyed_downloader
from cbc_forecast.forecast.fetched import FetchedReadings
from cbc_forecast.forecast.files import write_forecast
from cbc_forecast.forecast.model_file import (
    AddedCandidate,
    ForecastModel,
    ModelFile,
    read_model_file,
    write_model_file,
)
from cbc_forecast.forecast.open_meteo import forecast_url
from cbc_forecast.forecast.readings import DatabaseReadings, Readings
from cbc_forecast.forecast.report import Forecast, input_rows, to_json
from cbc_forecast.forecast.run import (
    Sources,
    fit_forecast_model,
    run_forecast,
    run_model_forecast,
)
from cbc_forecast.land_cover.load import LatLon
from cbc_forecast.model.candidates import Candidate
from cbc_forecast.model.data import Inputs, load_counts
from cbc_forecast.model.fit import Model
from cbc_forecast.model.report import load_species_groups
from cbc_forecast.pooled.forecast_model import PooledFamily, PooledModel, PooledSpecies
from cbc_forecast.pooled.ice import ICE_INPUTS, IceEstimate, IceForm, IceModel
from cbc_forecast.pooled.iemre import before_count_url
from cbc_forecast.pooled.table import SHARED_TERMS, WEATHER_TERMS
from cbc_forecast.rivers.usgs import Reading

CIRCLE_ID = 902
JORDAN = "log10_discharge_cfs:USGS-05330000"
NO_CENTER_CIRCLE_ID = 903
COUNT_DATE = date(2026, 12, 19)
# Noon Central on Dec 14: observed hours run to here, and the fixture forecast starts here.
NOW = datetime(2026, 12, 14, 18, tzinfo=UTC)
KEY = "made-up-key-7f3a"
FIXTURES = Path(__file__).parent / "fixtures"
RESPONSES = {
    "https://api.weather.gov/points/44.8127,-93.2199": FIXTURES / "nws" / "points.json",
    "https://api.weather.gov/gridpoints/XXX/10,20": FIXTURES / "nws" / "grid_data.json",
    "https://api.ebird.org/v2/data/obs/geo/recent?lat=44.8127&lng=-93.2199&dist=13&back=7": (
        FIXTURES / "ebird" / "recent.json"
    ),
    forecast_url(44.8127, -93.2199): FIXTURES / "open_meteo" / "forecast.json",
    before_count_url(LatLon(44.8127, -93.2199), COUNT_DATE): FIXTURES
    / "iemre"
    / "before_count.json",
}


class FakeResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self._body


@pytest.fixture
def requests(monkeypatch: pytest.MonkeyPatch) -> list[urllib.request.Request]:
    """Serves the made-up NWS and eBird responses, recording each request."""
    made: list[urllib.request.Request] = []

    def urlopen(request: urllib.request.Request, timeout: float) -> FakeResponse:
        made.append(request)
        return FakeResponse(RESPONSES[request.full_url].read_bytes())

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return made


@pytest.fixture
def conn() -> Iterator[psycopg.Connection]:
    """Made-up counts 2010 to 2023 with weather, and observed weather before the count.

    Rolled back, so tests leave the database as they found it.
    """
    with psycopg.connect(database_url()) as connection, connection.transaction(force_rollback=True):
        migrate(connection)
        connection.execute("DELETE FROM public.weather_hourly")
        connection.execute("DELETE FROM public.weather_daily")
        connection.execute(
            "DELETE FROM public.cbc_circle WHERE circle_id = ANY(%s)",
            ([CIRCLE_ID, NO_CENTER_CIRCLE_ID],),
        )
        _circles(connection)
        _counts(connection)
        _observed(connection)
        yield connection


def _circles(conn: psycopg.Connection) -> None:
    conn.execute(
        "INSERT INTO public.cbc_circle (circle_id, name, center, boundary)"
        " SELECT %(id)s, 'Example Lake', p, ST_Transform("
        "   ST_Buffer(ST_Transform(p, 5070), 7.5 * 1609.344, 'quad_segs=64'), 4326)"
        " FROM (SELECT ST_SetSRID(ST_MakePoint(-93.2199, 44.8127), 4326) AS p) AS c",
        {"id": CIRCLE_ID},
    )
    conn.execute(
        "INSERT INTO public.cbc_circle (circle_id, name) VALUES (%s, 'No Center')",
        (NO_CENTER_CIRCLE_ID,),
    )


def _counts(conn: psycopg.Connection) -> None:
    """Mallard every year, Snowy Owl in even years, and Smew twice, each count's weather
    a few degrees off the year before."""
    conn.execute(
        "INSERT INTO public.cbc_count"
        " (circle_id, count_number, count_year, count_date, participants)"
        " SELECT %s, y - 1900, y, make_date(y, 12, 15), 40 + y %% 7"
        " FROM generate_series(2010, 2023) AS y",
        (CIRCLE_ID,),
    )
    conn.execute(
        "INSERT INTO public.cbc_species_count (circle_id, count_number, mou_bird_id,"
        " reported_name, scientific_name, species, number_seen, is_count_week, mou_status)"
        " SELECT %(c)s, y - 1900, b.id, b.name, b.name, b.name, 1, false, 'plain'"
        " FROM generate_series(2010, 2023) AS y"
        " JOIN (VALUES (1, 'Mallard'), (2, 'Snowy Owl'), (3, 'Smew')) AS b (id, name)"
        "   ON b.name = 'Mallard'"
        "   OR (b.name = 'Snowy Owl' AND y %% 2 = 0)"
        "   OR (b.name = 'Smew' AND y IN (2012, 2019))",
        {"c": CIRCLE_ID},
    )
    conn.execute(
        "INSERT INTO public.weather_hourly (station, observed_at, temperature_f, wind_speed_kt)"
        " SELECT 'MSP', t, 5 + (y % 5) * 6, 4 + y % 3"
        " FROM generate_series(2010, 2023) AS y,"
        " generate_series("
        "   (make_date(y, 12, 1))::timestamp AT TIME ZONE 'America/Chicago',"
        "   (make_date(y, 12, 16))::timestamp AT TIME ZONE 'America/Chicago' - interval '1 hour',"
        "   interval '1 hour') AS t"
    )
    conn.execute(
        "INSERT INTO public.weather_daily (station, observed_on, snow_depth_in, precip_in)"
        " SELECT 'MNTMSP', make_date(y, 12, 15), y % 4, 0.0 FROM generate_series(2010, 2023) AS y"
    )


def _observed(conn: psycopg.Connection) -> None:
    """20 °F every hour from local midnight 14 days before the count through noon today, and
    3 inches of snow on the ground the day before."""
    conn.execute(
        "INSERT INTO public.weather_hourly (station, observed_at, temperature_f, wind_speed_kt)"
        " SELECT 'MSP', t, 20.0, 5.0 FROM generate_series("
        "   '2026-12-05'::timestamp AT TIME ZONE 'America/Chicago', %s - interval '1 hour',"
        "   interval '1 hour') AS t",
        (NOW,),
    )
    conn.execute(
        "INSERT INTO public.weather_daily (station, observed_on, snow_depth_in, precip_in)"
        " VALUES ('MNTMSP', '2026-12-13', 3.0, 0.0), ('MNTMSP', '2026-12-14', NULL, NULL)"
    )


def _river_discharge(conn: psycopg.Connection) -> None:
    """One gauge: 3000 ft³/s two days before the count, against 2000 and 4000 on the 2022 and
    2023 count days."""
    conn.execute("DELETE FROM public.river_daily")
    conn.execute(
        "INSERT INTO public.river_gauge (site_id, river, name)"
        " VALUES ('USGS-05330000', 'Minnesota River', 'Minnesota River near Jordan, MN')"
        " ON CONFLICT (site_id) DO NOTHING"
    )
    conn.execute(
        "INSERT INTO public.river_daily"
        " (site_id, observed_on, measure, value, is_approved, qualifiers)"
        " VALUES ('USGS-05330000', '2022-12-15', 'discharge_cfs', 2000, true, '{}'),"
        " ('USGS-05330000', '2023-12-15', 'discharge_cfs', 4000, true, '{}'),"
        " ('USGS-05330000', '2026-12-17', 'discharge_cfs', 3000, false, '{}')"
    )


def _discharge_tracking_snowy_owl(conn: psycopg.Connection) -> None:
    """The day before each count, 8000 ft³/s in the even years Snowy Owl is found and 1000 in
    odd years, so discharge predicts it better than either model version."""
    _river_discharge(conn)
    conn.execute(
        "INSERT INTO public.river_daily"
        " (site_id, observed_on, measure, value, is_approved, qualifiers)"
        " SELECT 'USGS-05330000', make_date(y, 12, 14), 'discharge_cfs',"
        "   CASE WHEN y % 2 = 0 THEN 8000 ELSE 1000 END, true, '{}'"
        " FROM generate_series(2010, 2023) AS y"
    )


def _sources(conn: psycopg.Connection, refreshed: list[date], environ: dict[str, str]) -> Sources:
    """Reads the readings stored in the database, recording each window's count date."""

    def readings(window: Window) -> Readings:
        refreshed.append(window.target)
        return DatabaseReadings(conn)

    return Sources(
        nws=PoliteDownloader(min_interval_s=0),
        open_meteo=PoliteDownloader(min_interval_s=0),
        iemre=PoliteDownloader(min_interval_s=0),
        ebird=keyed_downloader(environ),
        readings=readings,
    )


def _snowy_owl_chance(
    conn: psycopg.Connection, weather: CountDayWeather, *, use_weather: bool
) -> float:
    """Snowy Owl's chance from one model version, refitted here."""
    model = Model(load_counts(conn, CIRCLE_ID, EXAMPLE_CIRCLE), use_weather=use_weather)
    return model.predict(_inputs(weather)).chances["Snowy Owl"]


def _inputs(weather: CountDayWeather) -> Inputs:
    """The count's inputs with the recent mean of 44 participants."""
    return Inputs(
        weather.low_f,
        weather.high_f,
        weather.mean_wind_mph,
        weather.precip_in,
        weather.snow_depth_in,
        weather.freezing_degree_days,
        participants=44,
        count_year=2026,
    )


def test_forecast_combines_observed_and_forecast_weather_with_the_model(
    conn: psycopg.Connection, requests: list[urllib.request.Request]
) -> None:
    refreshed: list[date] = []
    _river_discharge(conn)

    forecast = run_forecast(
        conn,
        CIRCLE_ID,
        EXAMPLE_CIRCLE,
        COUNT_DATE,
        NOW,
        None,
        _sources(conn, refreshed, {}),
    )

    weather = forecast.weather
    assert refreshed == [COUNT_DATE]
    assert [(r.discharge_cfs, r.past_counts, r.below) for r in forecast.discussion.rivers] == [
        (3000, 2, 1)
    ]
    assert (weather.low_f, weather.high_f) == pytest.approx((14.0, 32.0))
    assert weather.precip_in == pytest.approx(0.5)
    assert weather.snow_depth_in == pytest.approx(5.0)
    assert weather.freezing_degree_days == pytest.approx(9 * 12 + (32 - 21.5) + 4 * 9)
    assert weather.forecast_freezing_days == 5
    # 2019 to 2023: 40 plus 3, 4, 5, 6, 0.
    assert (forecast.turnout.counters, forecast.turnout.counters_set) == (44, False)
    assert forecast.count_year == 2026
    chances = {s.species: s for s in forecast.species}
    assert chances["Mallard"].source is ChanceSource.FOUND_RATE
    # One Mallard on every count, so its number and range are 1; Snowy Owl's 7 counts are
    # too few to model its number.
    mallard = chances["Mallard"].number
    assert mallard is not None
    assert (mallard.typical, mallard.low, mallard.high) == pytest.approx((1, 1, 1))
    found = mallard.when_found
    assert found is not None
    assert (found.typical, found.low, found.high) == pytest.approx((1, 1, 1))
    assert chances["Snowy Owl"].number is None
    assert chances["Snowy Owl"].source in {ChanceSource.WEATHER, ChanceSource.WITHOUT_WEATHER}
    by_version = {
        version: _snowy_owl_chance(conn, forecast.weather, use_weather=version)
        for version in (True, False)
    }
    assert by_version[True] != pytest.approx(by_version[False])
    chosen = chances["Snowy Owl"].source is ChanceSource.WEATHER
    assert chances["Snowy Owl"].chance == pytest.approx(by_version[chosen])
    assert forecast.expected_total == pytest.approx(sum(s.chance for s in forecast.species))
    assert forecast.total_low <= forecast.expected_total <= forecast.total_high
    # 2014 to 2023: Mallard every year, Snowy Owl in 5, Smew in 1.
    assert forecast.history_average == pytest.approx(1 + 5 / 10 + 1 / 10)
    assert forecast.sightings is None
    assert [r.host for r in requests] == ["api.weather.gov", "api.weather.gov"]
    # Snow depth 0 to 3 in on past counts, 5 this year.
    snow = next(r for r in forecast.discussion.ranks if r.input == "snow_depth_in")
    assert (snow.past_counts, snow.below, snow.as_extreme_since) == (14, 14, None)
    # 2012 found all three species; 2023, an odd year, only Mallard.
    worth_noting = forecast.worth_noting
    assert (worth_noting.record.year, worth_noting.record.species) == (2012, 3)
    assert (worth_noting.last_count.year, worth_noting.last_count.species) == (2023, 1)


def test_turnout_predicts_the_chosen_chances_again_with_only_the_counters_changed(
    conn: psycopg.Connection, requests: list[urllib.request.Request]
) -> None:
    forecast = run_forecast(
        conn, CIRCLE_ID, EXAMPLE_CIRCLE, COUNT_DATE, NOW, None, _sources(conn, [], {})
    )

    # Snowy Owl is the only modeled species: Mallard keeps its found rate and Smew is rare.
    owl = next(s for s in forecast.species if s.species == "Snowy Owl")
    counts = load_counts(conn, CIRCLE_ID, EXAMPLE_CIRCLE)
    model = Model(counts, use_weather=owl.source is ChanceSource.WEATHER)
    inputs = _inputs(forecast.weather)
    counters = [c.inputs.participants for c in counts if c.inputs is not None]
    average = sum(counters) / len(counters)

    def owl_chance(participants: int) -> float:
        return model.predict(replace(inputs, participants=participants)).chances["Snowy Owl"]

    turnout = forecast.turnout
    assert turnout.extra_species == pytest.approx(owl_chance(54) - owl.chance)
    assert turnout.extra_species != pytest.approx(0)
    assert turnout.species_above_average_turnout == pytest.approx(
        owl.chance - owl_chance(round(average))
    )
    # One Mallard on every count, so more counters add no birds.
    assert turnout.extra_birds == pytest.approx(0)
    assert (turnout.past_counts, turnout.past_low, turnout.past_high) == (
        len(counters),
        min(counters),
        max(counters),
    )
    assert turnout.past_average == pytest.approx(average)


def test_a_kept_candidate_feeds_its_species_with_its_latest_value(
    conn: psycopg.Connection, requests: list[urllib.request.Request]
) -> None:
    _discharge_tracking_snowy_owl(conn)
    forecast = run_forecast(
        conn, CIRCLE_ID, EXAMPLE_CIRCLE, COUNT_DATE, NOW, None, _sources(conn, [], {})
    )

    owl = next(s for s in forecast.species if s.species == "Snowy Owl")
    assert owl.added_input == JORDAN
    assert [(a.candidate.name, a.species) for a in forecast.added_inputs] == [(JORDAN, 1)]
    assert forecast.added_inputs[0].value == pytest.approx(math.log10(3000))
    counts = load_counts(conn, CIRCLE_ID, EXAMPLE_CIRCLE)
    model = Model(
        counts,
        use_weather=owl.source is ChanceSource.WEATHER,
        candidate=JORDAN,
        species={"Snowy Owl"},
    )
    expected = model.predict(_inputs(forecast.weather), {JORDAN: math.log10(3000)})
    assert owl.chance == pytest.approx(expected.chances["Snowy Owl"])
    use_weather = owl.source is ChanceSource.WEATHER
    assert owl.version_chance == pytest.approx(
        _snowy_owl_chance(conn, forecast.weather, use_weather=use_weather)
    )
    assert owl.version_chance != pytest.approx(owl.chance)


def test_a_kept_candidate_with_no_reading_leaves_its_species_on_their_version(
    conn: psycopg.Connection, requests: list[urllib.request.Request]
) -> None:
    _discharge_tracking_snowy_owl(conn)
    conn.execute("DELETE FROM public.river_daily WHERE observed_on > '2026-01-01'")

    forecast = run_forecast(
        conn, CIRCLE_ID, EXAMPLE_CIRCLE, COUNT_DATE, NOW, None, _sources(conn, [], {})
    )

    owl = next(s for s in forecast.species if s.species == "Snowy Owl")
    assert owl.added_input is None
    assert [(a.candidate.name, a.value, a.species) for a in forecast.added_inputs] == [
        (JORDAN, None, 1)
    ]
    use_weather = owl.source is ChanceSource.WEATHER
    assert owl.chance == pytest.approx(
        _snowy_owl_chance(conn, forecast.weather, use_weather=use_weather)
    )


def test_the_record_counts_a_count_with_no_date_or_participants(
    conn: psycopg.Connection, requests: list[urllib.request.Request]
) -> None:
    conn.execute(
        "INSERT INTO public.cbc_count (circle_id, count_number, count_year) VALUES (%s, 1, 1901)",
        (CIRCLE_ID,),
    )
    conn.execute(
        "INSERT INTO public.cbc_species_count (circle_id, count_number, mou_bird_id,"
        " reported_name, scientific_name, species, number_seen, is_count_week)"
        " SELECT %s, 1, b.id, b.name, b.name, b.name, 1, false"
        " FROM (VALUES (1, 'Mallard'), (2, 'Snowy Owl'), (3, 'Smew'), (4, 'Gadwall'))"
        "   AS b (id, name)",
        (CIRCLE_ID,),
    )

    forecast = run_forecast(
        conn, CIRCLE_ID, EXAMPLE_CIRCLE, COUNT_DATE, NOW, None, _sources(conn, [], {})
    )

    record = forecast.worth_noting.record
    assert (record.year, record.species) == (1901, 4)


def test_participants_set_by_the_forecaster_replace_the_recent_mean(
    conn: psycopg.Connection, requests: list[urllib.request.Request]
) -> None:
    forecast = run_forecast(
        conn, CIRCLE_ID, EXAMPLE_CIRCLE, COUNT_DATE, NOW, 75, _sources(conn, [], {})
    )

    assert (forecast.turnout.counters, forecast.turnout.counters_set) == (75, True)


def test_ebird_flags_sightings_inside_the_circle_and_the_key_stays_out_of_output_and_logs(
    conn: psycopg.Connection,
    requests: list[urllib.request.Request],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    sources = _sources(conn, [], {"EBIRD_API_KEY": KEY})

    forecast = run_forecast(conn, CIRCLE_ID, EXAMPLE_CIRCLE, COUNT_DATE, NOW, None, sources)
    paths = write_forecast(tmp_path, forecast)

    document = json.loads(paths[0].read_text(encoding="utf-8"))
    flags = {s["species"]: s["seen_recently"] for s in document["species"]}
    # The Mallard was 13 km north of the center, outside the 12.07 km circle.
    assert flags == {"Mallard": False, "Snowy Owl": True, "Smew": False}
    assert document["ebird"] == {"unmatched_names": ["gull sp."]}
    keys_sent = {r.host: r.get_header("X-ebirdapitoken") for r in requests}
    assert keys_sent == {"api.weather.gov": None, "api.ebird.org": KEY}
    assert all(KEY not in r.full_url for r in requests)
    assert all(KEY not in path.read_text(encoding="utf-8") for path in paths)
    assert "api.ebird.org" in caplog.text
    assert KEY not in caplog.text


def test_a_count_past_the_nws_forecast_takes_open_meteo_for_the_days_beyond(
    conn: psycopg.Connection, requests: list[urllib.request.Request], tmp_path: Path
) -> None:
    count_date = date(2026, 12, 21)

    forecast = run_forecast(
        conn, CIRCLE_ID, EXAMPLE_CIRCLE, count_date, NOW, None, _sources(conn, [], {})
    )
    document = json.loads(write_forecast(tmp_path, forecast)[0].read_text(encoding="utf-8"))

    weather = forecast.weather
    assert [r.host for r in requests] == [
        "api.weather.gov",
        "api.weather.gov",
        "api.open-meteo.com",
    ]
    # Open-Meteo alternates 8 and 12 °F, 8 mph, and 0.01 in of rain each hour.
    assert (weather.low_f, weather.high_f, weather.mean_wind_mph) == (8.0, 12.0, 8.0)
    assert weather.precip_in == pytest.approx(0.24)
    # NWS: 2 in on Dec 18 and 1 in on Dec 19; then Open-Meteo, 0.1 in each hour from noon
    # Dec 19 to 6 AM on count day.
    assert weather.forecast_snowfall_in == pytest.approx(3 + 42 * 0.1)
    # Observed 20 °F to noon Dec 14; NWS 23 °F to Dec 19, which is 14 and 32 °F; Dec 20 at 10.
    assert weather.freezing_degree_days == pytest.approx(7 * 12 + (32 - 21.5) + 4 * 9 + 4.5 + 22)
    assert forecast.lead_days == 7
    assert document["inputs"]["low_f"]["source"] == "Open-Meteo forecast"
    assert document["inputs"]["freezing_degree_days"]["source"] == (
        "observed and NWS and Open-Meteo forecast"
    )
    assert document["long_range"]["lead_days"] == 7
    assert any("Open-Meteo" in line for line in document["attribution"])


def test_a_count_today_uses_its_observed_hours_and_the_forecast_for_the_rest(
    conn: psycopg.Connection, requests: list[urllib.request.Request], tmp_path: Path
) -> None:
    today = date(2026, 12, 14)
    # The fixture's observed hours start Dec 5; a count today needs them from Nov 30.
    conn.execute(
        "INSERT INTO public.weather_hourly (station, observed_at, temperature_f, wind_speed_kt)"
        " SELECT 'MSP', t, 20.0, 5.0 FROM generate_series("
        "   '2026-11-30'::timestamp AT TIME ZONE 'America/Chicago',"
        "   '2026-12-05'::timestamp AT TIME ZONE 'America/Chicago' - interval '1 hour',"
        "   interval '1 hour') AS t"
    )

    forecast = run_forecast(
        conn, CIRCLE_ID, EXAMPLE_CIRCLE, today, NOW, None, _sources(conn, [], {})
    )
    document = json.loads(write_forecast(tmp_path, forecast)[0].read_text(encoding="utf-8"))

    weather = forecast.weather
    # Observed 20 °F and 5 kt to noon; NWS 23 °F and 10 mph from noon.
    assert (weather.low_f, weather.high_f) == (20.0, 23.0)
    assert weather.mean_wind_mph == pytest.approx((12 * 5 * 1.15078 + 12 * 10) / 24)
    # NWS precipitation starts at noon, so the whole day's comes from Open-Meteo.
    assert [r.host for r in requests][-1] == "api.open-meteo.com"
    assert weather.precip_in == pytest.approx(0.24)
    # Dec 13's depth, and no forecast snowfall before this morning's reading time.
    assert weather.snow_depth_in == pytest.approx(3.0)
    assert (weather.freezing_degree_days, weather.forecast_freezing_days) == (14 * 12, 0)
    assert forecast.lead_days == 0
    inputs = document["inputs"]
    assert inputs["low_f"]["source"] == "observed and NWS forecast"
    assert inputs["mean_wind_mph"]["source"] == "observed and NWS forecast"
    assert inputs["precip_in"]["source"] == "Open-Meteo forecast"
    assert inputs["freezing_degree_days"]["source"] == "observed"
    assert "days out" not in document["long_range"]["note"]


def test_a_count_past_the_open_meteo_forecast_names_the_first_day_it_can_run(
    conn: psycopg.Connection, requests: list[urllib.request.Request]
) -> None:
    refreshed: list[date] = []
    sources = _sources(conn, refreshed, {})

    # The fixture's last hour is 23:00 UTC Dec 22, 31 hours short of the count day's end.
    with pytest.raises(TooFarAheadError, match="run on or after 2026-12-16"):
        run_forecast(conn, CIRCLE_ID, EXAMPLE_CIRCLE, date(2026, 12, 23), NOW, None, sources)

    assert refreshed == []


def test_a_circle_without_a_center_stops_before_any_download(
    conn: psycopg.Connection, requests: list[urllib.request.Request]
) -> None:
    with pytest.raises(CenterNotLoadedError, match="load-land-cover"):
        run_forecast(
            conn, NO_CENTER_CIRCLE_ID, EXAMPLE_CIRCLE, COUNT_DATE, NOW, None, _sources(conn, [], {})
        )

    assert requests == []


def _model_file(conn: psycopg.Connection, path: Path) -> ModelFile:
    """The model file fit-model writes, for the counts after the latest, 2023, read back."""
    circle = load_circle(conn, CIRCLE_ID)
    groups = load_species_groups()
    model = fit_forecast_model(conn, CIRCLE_ID, circle, EXAMPLE_CIRCLE, groups, 2024)
    write_model_file(path, ModelFile("mou:900", circle, model))
    return read_model_file(path)


def test_a_forecast_from_the_model_file_equals_the_forecast_from_the_database(
    conn: psycopg.Connection, requests: list[urllib.request.Request], tmp_path: Path
) -> None:
    _discharge_tracking_snowy_owl(conn)
    sources = _sources(conn, [], {"EBIRD_API_KEY": KEY})
    model_file = _model_file(conn, tmp_path / "model.json")

    from_database = run_forecast(conn, CIRCLE_ID, EXAMPLE_CIRCLE, COUNT_DATE, NOW, None, sources)
    from_file = run_model_forecast(
        model_file.circle,
        lambda _: model_file.model,
        EXAMPLE_CIRCLE,
        COUNT_DATE,
        NOW,
        None,
        sources,
    )

    assert from_file == from_database
    assert [a.candidate.name for a in from_file.added_inputs] == [JORDAN]
    assert from_file.sightings is not None
    assert from_file.sightings.species
    assert [r.past_counts for r in from_file.discussion.rivers] == [2]


def _fetched() -> FetchedReadings:
    """The readings the database fixture and `_river_discharge` store for the count's window."""
    window = Window(COUNT_DATE, EXAMPLE_CIRCLE.time_zone)
    hours = int((NOW - window.starts_at) / timedelta(hours=1))
    hourly = tuple(
        HourlyObservation("MSP", window.starts_at + timedelta(hours=h), 20.0, 5.0, None, None, None)
        for h in range(hours)
    )
    daily = (
        DailyObservation("MNTMSP", date(2026, 12, 13), 3.0, 0.0),
        DailyObservation("MNTMSP", date(2026, 12, 14), None, None),
    )
    discharge = Reading("USGS-05330000", date(2026, 12, 17), "discharge_cfs", 3000.0, False, ())
    return FetchedReadings(WindowWeather(window, hourly, daily), (), (discharge,), ())


def test_a_forecast_from_fetched_readings_equals_one_from_the_same_readings_stored(
    conn: psycopg.Connection, requests: list[urllib.request.Request], tmp_path: Path
) -> None:
    _discharge_tracking_snowy_owl(conn)
    model_file = _model_file(conn, tmp_path / "model.json")
    stored = _sources(conn, [], {"EBIRD_API_KEY": KEY})
    fetched = replace(stored, readings=lambda window: _fetched())

    forecasts = [
        run_model_forecast(
            model_file.circle,
            lambda _: model_file.model,
            EXAMPLE_CIRCLE,
            COUNT_DATE,
            NOW,
            None,
            sources,
        )
        for sources in (stored, fetched)
    ]

    assert forecasts[1] == forecasts[0]
    assert forecasts[1].added_inputs[0].value == pytest.approx(math.log10(3000))
    assert forecasts[1].sightings is not None
    # The Mallard was 13 km north of the center, outside the circle's boundary.
    assert forecasts[1].sightings.species == frozenset({"Snowy Owl"})


def test_a_forecast_from_the_model_file_needs_no_counts_in_the_database(
    conn: psycopg.Connection, requests: list[urllib.request.Request], tmp_path: Path
) -> None:
    model_file = _model_file(conn, tmp_path / "model.json")
    conn.execute("DELETE FROM public.cbc_circle WHERE circle_id = %s", (CIRCLE_ID,))

    forecast = run_model_forecast(
        model_file.circle,
        lambda _: model_file.model,
        EXAMPLE_CIRCLE,
        COUNT_DATE,
        NOW,
        None,
        _sources(conn, [], {}),
    )

    assert forecast.circle_name == "Example Lake"
    # 2019 to 2023: 40 plus 3, 4, 5, 6, 0.
    assert forecast.turnout.counters == 44
    assert forecast.worth_noting.last_count == PastTotal(2023, 1)


@pytest.mark.parametrize(
    ("expected", "used"),
    [
        pytest.param({}, 90.0, id="recent mean"),
        pytest.param({PARTY_HOURS: 120.0}, 120.0, id="settings"),
    ],
)
def test_expected_effort_replaces_the_recent_mean_the_model_keeps(
    conn: psycopg.Connection,
    requests: list[urllib.request.Request],
    tmp_path: Path,
    expected: dict[str, float],
    used: float,
) -> None:
    model_file = _model_file(conn, tmp_path / "model.json")
    hours = AddedCandidate(Candidate(PARTY_HOURS, "party hours"), 0, 0)
    model = replace(model_file.model, added=(hours,), recent_effort={PARTY_HOURS: 90.0})

    forecast = run_model_forecast(
        model_file.circle,
        lambda _: model,
        replace(EXAMPLE_CIRCLE, expected_effort=expected),
        COUNT_DATE,
        NOW,
        None,
        _sources(conn, [], {}),
    )

    assert [(a.candidate.name, a.value) for a in forecast.added_inputs] == [(PARTY_HOURS, used)]


def _pooled() -> PooledModel:
    """Snowy Owl's chance rises with the low, offset by -2 °F, and with log(participants);
    Mallard's typical number is 10."""
    terms = len(SHARED_TERMS)
    scale = ((math.log(40), 2015.0, 0.5), (0.1, 5.0, 0.3))
    owl = PooledSpecies(
        (0.1,) + (0.0,) * (terms - 1) + (1.0, 0.0, 0.0), 0.0, *scale, False, 0.5, {}
    )
    mallard = PooledSpecies((0.0,) * (terms + 3), math.log(11), *scale, False, 0.0, {})
    found_mallard = replace(mallard, intercept=math.log(21))
    return PooledModel(
        terms=SHARED_TERMS,
        term_mean=(0.0,) * terms,
        term_spread=(1.0,) * terms,
        open_share=0.0,
        offsets={"low_f": -2.0},
        effort={},
        chances=PooledFamily(100.0, {"Snowy Owl": owl}, {}, {}),
        numbers=PooledFamily(300.0, {"Mallard": mallard}, {"Mallard": -0.5}, {"Mallard": 0.5}),
        total=TotalCheck(10, -3.0, 4.0, 2.0, 2.5),
        ice={},
        when_found=PooledFamily(
            300.0, {"Mallard": found_mallard}, {"Mallard": -0.25}, {"Mallard": 0.25}
        ),
    )


def _model_forecast(conn: psycopg.Connection, circle: Circle, model: ForecastModel) -> Forecast:
    return run_model_forecast(
        circle, lambda _: model, EXAMPLE_CIRCLE, COUNT_DATE, NOW, None, _sources(conn, [], {})
    )


def test_a_model_file_with_the_pooled_fit_forecasts_its_species_from_it(
    conn: psycopg.Connection, requests: list[urllib.request.Request], tmp_path: Path
) -> None:
    model_file = _model_file(conn, tmp_path / "model.json")
    pooled = replace(model_file.model, pooled=_pooled())

    forecasts = [_model_forecast(conn, model_file.circle, m) for m in (model_file.model, pooled)]

    current, from_pooled = ({s.species: s for s in f.species} for f in forecasts)
    inputs = forecasts[1].pooled
    assert inputs is not None
    # A pooled fit with no ice estimate asks nothing of the reanalysis.
    assert inputs.water_ice == {}
    assert "mesonet.agron.iastate.edu" not in {r.host for r in requests}
    # The grid fixture gives 0 °C over the count hours and -10 °C only before them.
    assert inputs.weather["low_f"] == pytest.approx(32.0)
    # 44 counters: log(44 / 40) / 0.1 standard deviations above the mean.
    owl_chance = 1 / (1 + math.exp(-(0.1 * (32.0 - 2.0) + math.log(44 / 40) / 0.1)))
    assert from_pooled["Snowy Owl"].source is ChanceSource.POOLED
    assert from_pooled["Snowy Owl"].chance == pytest.approx(owl_chance)
    assert from_pooled["Snowy Owl"].chance_without_weather == current["Snowy Owl"].chance
    mallard = from_pooled["Mallard"].number
    assert mallard is not None and mallard.source is ChanceSource.POOLED
    assert mallard.typical == pytest.approx(10.0)
    assert mallard.low == pytest.approx(11 * math.exp(-0.5) - 1)
    # The number when found comes from the pooled found-only fit, fed the same weather.
    assert mallard.when_found is not None
    assert mallard.when_found.typical == pytest.approx(20.0)
    assert mallard.when_found.high == pytest.approx(21 * math.exp(0.25) - 1)
    assert from_pooled["Smew"] == current["Smew"]
    assert forecasts[1].total_check == TotalCheck(10, -3.0, 4.0, 2.0, 2.5)
    # Turnout asks the pooled fit too: 10 more counters, with the same weather.
    more = 1 / (1 + math.exp(-(0.1 * (32.0 - 2.0) + math.log(54 / 40) / 0.1)))
    assert forecasts[1].turnout.extra_species == pytest.approx(more - owl_chance)
    assert forecasts[0].pooled is None
    document = json.loads(json.dumps(to_json(forecasts[1])))
    assert document["pooled"]["strength"] == {"chances": 100.0, "numbers": 300.0}
    assert set(document["pooled"]["inputs"]) == set(WEATHER_TERMS)
    assert to_json(forecasts[0])["pooled"] is None
    # The owl's push from the low: the low at the region's mean of 0 takes away 0.1 * 30.
    owl_low = forecasts[1].weather_pushes["Snowy Owl"][0]
    assert owl_low.term == "low_f"
    assert owl_low.chance == pytest.approx(1 / (1 + math.exp(-math.log(44 / 40) / 0.1)))
    assert set(forecasts[1].weather_pushes) == {"Snowy Owl", "Mallard"}
    assert forecasts[0].weather_pushes == {}


def _keys(value: object) -> list[str]:
    """Every object key in a parsed JSON document."""
    if isinstance(value, dict):
        return [*value, *(k for item in value.values() for k in _keys(item))]
    if isinstance(value, list):
        return [k for item in value for k in _keys(item)]
    return []


def test_the_model_file_keeps_no_count_by_year_but_its_weather(
    conn: psycopg.Connection, tmp_path: Path
) -> None:
    path = tmp_path / "model.json"
    _model_file(conn, path)

    document = json.loads(path.read_text(encoding="utf-8"))

    # Every field name, so a new one fails here until it is checked for count records.
    assert set(_keys(document)) == {
        "Mallard",
        "Smew",
        "Snowy Owl",
        "USGS-05330000",
        "added",
        "adjusted_p_value",
        "audubon_accessed_on",
        "beta",
        "boundary",
        "candidate",
        "candidate_ranges",
        "center",
        "chances",
        "change",
        "circle",
        "coefficients",
        "count_sources",
        "count_year",
        "counters",
        "counts",
        "error_high",
        "error_low",
        "fill",
        "fits",
        "for_year",
        "format",
        "found",
        "found_other",
        "found_similar",
        "freeze",
        "freezing_degree_days",
        "frequencies",
        "group",
        "group_totals",
        "gulls",
        "helped",
        "high",
        "high_f",
        "history_average",
        "intercept",
        "is_weather_detail",
        "labels",
        "last_count",
        "last_count_year",
        "lat",
        "log10_discharge_cfs:USGS-05330000",
        "lon",
        "low",
        "low_f",
        "lowest_wind_chill_f",
        "mae",
        "mae_history",
        "mean",
        "mean_wind_mph",
        "measure",
        "median_ratio_other",
        "median_ratio_similar",
        "middle",
        "model",
        "modeled",
        "mou_statuses",
        "name",
        "numbers",
        "other_compared",
        "other_counts",
        "p_value",
        "passes",
        "past",
        "past_average",
        "past_counts",
        "past_discharges",
        "past_high",
        "past_low",
        "pooled",
        "precip_in",
        "recent",
        "recent_effort",
        "record",
        "results",
        "results_source",
        "scale",
        "selection",
        "share_beaten",
        "shuffled_median",
        "shuffles",
        "similar_compared",
        "similar_counts",
        "similar_high",
        "similar_low",
        "snow_depth_in",
        "species",
        "spread",
        "total_check",
        "totals",
        "use_weather",
        "waterfowl",
        "weather",
        "when_found",
        "wind_alone_mph",
        "with_candidates",
        "without_weather",
        "year",
        "years",
        "years_found",
    }
    weather = document["model"]["past"]["weather"]
    assert [w["count_year"] for w in weather] == list(range(2010, 2024))
    assert set(weather[0]) == {
        "count_year",
        "low_f",
        "high_f",
        "mean_wind_mph",
        "precip_in",
        "snow_depth_in",
        "freezing_degree_days",
    }
    assert document["model"]["found"]["years_found"] == {"Mallard": 14, "Smew": 2, "Snowy Owl": 7}


def _ice_reads_the_weeks_before_the_last_two() -> IceEstimate:
    """Still water's level is the freezing degree-days from 15 to 28 days before the count,
    which the reanalysis alone gives."""
    weights = dict.fromkeys(ICE_INPUTS, 0.0) | {
        "freezing_degree_days_28": 1.0,
        "freezing_degree_days_14": -1.0,
    }
    ones = (1.0,) * len(ICE_INPUTS)
    model = IceModel(
        IceForm.LINEAR, (0.0,) * len(ICE_INPUTS), ones, (tuple(weights.values()),), (0.0,), ()
    )
    return IceEstimate(model, 1.0, None)


def test_the_water_ice_estimate_feeds_the_pooled_fit_and_shows_in_the_inputs(
    conn: psycopg.Connection, requests: list[urllib.request.Request], tmp_path: Path
) -> None:
    model_file = _model_file(conn, tmp_path / "model.json")
    still = SHARED_TERMS.index("still_water_frozen")
    pooled = _pooled()
    owl = pooled.chances.species["Snowy Owl"]
    coefficients = list(owl.coefficients)
    coefficients[still] = 0.5
    pooled = replace(
        pooled,
        chances=replace(
            pooled.chances,
            species={"Snowy Owl": replace(owl, coefficients=tuple(coefficients))},
        ),
        ice={"still_water_frozen": _ice_reads_the_weeks_before_the_last_two()},
    )

    forecast = _model_forecast(conn, model_file.circle, replace(model_file.model, pooled=pooled))

    inputs = forecast.pooled
    assert inputs is not None
    # One day at a mean of 30 °F, 25 days before the count.
    assert inputs.water_ice == {"still_water_frozen": pytest.approx(2.0)}
    owl_chance = 1 / (1 + math.exp(-(0.1 * 30.0 + math.log(44 / 40) / 0.1 + 0.5 * 2.0)))
    assert {s.species: s for s in forecast.species}["Snowy Owl"].chance == pytest.approx(owl_chance)
    assert ("Still water", "partly frozen (2.0 of 3)") in [r[:2] for r in input_rows(forecast)]


def test_a_failed_reanalysis_request_leaves_water_ice_at_the_mean(
    conn: psycopg.Connection, requests: list[urllib.request.Request], tmp_path: Path
) -> None:
    model_file = _model_file(conn, tmp_path / "model.json")
    pooled = replace(
        _pooled(), ice={"still_water_frozen": _ice_reads_the_weeks_before_the_last_two()}
    )

    def cut_off(url: str) -> bytes:
        raise http.client.IncompleteRead(b"{")

    forecast = run_model_forecast(
        model_file.circle,
        lambda _: replace(model_file.model, pooled=pooled),
        EXAMPLE_CIRCLE,
        COUNT_DATE,
        NOW,
        None,
        replace(_sources(conn, [], {}), iemre=cut_off),
    )

    # The observed and forecast hours reach back only 14 days, short of the 28 it needs.
    assert forecast.pooled is not None
    assert forecast.pooled.water_ice == {}
    assert ("Still water", "the region's average") in [r[:2] for r in input_rows(forecast)]
