import json
import urllib.request
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import psycopg
import pytest
from test_forecast_database import RESPONSES, FakeResponse
from test_model_file import CIRCLE

from cbc_forecast import cli
from cbc_forecast.circle import AudubonResults, load_circle_settings
from cbc_forecast.example import (
    MODEL_URL,
    ExampleCountPastError,
    count_date_to_try,
    example_count_date,
    example_model,
    example_settings,
    user_cache_dir,
)
from cbc_forecast.forecast.build import CountRecords, fit_models, store_models
from cbc_forecast.forecast.model_file import ForecastModel, ModelFile, write_model_file
from cbc_forecast.model.data import CountYear, Inputs
from cbc_forecast.model.report import load_species_groups

NOW = datetime(2026, 12, 14, 18, tzinfo=UTC)
COUNT_DATE = date(2026, 12, 19)
REPOSITORY = Path(__file__).parent.parent


def test_the_example_settings_name_bloomingtons_sources_and_no_download() -> None:
    example = example_settings()
    repository = load_circle_settings(REPOSITORY / "circles" / "bloomington.toml")

    assert replace(example, results=repository.results) == repository
    assert isinstance(example.results, AudubonResults)
    assert example.results.code == "MNBL"
    assert example.results.supplements == ()


def test_try_takes_the_given_date_else_the_example_count_until_it_is_past() -> None:
    planned = example_count_date()

    assert count_date_to_try(date(2027, 1, 2), planned + timedelta(days=30)) == date(2027, 1, 2)
    assert count_date_to_try(None, planned) == planned
    with pytest.raises(ExampleCountPastError, match=f"count was on {planned}; pass --date"):
        count_date_to_try(None, planned + timedelta(days=1))


def test_the_user_cache_dir_follows_xdg_cache_home(tmp_path: Path) -> None:
    assert user_cache_dir({"XDG_CACHE_HOME": str(tmp_path)}) == tmp_path / "cbc-forecast"
    assert user_cache_dir({}) == Path.home() / ".cache" / "cbc-forecast"


class Downloads:
    def __init__(self, body: bytes) -> None:
        self.body = body
        self.urls: list[str] = []

    def __call__(self, url: str) -> bytes:
        self.urls.append(url)
        return self.body


def test_the_example_model_is_downloaded_once_a_day(tmp_path: Path) -> None:
    downloads = Downloads(b'{"format": 6}')

    path = example_model(downloads, tmp_path, datetime.now(UTC))
    again = example_model(downloads, tmp_path, datetime.now(UTC) + timedelta(hours=23))
    downloads.body = b'{"format": 7}'
    later = example_model(downloads, tmp_path, datetime.now(UTC) + timedelta(hours=25))

    assert path == again == later == tmp_path / "bloomington-model.json"
    assert downloads.urls == [MODEL_URL, MODEL_URL]
    assert later.read_bytes() == b'{"format": 7}'
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bloomington-model.json"]


def _iem_hourly(url: str) -> bytes:
    """20 °F and 5 kt at MSP every hour from the window's start until NOW; none at FCM."""
    header = "station,valid,tmpf,sknt,drct,gust,wxcodes,skyc1,skyc2,skyc3,skyc4\n"
    if "station=MSP" not in url:
        return header.encode()
    start = datetime(2026, 12, 5, 6, tzinfo=UTC)
    hours = int((NOW - start) / timedelta(hours=1))
    rows = (
        f"MSP,{start + timedelta(hours=h):%Y-%m-%d %H:%M},20.00,5.00,M,M,M,M,M,M,M\n"
        for h in range(hours)
    )
    return (header + "".join(rows)).encode()


def _iem_daily(url: str) -> bytes:
    header = "station,station_name,day,doy,snowd,precip\n"
    if "MNTMSP" not in url:
        return header.encode()
    return (header + "MNTMSP,Minneapolis-St Paul Area,2026/12/13,347,3.0,0.0\n").encode()


@pytest.fixture
def web(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[str]:
    """Serves the made-up NWS forecast and IEM readings, refuses USGS and DNR, and records
    each URL asked for."""
    asked: list[str] = []

    def urlopen(request: urllib.request.Request, timeout: float) -> FakeResponse:
        url = request.full_url
        asked.append(url)
        if url in RESPONSES:
            return FakeResponse(RESPONSES[url].read_bytes())
        if "mesonet.agron.iastate.edu" in url:
            return FakeResponse(_iem_hourly(url) if "asos.py" in url else _iem_daily(url))
        raise OSError(f"no answer from {url}")

    def no_database(*args: object, **kwargs: object) -> None:
        raise AssertionError("try connected to a database")

    class Now(datetime):
        @classmethod
        def now(cls, tz: object = None) -> Now:
            return cls.fromtimestamp(NOW.timestamp(), UTC)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(psycopg, "connect", no_database)
    monkeypatch.setattr(cli, "datetime", Now)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.delenv("EBIRD_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    return asked


def _counts() -> list[CountYear]:
    """Mallard every year, Snowy Owl in even years, and Smew twice, 2010 to 2023, with each
    count's weather a few degrees off the year before."""
    return [
        CountYear(
            year,
            frozenset(
                {"Mallard"}
                | ({"Snowy Owl"} if year % 2 == 0 else set())
                | ({"Smew"} if year in (2012, 2019) else set())
            ),
            Inputs(
                5.0 + (year % 5) * 6,
                15.0 + (year % 5) * 6,
                5.0,
                0.0,
                year % 4,
                100.0,
                40 + year % 7,
                year,
            ),
            numbers={"Mallard": 1},
        )
        for year in range(2010, 2024)
    ]


@pytest.fixture(scope="module")
def model() -> ForecastModel:
    """A model fitted to made-up counts, for the counts after the latest, 2023."""
    counts = _counts()
    groups = load_species_groups()
    records = CountRecords(2023, {c.year: c.found for c in counts}, 44, {}, {}, {})
    return store_models(fit_models(counts, (), groups), counts, groups, records, 2024)


def _model(tmp_path: Path, model: ForecastModel, format: int | None = None) -> Path:
    path = tmp_path / "model.json"
    circle = replace(CIRCLE, name="Bloomington", lat=44.8127, lon=-93.2199)
    write_model_file(path, ModelFile("audubon:MNBL", circle, model))
    if format is not None:
        document = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps(document | {"format": format}), encoding="utf-8")
    return path


def test_try_forecasts_the_example_from_its_model_file_with_no_database(
    web: list[str], tmp_path: Path, model: ForecastModel, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO")

    assert cli.main(["try", "--model", str(_model(tmp_path, model)), "--no-open"]) == 0

    page = (tmp_path / "cache" / "cbc-forecast" / "forecasts" / f"{COUNT_DATE}.html").read_text(
        encoding="utf-8"
    )
    assert "Bloomington is CBC Forecast's example circle" in page
    assert "National Audubon Society" in page
    assert '"seen this week" flags are off' in caplog.text
    assert "example circle Bloomington, MN: expected species total" in caplog.text
    assert not any("raw.githubusercontent.com" in url for url in web)
    assert any("waterdata.usgs.gov" in url for url in web)
    assert "river readings not downloaded" in caplog.text
    assert "lake ice not downloaded" in caplog.text
    assert not list(tmp_path.glob("forecasts"))


def test_try_refuses_a_model_format_it_cannot_read_and_says_to_update(
    web: list[str], tmp_path: Path, model: ForecastModel
) -> None:
    with pytest.raises(SystemExit, match="is model format 99.*update it and run again: uvx"):
        cli.main(["try", "--model", str(_model(tmp_path, model, format=99)), "--no-open"])

    assert web == []


def test_try_refuses_a_date_before_today(
    web: list[str], tmp_path: Path, model: ForecastModel
) -> None:
    with pytest.raises(SystemExit, match="before"):
        cli.main(
            ["try", "--model", str(_model(tmp_path, model)), "--date", "2026-12-01", "--no-open"]
        )
