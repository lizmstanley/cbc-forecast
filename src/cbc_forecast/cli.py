import argparse
import http.client
import json
import logging
import math
import os
import time
import webbrowser
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

import psycopg

from cbc_forecast.airport_weather.iem import IemFormatError, Window
from cbc_forecast.airport_weather.load import (
    count_dates,
    fetch_window,
    is_settled,
    store_windows,
)
from cbc_forecast.cbc_results.audubon import (
    AudubonFileError,
    AudubonResultsError,
    read_audubon_files,
)
from cbc_forecast.cbc_results.download import (
    AudubonDownloadError,
    CircleDownload,
    RegionCircle,
    RegionRead,
    read_circle_place,
    read_download,
    read_region,
    read_report_files,
    received_on,
)
from cbc_forecast.cbc_results.load import (
    AudubonCircle,
    CircleResults,
    ResultsSource,
    fetch_circle_results,
    store_circle,
    stored_audubon_circle_id,
)
from cbc_forecast.cbc_results.names import NAMES_FILE, load_current_names
from cbc_forecast.cbc_results.supplement import (
    SupplementConflictError,
    SupplementYearError,
    fetch_mou_supplement,
    with_supplements,
)
from cbc_forecast.circle import (
    AUDUBON_CODE,
    CIRCLES_DIR,
    DEFAULT_CIRCLE,
    AudubonResults,
    CircleNameError,
    CircleSettings,
    CircleSettingsError,
    MouResults,
    ReportFiles,
    circle_settings_path,
    load_circle_settings,
)
from cbc_forecast.circle_setup.find import NoDailyRecordError, NoHourlyStationError, find_sources
from cbc_forecast.circle_setup.settings_file import settings_text
from cbc_forecast.count_weather.codes import load_weather_codes
from cbc_forecast.count_weather.load import load_circle_weather
from cbc_forecast.count_weather.page import parse_weather_summary, weather_summary_url
from cbc_forecast.database_service import COMPOSE_ARGUMENTS, DockerMissingError, run_compose
from cbc_forecast.db import database_url, migrate
from cbc_forecast.effort import EFFORT_MEASURES
from cbc_forecast.env_file import ENV_FILE, EnvFileError, with_env_file
from cbc_forecast.example import (
    ExampleCountPastError,
    count_date_to_try,
    example_model,
    example_settings,
    user_cache_dir,
)
from cbc_forecast.fetch import CachedFetcher, Fetcher, PoliteDownloader, retrying
from cbc_forecast.fit_inputs import fit_inputs, stored_fit_inputs, write_fit_inputs
from cbc_forecast.forecast.build import fit_models, store_models
from cbc_forecast.forecast.candidate_report import write_candidate_results
from cbc_forecast.forecast.count_day import (
    CountDatePastError,
    ForecastGapError,
    MissingHoursError,
    TooFarAheadError,
    count_year,
)
from cbc_forecast.forecast.data import (
    CenterNotLoadedError,
    NoAudubonDateError,
    NoCountsLoadedError,
    NoMouStatusesError,
    NoParticipantsError,
    NoSnowDepthError,
    last_count_year,
    load_circle,
)
from cbc_forecast.forecast.detail_report import write_weather_detail_results
from cbc_forecast.forecast.ebird import KEY_VARIABLE, keyed_downloader
from cbc_forecast.forecast.fetched import BoundaryFormatError, fetch_readings
from cbc_forecast.forecast.files import write_forecast
from cbc_forecast.forecast.freeze_report import write_regional_freeze
from cbc_forecast.forecast.model_file import (
    READABLE_FORMATS,
    ModelCircleError,
    ModelFile,
    ModelFileError,
    ModelFormatError,
    ModelYearError,
    read_model_file,
    results_key,
    write_model_file,
)
from cbc_forecast.forecast.number_report import write_number_results
from cbc_forecast.forecast.nws import local_day
from cbc_forecast.forecast.readings import DatabaseReadings, Readings
from cbc_forecast.forecast.report import Forecast
from cbc_forecast.forecast.run import (
    Sources,
    load_count_records,
    run_forecast,
    run_model_forecast,
)
from cbc_forecast.lake_ice.dnr import DnrFormatError, NoIceInError
from cbc_forecast.lake_ice.load import (
    fetch_lake_ice,
    store_lake_ice,
    stored_ice_in_records,
)
from cbc_forecast.land_cover.chart import group_shares, write_chart
from cbc_forecast.land_cover.load import (
    circle_name,
    fetch_class_shares,
    mrlc_fetcher,
    projected_centers,
    projected_circle,
    store_center,
    store_land_cover,
    stored_class_shares,
)
from cbc_forecast.land_cover.mrlc import CoverageFormatError, WcsExceptionError
from cbc_forecast.land_cover.raster import RasterFormatError
from cbc_forecast.model.candidates import circle_candidates
from cbc_forecast.model.data import (
    load_counts,
    load_found_species,
    load_freeze_by_dnr_lake_ice,
    load_freeze_by_lake_ice,
    load_numbers_seen,
)
from cbc_forecast.model.report import load_species_groups, write_results
from cbc_forecast.model.species_tests import species_tests
from cbc_forecast.model.weather_detail import WEATHER_DETAILS
from cbc_forecast.north_snow import load as north_snow
from cbc_forecast.pooled.compare import (
    MismatchedCircleError,
    MismatchedSpeciesError,
    MismatchedYearsError,
    PooledFileError,
    compare_files,
    report_lines,
)
from cbc_forecast.pooled.findings import FINDINGS_FILE, FindingsError, write_species_findings
from cbc_forecast.pooled.forecast_model import (
    build_pooled_model,
    recent_histories,
    scores,
    ships,
)
from cbc_forecast.pooled.ice import check_ice, final_ice_estimate, ice_rows
from cbc_forecast.pooled.iemre import IemreFormatError, region_before_count
from cbc_forecast.pooled.open_country import OpenCountry, region_open_country
from cbc_forecast.pooled.past_weather import load_lakes_frozen, load_past_stand_ins
from cbc_forecast.pooled.report import write_pooled_results
from cbc_forecast.pooled.stand_in_checks import (
    check_stand_ins,
    effort_hours,
    held_out_stand_ins,
    own_ice_weather,
    recorded_weather,
    with_ice,
)
from cbc_forecast.pooled.stand_ins import ICE_TERMS, offsets, recent_effort
from cbc_forecast.pooled.table import ADDED_WEATHER, pooled_terms, region_table
from cbc_forecast.pooled.validate import (
    chance_species,
    circle_rows,
    number_species,
    pooled_validation,
)
from cbc_forecast.rivers.load import fetch_window as fetch_river_window
from cbc_forecast.rivers.load import store_windows as store_river_windows
from cbc_forecast.rivers.usgs import UsgsFormatError, cache_file_name, is_final

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = Path(".cache/moumn")
DEFAULT_WEATHER_CACHE_DIR = Path(".cache/iem")
DEFAULT_LAND_COVER_CACHE_DIR = Path(".cache/mrlc")
DEFAULT_LAKE_ICE_CACHE_DIR = Path(".cache/dnr")
DEFAULT_RIVER_CACHE_DIR = Path(".cache/usgs")
DEFAULT_IEMRE_CACHE_DIR = Path(".cache/iemre")
DEFAULT_OUTPUT_DIR = Path("output")
DEFAULT_RESULTS_DIR = Path("results")
DEFAULT_FORECAST_DIR = Path("forecasts")
DEFAULT_MODEL_DIR = Path("models")
IEM_REQUEST_INTERVAL_S = 2.0
FORECAST_ATTEMPTS = 3
FORECAST_RETRY_WAIT_S = 10.0
TRY_COMMAND = "uvx --from git+https://github.com/lizmstanley/cbc-forecast cbc-forecast try"
FORECAST_ERRORS = (
    CenterNotLoadedError,
    CountDatePastError,
    ForecastGapError,
    MissingHoursError,
    ModelCircleError,
    ModelFileError,
    ModelYearError,
    NoAudubonDateError,
    NoCountsLoadedError,
    NoMouStatusesError,
    NoParticipantsError,
    NoSnowDepthError,
    TooFarAheadError,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # tifffile warns on every MRLC GeoTIFF that its no-data tag is "250.0", not an integer.
    logging.getLogger("tifffile").setLevel(logging.ERROR)
    if args.command == "db":
        return _database(args.action)
    if args.command == "init":
        _init(args.code, args.data, args.force)
        return 0
    if args.command == "run":
        _run(args)
        return 0
    if args.command == "try":
        _try(args)
        return 0
    if args.command == "compare-pooled":
        _compare_pooled(args.base, args.run)
        return 0
    if args.command == "species-findings":
        _species_findings(args.results, args.out)
        return 0
    settings = _circle_settings(args.circle)
    if args.command == "load-weather":
        _load_weather(settings.results, args.cache_dir)
    elif args.command == "load-airport-weather":
        _load_airport_weather(settings, args.date, args.cache_dir)
    elif args.command == "load-north-snow":
        _load_north_snow(settings, args.date, args.cache_dir)
    elif args.command == "load-lake-ice":
        _load_lake_ice(settings, args.cache_dir)
    elif args.command == "load-rivers":
        _load_rivers(settings, args.date, args.cache_dir)
    elif args.command == "load-land-cover":
        _load_land_cover(settings, args.cache_dir)
    elif args.command == "chart-land-cover":
        _chart_land_cover(settings.results, args.output_dir)
    elif args.command == "fit-model":
        _fit_model(settings, args.out, args.model or DEFAULT_MODEL_DIR / f"{args.circle.stem}.json")
    elif args.command == "forecast":
        _forecast(settings, args)
    elif args.command == "pooled-fit":
        _pooled_fit(
            settings,
            args.download,
            args.region,
            args.north_of,
            args.out,
            args.model,
            args.cache_dir,
            args.add_weather,
            args.land_cover_cache_dir if args.open_country_snow else None,
        )
    elif isinstance(settings.results, AudubonResults) and settings.results.download is not None:
        _load_audubon_download(settings.results, settings.results.download, args.cache_dir)
    elif isinstance(settings.results, AudubonResults):
        _load_audubon(settings.results)
    else:
        _load_cbc(settings.results.circle_id, args.cache_dir)
    return 0


def _database(action: str) -> int:
    try:
        return run_compose(action)
    except DockerMissingError as err:
        raise SystemExit(str(err)) from err


def _circle_settings(path: Path) -> CircleSettings:
    try:
        return load_circle_settings(path)
    except CircleSettingsError as err:
        raise SystemExit(str(err)) from err


def _circle_id(conn: psycopg.Connection, results: MouResults | AudubonResults) -> int:
    """An Audubon circle's id is the one load-cbc gave it, so it must be loaded first."""
    if isinstance(results, MouResults):
        return results.circle_id
    circle_id = stored_audubon_circle_id(conn, results.code)
    if circle_id is None:
        raise SystemExit(f"Audubon circle {results.code} is not loaded; run load-cbc first")
    return circle_id


def _circle_path(name: str) -> Path:
    try:
        return circle_settings_path(name)
    except CircleNameError as err:
        raise argparse.ArgumentTypeError(str(err)) from err


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cbc-forecast")
    commands = parser.add_subparsers(dest="command", required=True)
    circle_option = argparse.ArgumentParser(add_help=False)
    circle_option.add_argument(
        "--circle",
        type=_circle_path,
        default=DEFAULT_CIRCLE,
        help=f"the circle's settings, {CIRCLES_DIR}/<name>.toml (default {DEFAULT_CIRCLE})",
    )
    cache_option = argparse.ArgumentParser(add_help=False)
    cache_option.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help=f"where fetched pages are kept (default {DEFAULT_CACHE_DIR})",
    )
    circle_and_cache_options = argparse.ArgumentParser(
        add_help=False, parents=[circle_option, cache_option]
    )
    database = commands.add_parser("db", help="start or stop the local PostGIS database in Docker")
    database.add_argument(
        "action",
        choices=COMPOSE_ARGUMENTS,
        help="up starts it and waits until it is ready; down stops it and keeps its data",
    )
    init = commands.add_parser(
        "init",
        help="write a circle's settings file from your Audubon CBC download and nearby public"
        " sources",
    )
    init.add_argument("code", type=_audubon_code, help="the circle's code in Audubon's data")
    init.add_argument(
        "--data",
        type=Path,
        required=True,
        help="your Audubon CBC download: the zip as Audubon sent it, or its unzipped folder",
    )
    init.add_argument(
        "--force", action="store_true", help="replace the circle's settings file if it exists"
    )
    count_options = argparse.ArgumentParser(add_help=False)
    count_options.add_argument(
        "--date", type=date.fromisoformat, required=True, help="the count date, YYYY-MM-DD"
    )
    count_options.add_argument(
        "--participants",
        type=_positive_int,
        help="expected participants (default: the mean of the last 5 counts)",
    )
    count_options.add_argument(
        "--effort",
        type=_expected_effort,
        action="append",
        default=[],
        metavar="MEASURE=VALUE",
        help="this year's expected effort, repeatable, one of "
        f"{', '.join(EFFORT_MEASURES)} (default: the circle's [expected_effort], else the mean"
        " of the last 5 counts with a value)",
    )
    run = commands.add_parser(
        "run",
        parents=[count_options],
        help="forecast a count from your Audubon CBC download in one step: write the circle's"
        " settings if it has none, start the database, load, fit, forecast, and open the page",
    )
    run.add_argument("code", type=_audubon_code, help="the circle's code in Audubon's data")
    run.add_argument(
        "--data",
        type=Path,
        required=True,
        help="your Audubon CBC download: the zip as Audubon sent it, or its unzipped folder",
    )
    run.add_argument(
        "--with-land-cover",
        action="store_true",
        help="also load land cover, which the write-up uses and the forecast does not",
    )
    run.add_argument(
        "--no-open",
        action="store_true",
        help="write the HTML page without opening it in the default browser",
    )
    commands.add_parser(
        "load-cbc",
        parents=[circle_and_cache_options],
        help="load a count circle's CBC results into the database, from the MOU's published"
        " results or your own Audubon CBC download or data files, as the circle's settings say",
    )
    commands.add_parser(
        "load-weather",
        parents=[circle_and_cache_options],
        help="load the weather counters recorded on each count day; run load-cbc first",
    )
    iem_options = argparse.ArgumentParser(add_help=False, parents=[circle_option])
    iem_options.add_argument(
        "--date",
        type=date.fromisoformat,
        help="load this date (YYYY-MM-DD) instead of every count date, such as an upcoming count",
    )
    iem_options.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_WEATHER_CACHE_DIR,
        help=f"where fetched downloads are kept (default {DEFAULT_WEATHER_CACHE_DIR})",
    )
    commands.add_parser(
        "load-airport-weather",
        parents=[iem_options],
        help="load airport weather for each count date and the 14 days before it",
    )
    commands.add_parser(
        "load-north-snow",
        parents=[iem_options],
        help="load snow depth at the circle's north_snow stations for each count date and the"
        " 14 days before it",
    )
    load_lake_ice = commands.add_parser(
        "load-lake-ice",
        parents=[circle_option],
        help="load the Minnesota DNR's ice-in and ice-out dates for lakes near the circle"
        " and across its region",
    )
    load_lake_ice.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_LAKE_ICE_CACHE_DIR,
        help=f"where downloads are saved (default {DEFAULT_LAKE_ICE_CACHE_DIR})",
    )
    load_rivers = commands.add_parser(
        "load-rivers",
        parents=[circle_option],
        help="load USGS river discharge and water temperature at the circle's gauges for each"
        " count date and the 14 days before it",
    )
    load_rivers.add_argument(
        "--date",
        type=date.fromisoformat,
        help="load this date (YYYY-MM-DD) instead of every count date, such as an upcoming count",
    )
    load_rivers.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_RIVER_CACHE_DIR,
        help=f"where approved downloads are kept (default {DEFAULT_RIVER_CACHE_DIR})",
    )
    load_land_cover = commands.add_parser(
        "load-land-cover",
        parents=[circle_option],
        help="store a count circle's boundary and each year's land cover shares; run load-cbc"
        " first",
    )
    load_land_cover.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_LAND_COVER_CACHE_DIR,
        help=f"where fetched rasters are kept (default {DEFAULT_LAND_COVER_CACHE_DIR})",
    )
    chart_land_cover = commands.add_parser(
        "chart-land-cover",
        parents=[circle_option],
        help="chart a circle's stored land cover shares over time",
    )
    chart_land_cover.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"where the chart is written (default {DEFAULT_OUTPUT_DIR})",
    )
    fit_model = commands.add_parser(
        "fit-model",
        parents=[circle_option],
        help="fit and validate the per-species weather model and write its results",
    )
    fit_model.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=f"where results and figures are written (default {DEFAULT_RESULTS_DIR})",
    )
    fit_model.add_argument(
        "--model",
        type=Path,
        help=f"where the model file is written (default {DEFAULT_MODEL_DIR}/<circle>.json)",
    )
    pooled_fit = commands.add_parser(
        "pooled-fit",
        parents=[circle_option],
        help="learn weather and effort effects from every circle in the regions, from the"
        " Audubon download alone, and score the circle's held-out counts against its own fit",
    )
    pooled_fit.add_argument(
        "--region",
        action="append",
        required=True,
        help="a subnational code whose circles the regional fit learns from, such as US-MN;"
        " give it once per region",
    )
    pooled_fit.add_argument(
        "--north-of",
        type=_latitude,
        action=_NorthOfRegion,
        default={},
        metavar="DEGREES",
        help="keep only the circles of the --region just before it whose center lies north of"
        " this latitude, such as --region US-IL --north-of 40.7",
    )
    pooled_fit.add_argument(
        "--download",
        type=Path,
        help="the Audubon download, a zip or its unzipped folder (default: the circle's"
        " [audubon_download] path)",
    )
    pooled_fit.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=f"where pooled_fit.json is written (default {DEFAULT_RESULTS_DIR})",
    )
    pooled_fit.add_argument(
        "--model",
        type=Path,
        help="the model file fit-model wrote; the pooled fit is added to it when it beats the"
        " version without weather fed forecast weather",
    )
    pooled_fit.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_IEMRE_CACHE_DIR,
        help="where the daily temperatures before each count are kept"
        f" (default {DEFAULT_IEMRE_CACHE_DIR})",
    )
    pooled_fit.add_argument(
        "--add-weather",
        action="append",
        choices=sorted(ADDED_WEATHER),
        default=[],
        help="a weather input to add to the fit: cloud cover, wind direction as its north and"
        " east parts, or the weakest wind; give it once per input",
    )
    pooled_fit.add_argument(
        "--open-country-snow",
        action="store_true",
        help="test letting the snow depth effect differ with each circle's share of cropland,"
        " pasture, and grassland, from Annual NLCD land cover; not with --model",
    )
    pooled_fit.add_argument(
        "--land-cover-cache-dir",
        type=Path,
        default=DEFAULT_LAND_COVER_CACHE_DIR,
        help=f"where fetched land cover rasters are kept (default {DEFAULT_LAND_COVER_CACHE_DIR})",
    )
    compare_pooled = commands.add_parser(
        "compare-pooled",
        help="compare two pooled_fit.json files year by year on the pooled fit fed forecast"
        " stand-ins, with a bootstrap range over the held-out years",
    )
    compare_pooled.add_argument("base", type=Path, help="the pooled_fit.json to compare against")
    compare_pooled.add_argument("run", type=Path, help="the pooled_fit.json to compare")
    findings = commands.add_parser(
        "species-findings",
        help="list every clear per-species weather effect from each pooled_fit*.json run",
    )
    findings.add_argument(
        "--results",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=f"the folder holding the pooled_fit*.json files (default {DEFAULT_RESULTS_DIR})",
    )
    findings.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_RESULTS_DIR / FINDINGS_FILE,
        help=f"the file written (default {DEFAULT_RESULTS_DIR / FINDINGS_FILE})",
    )
    forecast = commands.add_parser(
        "forecast",
        parents=[circle_option, count_options],
        help="forecast what an upcoming count will find, from the weather forecast for count day",
    )
    forecast.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_FORECAST_DIR,
        help=f"where the JSON, markdown, and HTML files are written"
        f" (default {DEFAULT_FORECAST_DIR})",
    )
    forecast.add_argument(
        "--open",
        action="store_true",
        help="open the HTML page in the default browser after writing it",
    )
    forecast.add_argument(
        "--model",
        type=Path,
        help="forecast from this model file, which fit-model writes, instead of fitting to the"
        " counts in the database",
    )
    forecast.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_WEATHER_CACHE_DIR,
        help=f"where airport weather downloads are kept (default {DEFAULT_WEATHER_CACHE_DIR})",
    )
    try_example = commands.add_parser(
        "try",
        help="forecast the example circle, Bloomington, MN, from its published model file and"
        " today's public weather: no Audubon data, database, or Docker needed",
    )
    try_example.add_argument(
        "--date",
        type=date.fromisoformat,
        help="the count date, YYYY-MM-DD, within about the next two weeks (default: Bloomington's"
        " next count)",
    )
    try_example.add_argument(
        "--participants",
        type=_positive_int,
        help="expected participants (default: the mean of the last 5 counts)",
    )
    try_example.add_argument(
        "--model",
        type=Path,
        help="forecast from this copy of Bloomington's model file instead of downloading it",
    )
    try_example.add_argument(
        "--no-open",
        action="store_true",
        help="write the HTML page without opening it in the default browser",
    )
    return parser


def _load_cbc(circle_id: int, cache_dir: Path) -> None:
    fetcher = CachedFetcher(cache_dir, PoliteDownloader())
    results = fetch_circle_results(fetcher, circle_id, load_current_names(), load_weather_codes())
    with psycopg.connect(database_url()) as conn:
        migrate(conn)
        store_circle(conn, results)
    _log_loaded(results)
    if results.approximate_participants:
        logger.warning(
            "participants approximate for %s: the weather summary lists placeholder or"
            " differing entries, or the count does not divide evenly",
            ", ".join(str(year) for year in sorted(results.approximate_participants)),
        )
    _log_unmapped(results)


def _load_audubon(source: AudubonResults) -> None:
    try:
        results = read_audubon_files(source.files, load_current_names())
    except (AudubonFileError, AudubonResultsError, OSError) as err:
        raise SystemExit(f"load-cbc: {err}") from err
    code = results.circle.code if isinstance(results.circle, AudubonCircle) else None
    if code != source.code:
        raise SystemExit(
            f"load-cbc: the Audubon files are for circle {code}, but the settings name"
            f" {source.code}"
        )
    with psycopg.connect(database_url()) as conn:
        migrate(conn)
        circle_id = store_circle(conn, results)
    _log_loaded(results)
    logger.info("stored as circle %d", circle_id)
    _log_unmapped(results)


def _load_audubon_download(source: AudubonResults, download: Path, cache_dir: Path) -> None:
    names = load_current_names()
    fetcher = CachedFetcher(cache_dir, PoliteDownloader())
    try:
        alone = read_download(download, source.code, names, _accessed_on(source, download))
        supplements = [_read_supplement(s, source.code, names, fetcher) for s in source.supplements]
        circle = with_supplements(alone, supplements)
    except (
        AudubonDownloadError,
        AudubonFileError,
        AudubonResultsError,
        SupplementConflictError,
        SupplementYearError,
        OSError,
    ) as err:
        raise SystemExit(f"load-cbc: {err}") from err
    with psycopg.connect(database_url()) as conn:
        migrate(conn)
        with conn.transaction():
            circle_id = store_circle(conn, circle.results)
            weather = load_circle_weather(conn, circle_id, circle.weather)
    _log_loaded(circle.results)
    logger.info("stored as circle %d, with weather for %d count days", circle_id, len(weather))
    _log_supplemented(circle.results)
    _warn_unused(supplements, alone, cache_dir)
    _log_unmapped(circle.results)


def _citation_date(source: AudubonResults, download: Path) -> date | None:
    """The day the compiler received the download: the settings' `accessed_on`, else a zip's
    own file date; None for a folder without the setting.

    @raises OSError: the download cannot be read.
    """
    return source.accessed_on if source.accessed_on is not None else received_on(download)


def _accessed_on(source: AudubonResults, download: Path) -> date:
    """`_citation_date`, logging where it came from.

    @raises OSError: the download cannot be read.
    """
    accessed_on = _citation_date(source, download)
    if accessed_on is None:
        raise SystemExit(
            f"load-cbc: {download} is a folder, whose reports keep the date Audubon wrote them;"
            " set accessed_on in [audubon_download] to the day you received the download,"
            " such as accessed_on = 2026-12-09"
        )
    if source.accessed_on is not None:
        logger.info("the Audubon citation date is accessed_on in [audubon_download]")
    else:
        logger.info(
            "the Audubon citation date is the zip's file date; if you received the download"
            " another day, set accessed_on in [audubon_download]"
        )
    return accessed_on


def _read_supplement(
    supplement: MouResults | ReportFiles, code: str, names: Mapping[str, str], fetcher: Fetcher
) -> CircleDownload:
    if isinstance(supplement, ReportFiles):
        return read_report_files(supplement.path, code, names)
    return fetch_mou_supplement(fetcher, supplement.circle_id, names, load_weather_codes())


def _warn_unused(
    supplements: Sequence[CircleDownload],
    download: CircleDownload,
    cache_dir: Path,
) -> None:
    last = max(c.count_number for c in download.results.counts)
    for index, supplement in enumerate(supplements):
        if all(c.count_number <= last for c in supplement.results.counts):
            logger.warning(
                "supplement %d has no count after the download's last, %d; for the"
                " MOU, delete %s to fetch a new count year",
                index + 1,
                last,
                cache_dir,
            )


def _log_supplemented(results: CircleResults) -> None:
    for source in (ResultsSource.MOU, ResultsSource.FILE):
        numbers = [c.count_number for c in results.counts if c.source is source]
        if numbers:
            logger.info("counts %s come from the %s supplement", numbers, source)
    if results.approximate_participants:
        logger.warning(
            "participants approximate for %s",
            ", ".join(str(year) for year in sorted(results.approximate_participants)),
        )


def _log_loaded(results: CircleResults) -> None:
    missing_participants = [c.count_year for c in results.counts if c.participants is None]
    logger.info(
        "loaded %s: %d counts, %d species rows; no participant count for %s",
        results.name,
        len(results.counts),
        sum(len(c.species) for c in results.counts),
        missing_participants or "no years",
    )
    if results.accessed_on is not None:
        logger.info(
            "the forecast's Audubon citation gives the date accessed as %s", results.accessed_on
        )


def _log_unmapped(results: CircleResults) -> None:
    if results.unmapped_names:
        logger.warning(
            "names not in %s, loaded as reported: %s",
            NAMES_FILE,
            ", ".join(sorted(results.unmapped_names)),
        )


def _load_weather(results: MouResults | AudubonResults, cache_dir: Path) -> None:
    if isinstance(results, AudubonResults):
        raise SystemExit(
            f"load-weather: circle {results.code} loads from Audubon data, and"
            " load-weather reads the MOU's published weather summary; load-cbc loads the"
            " count-day weather from an Audubon download"
        )
    circle_id = results.circle_id
    with psycopg.connect(database_url()) as conn:
        migrate(conn)
        fetcher = CachedFetcher(cache_dir, PoliteDownloader())
        url = weather_summary_url(circle_id)
        published = parse_weather_summary(fetcher.get_bytes(url), url, load_weather_codes())
        weather = load_circle_weather(conn, circle_id, published)
    logger.info(
        "loaded weather for circle %d: %d count days from %d published rows",
        circle_id,
        len(weather),
        len(published),
    )


def _fetch_iem_windows[T](
    settings: CircleSettings,
    target: date | None,
    cache_dir: Path,
    fetch: Callable[[Callable[[str], bytes], Window], T],
) -> list[T]:
    """Fetches the target's window, or every count date's of the circle when no target is
    given."""
    # IEM answers 429 to requests a bare second apart.
    download = PoliteDownloader(min_interval_s=IEM_REQUEST_INTERVAL_S)
    cached = CachedFetcher(cache_dir, download)
    now = datetime.now(UTC)
    with psycopg.connect(database_url()) as conn:
        migrate(conn)
        targets = (
            [target]
            if target is not None
            else count_dates(conn, _circle_id(conn, settings.results))
        )
    # An unsettled window is downloaded fresh each run, so a saved copy never hides
    # days observed since.
    return [
        fetch(cached.get_bytes if is_settled(w, now) else download, w)
        for w in (Window(t, settings.time_zone) for t in targets)
    ]


def _load_airport_weather(settings: CircleSettings, target: date | None, cache_dir: Path) -> None:
    stations = settings.airport
    weather = _fetch_iem_windows(
        settings, target, cache_dir, lambda get, w: fetch_window(get, stations, w)
    )
    with psycopg.connect(database_url()) as conn:
        store_windows(conn, stations, weather)
    logger.info(
        "loaded airport weather for %d dates: %d hourly reports, %d daily records",
        len(weather),
        sum(len(w.hourly) for w in weather),
        sum(len(w.daily) for w in weather),
    )


def _load_north_snow(settings: CircleSettings, target: date | None, cache_dir: Path) -> None:
    stations = settings.north_snow
    if stations is None:
        logger.info("no north_snow stations in the circle's settings, so nothing to load")
        return
    snow = _fetch_iem_windows(
        settings, target, cache_dir, lambda get, w: north_snow.fetch_window(get, stations, w)
    )
    with psycopg.connect(database_url()) as conn:
        north_snow.store_windows(conn, stations, snow)
    missing = sum(1 for s in snow for d in s.depths if d.snow_depth_in is None)
    logger.info(
        "loaded snow depth up north for %d dates: %d daily records, %d with no depth",
        len(snow),
        sum(len(s.depths) for s in snow),
        missing,
    )


def _load_lake_ice(settings: CircleSettings, cache_dir: Path) -> None:
    if settings.lake_ice is None:
        logger.info("no lake_ice source in the circle's settings, so nothing to load")
        return
    # DNR adds each winter's dates to the same URLs as they come in, so every run downloads
    # them fresh; the saved copy is for inspecting a download that fails to parse.
    fetcher = CachedFetcher(cache_dir, PoliteDownloader(), is_refreshed=True)
    tracked = {
        lake.dnr_lake_id: lake
        for lake in (*settings.lake_ice.lakes, *settings.lake_ice.regional_lakes)
    }
    lakes = [fetch_lake_ice(fetcher.get_bytes, lake) for lake in tracked.values()]
    with psycopg.connect(database_url()) as conn:
        migrate(conn)
        store_lake_ice(conn, lakes)
        records = stored_ice_in_records(conn)
    for record in records:
        logger.info(
            "%s: ice-in for %d winters (%d-%d)",
            record.name,
            record.winters,
            record.first_winter,
            record.last_winter,
        )


def _load_rivers(settings: CircleSettings, target: date | None, cache_dir: Path) -> None:
    by_site = {gauge.site_id: gauge for gauge in (*(settings.rivers or ()), *settings.ice_gauges)}
    gauges = tuple(by_site.values())
    if not gauges:
        logger.info("no river gauges in the circle's settings, so nothing to load")
        return
    # Only approved readings are saved, so provisional ones are downloaded fresh each run
    # until USGS approves them.
    fetcher = CachedFetcher(cache_dir, PoliteDownloader(), cache_file_name, keep=is_final)
    with psycopg.connect(database_url()) as conn:
        migrate(conn)
        targets = (
            [target]
            if target is not None
            else count_dates(conn, _circle_id(conn, settings.results))
        )
    loaded = [
        fetch_river_window(fetcher.get_bytes, gauges, Window(t, settings.time_zone))
        for t in targets
    ]
    with psycopg.connect(database_url()) as conn:
        store_river_windows(conn, gauges, loaded)
    logger.info(
        "loaded river readings for %d dates from %d gauges: %d daily means, %d provisional",
        len(loaded),
        len(gauges),
        sum(len(w.readings) for w in loaded),
        sum(not r.is_approved for w in loaded for r in w.readings),
    )


# A refresh that fails leaves the last stored readings in place instead of stopping the
# forecast: a species whose added measure has no reading in the count's window takes its
# chance without it.
def _refresh_rivers(settings: CircleSettings, target: date) -> None:
    try:
        _load_rivers(settings, target, DEFAULT_RIVER_CACHE_DIR)
    except (OSError, http.client.HTTPException, UsgsFormatError) as err:
        logger.warning("river readings not refreshed, using those already stored: %s", err)


def _refresh_north_snow(settings: CircleSettings, target: date) -> None:
    try:
        _load_north_snow(settings, target, DEFAULT_WEATHER_CACHE_DIR)
    except (OSError, http.client.HTTPException, IemFormatError) as err:
        logger.warning("snow depth up north not refreshed, using what is stored: %s", err)


def _refresh_lake_ice(settings: CircleSettings) -> None:
    try:
        _load_lake_ice(settings, DEFAULT_LAKE_ICE_CACHE_DIR)
    except (OSError, http.client.HTTPException, DnrFormatError, NoIceInError) as err:
        logger.warning("lake ice not refreshed, using the dates already stored: %s", err)


def _load_land_cover(settings: CircleSettings, cache_dir: Path) -> None:
    center = settings.center
    fetcher = mrlc_fetcher(cache_dir)
    with psycopg.connect(database_url(), autocommit=True) as conn:
        migrate(conn)
        circle_id = _circle_id(conn, settings.results)
        circle = projected_circle(conn, circle_id, center)
        shares = fetch_class_shares(fetcher, circle)
        store_land_cover(conn, circle_id, center, shares)
    years = sorted({s.year for s in shares})
    logger.info(
        "loaded land cover for circle %d: %d years (%d-%d), %d class shares",
        circle_id,
        len(years),
        years[0],
        years[-1],
        len(shares),
    )


def _chart_land_cover(results: MouResults | AudubonResults, output_dir: Path) -> None:
    with psycopg.connect(database_url()) as conn:
        circle_id = _circle_id(conn, results)
        name = circle_name(conn, circle_id)
        shares = stored_class_shares(conn, circle_id)
    if not shares:
        raise SystemExit(f"chart-land-cover: no land cover stored for circle {circle_id}")
    path = output_dir / f"land_cover_{circle_id}.png"
    write_chart(path, f"Land cover inside the {name} count circle", group_shares(shares))
    logger.info("wrote %s", path)


def _fit_model(settings: CircleSettings, out: Path, model_path: Path) -> None:
    """Writes the results, then the model file for the counts after the latest one."""
    try:
        with psycopg.connect(database_url()) as conn:
            migrate(conn)
            circle_id = _circle_id(conn, settings.results)
            counts = load_counts(conn, circle_id, settings)
            freeze_by_ice = load_freeze_by_lake_ice(conn, circle_id, settings)
            freeze_by_dnr_ice = load_freeze_by_dnr_lake_ice(conn, circle_id, settings)
            circle = load_circle(conn, circle_id)
            for_year = last_count_year(conn, circle_id) + 1
            records = load_count_records(conn, circle_id, circle, settings, for_year)
    except (
        CenterNotLoadedError,
        NoAudubonDateError,
        NoCountsLoadedError,
        NoMouStatusesError,
    ) as err:
        raise SystemExit(str(err)) from err
    logger.info(
        "fitting and validating both model versions and testing weather, each candidate"
        " measure, and each weather detail by species group; this takes about an hour"
    )
    groups = load_species_groups()
    models = fit_models(counts, circle_candidates(settings), groups, WEATHER_DETAILS)
    model, validation = models.weather, models.validation
    write_results(
        out,
        model,
        models.held_out,
        validation,
        freeze_by_ice,
        freeze_by_dnr_ice,
        groups,
    )
    write_candidate_results(out, models, counts, groups)
    write_number_results(out, models.numbers, counts, groups)
    write_regional_freeze(out, models, counts, groups, species_tests(counts))
    write_weather_detail_results(out, models, WEATHER_DETAILS, counts, groups)
    write_model_file(
        model_path,
        ModelFile(
            results_key(settings.results),
            circle,
            store_models(models, counts, groups, records, for_year),
        ),
    )
    logger.info(
        "fitted %d species on %d years (left out for missing weather: %s)",
        len(model.modeled),
        model.years,
        [c.year for c in counts if c.inputs is None] or "none",
    )
    logger.info(
        "species total, mean absolute error over %d held-out years: model %.2f,"
        " without weather %.2f, baseline %.2f; actual inside the 80%% range in %.0f%% of years",
        validation.years_scored,
        validation.total_mae_model,
        validation.total_mae_without_weather,
        validation.total_mae_baseline,
        100 * validation.total_interval_coverage,
    )
    logger.info(
        "modeled species, mean Brier score: model %.4f, without weather %.4f, baseline %.4f;"
        " better than baseline for %d and than without weather for %d of %d species",
        validation.brier_model,
        validation.brier_without_weather,
        validation.brier_baseline,
        validation.species_beating_baseline,
        validation.species_helped_by_weather,
        len(validation.species),
    )
    logger.info(
        "weather: used for %d of %d species, in groups %s",
        len(models.selection.helped),
        len(validation.species),
        sorted({groups[s] for s in models.selection.helped}) or "none",
    )
    for candidate in (*models.tested, *models.tested_details):
        logger.info(
            "%s: added for %d of %d species",
            candidate.name,
            sum(name == candidate.name for name in models.selection.added.values()),
            len(validation.species),
        )
    untested = (*models.untested, *(d for d in WEATHER_DETAILS if d not in models.tested_details))
    for candidate in untested:
        logger.info("%s: too few counts with a value to test", candidate.name)
    numbers = models.numbers
    logger.info(
        "numbers: %d species; weather used for %d, in groups %s; measures added for %d",
        len(numbers.held_out.species),
        len(numbers.selection.helped),
        sorted({groups[s] for s in numbers.selection.helped}) or "none",
        len(numbers.selection.added),
    )
    logger.info("results in %s; model file %s, for counts after %d", out, model_path, for_year - 1)


def _compare_pooled(base: Path, run: Path) -> None:
    try:
        comparison = compare_files(base, run, load_species_groups())
    except (OSError, json.JSONDecodeError) as err:
        raise SystemExit(f"compare-pooled: {err}") from err
    except (
        PooledFileError,
        MismatchedCircleError,
        MismatchedYearsError,
        MismatchedSpeciesError,
    ) as err:
        raise SystemExit(str(err)) from err
    for line in report_lines(comparison):
        logger.info("%s", line)


def _species_findings(results: Path, out: Path) -> None:
    try:
        path = write_species_findings(results, out)
    except (OSError, json.JSONDecodeError, KeyError) as err:
        raise SystemExit(f"species-findings: {err}") from err
    except FindingsError as err:
        raise SystemExit(str(err)) from err
    logger.info("findings in %s", path)


def _pooled_fit(
    settings: CircleSettings,
    download: Path | None,
    regions: Sequence[str],
    north_of: Mapping[str, float],
    out: Path,
    model_path: Path | None,
    cache_dir: Path,
    added: Sequence[str],
    land_cover_cache_dir: Path | None,
) -> None:
    """Writes the results, then, with `model_path`, the pooled fit into the model file when
    it beats the version without weather fed forecast stand-ins.

    @param added: the `ADDED_WEATHER` inputs the fit adds.
    @param land_cover_cache_dir: where land cover rasters are kept, for a fit with the snow
        depth by open country interaction; None for a fit without it.
    """
    if land_cover_cache_dir is not None and model_path is not None:
        raise SystemExit(
            "pooled-fit: --open-country-snow is a test the forecast doesn't use; run it without"
            " --model"
        )
    results = settings.results
    if not isinstance(results, AudubonResults):
        raise SystemExit("pooled-fit: the circle's settings name no Audubon download")
    path = download or results.download
    if path is None:
        raise SystemExit("pooled-fit: pass --download, or name the download in the settings")
    model_file = None if model_path is None else _read_model(model_path, results)
    with psycopg.connect(database_url()) as conn:
        migrate(conn)
        circle_id = _circle_id(conn, results)
        past = load_past_stand_ins(conn, circle_id, settings)
        own_lakes = load_lakes_frozen(conn, circle_id, settings)
        found = load_found_species(conn, circle_id)
        numbers_seen = load_numbers_seen(conn, circle_id)
    if not past:
        raise SystemExit(
            "pooled-fit: no airport weather on the circle's past count days; run"
            " load-airport-weather first"
        )
    logger.info("reading the circles in %s from %s", ", ".join(regions), path)
    try:
        region = read_region(path, set(regions), load_current_names(), north_of)
    except (AudubonDownloadError, AudubonFileError) as err:
        raise SystemExit(str(err)) from err
    _log_region(region, regions)
    circles = region.circles
    own = next((c for c in circles if c.code == results.code), None)
    cut = next((r for r, c in region.cutoffs.items() if results.code in c.left_out), None)
    if cut is not None:
        raise SystemExit(
            f"pooled-fit: the --north-of {north_of[cut]:g} cutoff on {cut} leaves out circle"
            f" {results.code}"
        )
    if own is None:
        raise SystemExit(f"pooled-fit: circle {results.code} is not in {', '.join(regions)}")
    open_country = (
        None if land_cover_cache_dir is None else _open_country(land_cover_cache_dir, circles)
    )
    table = region_table(
        circles,
        sorted({s for count in own.counts for s in count.numbers}),
        pooled_terms(added),
        None if open_country is None else open_country.shares,
    )
    scored = circle_rows(table, results.code)
    recorded = recorded_weather(table, results.code)
    hours = effort_hours(own)
    stand_ins = held_out_stand_ins(
        recorded, past, hours, sorted(set(table.year[scored].tolist())), table.terms
    )
    logger.info("reading the daily temperatures before each count that recorded water ice")
    try:
        before = region_before_count(
            CachedFetcher(
                cache_dir, retrying(PoliteDownloader(min_interval_s=0.5), 3, 10.0)
            ).get_bytes,
            circles,
            results.code,
        )
    except IemreFormatError as err:
        raise SystemExit(f"pooled-fit: {err}") from err
    own_before = {year: v for (code, year), v in before.items() if code == results.code}
    rows = {term: ice_rows(table, before, term) for term in ICE_TERMS}
    own_weather = own_ice_weather(stand_ins, own_before, table.terms)
    ice = {
        term: check_ice(table, rows[term], results.code, term, own_weather, own_lakes)
        for term in ICE_TERMS
    }
    for term, check in ice.items():
        logger.info(
            "%s: mean absolute error %.3f with the mean, %.3f with the usual level alone, %s by"
            " form; %s",
            term,
            check.mean_only,
            check.usual_only,
            check.estimates,
            "estimated" if check.is_estimable else "held at the mean",
        )
    checks = check_stand_ins(recorded, past, ice, table.terms)
    logger.info("holding out each count year from every circle and refitting; this takes minutes")
    groups = load_species_groups()
    result = pooled_validation(
        table,
        results.code,
        chance_species(table, scored),
        number_species(table, scored),
        groups,
        with_ice(stand_ins, ice, table.terms),
    )
    logger.info(
        "results in %s",
        write_pooled_results(
            out, result, table, regions, region.cutoffs, groups, checks, open_country
        ),
    )
    for name, family in (("chances", result.chances), ("numbers", result.numbers)):
        logger.info("%s, held-out scores with forecast stand-ins: %s", name, scores(family))
    if model_file is None or model_path is None:
        return
    pooled = None
    if ships(result):
        for_year = model_file.model.for_year
        pooled = build_pooled_model(
            table,
            result,
            (offsets(recorded, past), recent_effort(hours, for_year)),
            recent_histories(found, numbers_seen, for_year),
            {
                term: final_ice_estimate(
                    table, rows[term], results.code, term, best, own_weather, own_lakes
                )
                for term, check in ice.items()
                if check.is_estimable and (best := check.best) is not None
            },
        )
    else:
        logger.info(
            "the pooled fit fed forecast stand-ins does not beat the version without weather;"
            " %s keeps the current model alone",
            model_path,
        )
    write_model_file(
        model_path, replace(model_file, model=replace(model_file.model, pooled=pooled))
    )
    logger.info("model file %s %s the pooled fit", model_path, "has" if pooled else "leaves out")


def _open_country(cache_dir: Path, circles: Sequence[RegionCircle]) -> OpenCountry:
    logger.info("reading each circle's land cover; the first run fetches one raster per circle")
    located = [(c.code, c.center) for c in circles if c.center is not None]
    with psycopg.connect(database_url()) as conn:
        projected = projected_centers(conn, [center for _, center in located])
    try:
        open_country = region_open_country(
            mrlc_fetcher(cache_dir),
            dict(zip((code for code, _ in located), projected, strict=True)),
        )
    except (CoverageFormatError, RasterFormatError, WcsExceptionError) as err:
        raise SystemExit(f"pooled-fit: {err}") from err
    if not open_country.shares:
        raise SystemExit("pooled-fit: no circle in the regions has an open-country share")
    logger.info(
        "open-country shares from %d land cover for %d of %d circles",
        open_country.year,
        len(open_country.shares),
        len(circles),
    )
    return open_country


def _log_region(region: RegionRead, regions: Sequence[str]) -> None:
    for name in sorted(set(regions)):
        circles = sum(c.region == name for c in region.circles)
        cutoff = region.cutoffs.get(name)
        if cutoff is None:
            logger.info("%s: %d circles", name, circles)
        else:
            logger.info(
                "%s: %d circles north of %g, %d left out",
                name,
                circles,
                cutoff.north_of,
                len(cutoff.left_out),
            )


def _read_model(path: Path, results: AudubonResults) -> ModelFile:
    try:
        model_file = read_model_file(path)
    except ModelFileError as err:
        raise SystemExit(f"pooled-fit: {err}; run fit-model first") from err
    try:
        model_file.check_circle(path, results)
    except ModelCircleError as err:
        raise SystemExit(str(err)) from err
    return model_file


def _audubon_code(text: str) -> str:
    if not AUDUBON_CODE.fullmatch(text):
        raise argparse.ArgumentTypeError(f"must be 2 to 6 capital letters or digits, got {text}")
    return text


def _init(code: str, download: Path, is_replacing: bool) -> None:
    path = circle_settings_path(code.lower())
    if path.exists() and not is_replacing:
        raise SystemExit(f"{path} exists; pass --force to replace it")
    try:
        place = read_circle_place(download, code)
    except (AudubonDownloadError, AudubonFileError, AudubonResultsError) as err:
        raise SystemExit(str(err)) from err
    logger.info("%s %s: center %s,%s", code, place.name, place.center.lat, place.center.lon)
    try:
        found = find_sources(
            PoliteDownloader(min_interval_s=IEM_REQUEST_INTERVAL_S),
            place.center,
            datetime.now(UTC).date(),
        )
    except (NoHourlyStationError, NoDailyRecordError) as err:
        raise SystemExit(str(err)) from err
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(settings_text(place, download, found), encoding="utf-8")
    logger.info("wrote %s; run the other commands with --circle %s", path, code.lower())


def _run(args: argparse.Namespace) -> None:
    """Fits only when the download, the settings, a report files supplement, the citation date,
    or the model format changed since the model file was written; the forecast refreshes the
    public data its window needs either way."""
    started = time.monotonic()
    name = args.code.lower()
    settings_path = circle_settings_path(name)
    model_path = DEFAULT_MODEL_DIR / f"{name}.json"
    if not args.data.exists():
        raise SystemExit(f"run: no Audubon download at {args.data}")
    _step("start the database", _start_database)
    if not settings_path.exists():
        _step("write the circle's settings", lambda: _init(args.code, args.data, False))
    settings = _circle_settings(settings_path)
    results, download = _settings_download(settings, settings_path, args.data)
    try:
        inputs = fit_inputs(
            download,
            settings_path,
            [s.path for s in results.supplements if isinstance(s, ReportFiles)],
            _citation_date(results, download),
        )
    except OSError as err:
        raise SystemExit(f"run: {err}") from err
    if stored_fit_inputs(model_path) == inputs:
        logger.info(
            "%s and %s have not changed since %s was fitted, so loading and fitting are skipped",
            download,
            settings_path,
            model_path,
        )
    else:
        _load_and_fit(settings, results, download, model_path, DEFAULT_OUTPUT_DIR / name)
        write_fit_inputs(model_path, inputs)
    if args.with_land_cover:
        _step("load land cover", lambda: _load_land_cover(settings, DEFAULT_LAND_COVER_CACHE_DIR))
    # The count options are forecast's own, so each passes through as forecast reads it.
    forecast_args = argparse.Namespace(
        **vars(args),
        out=DEFAULT_FORECAST_DIR,
        open=not args.no_open,
        model=model_path,
        cache_dir=DEFAULT_WEATHER_CACHE_DIR,
    )
    _step("forecast", lambda: _forecast(settings, forecast_args))
    logger.info("run: done in %s", _duration(time.monotonic() - started))


def _start_database() -> None:
    status = _database("up")
    if status != 0:
        raise SystemExit(f"run: the database did not start; docker compose exited with {status}")


def _settings_download(
    settings: CircleSettings, path: Path, data: Path
) -> tuple[AudubonResults, Path]:
    """The settings' Audubon download, which must be `data`, since the loads read the settings.

    @returns: the settings' results and their download.
    """
    results = settings.results
    if not isinstance(results, AudubonResults) or results.download is None:
        raise SystemExit(
            f"run: {path} does not load from an Audubon download; use the load commands"
        )
    if results.download.resolve() != data.resolve():
        raise SystemExit(
            f"run: {path} reads its download from {results.download}, not {data}; change its"
            " path or pass the same --data"
        )
    return results, results.download


def _load_and_fit(
    settings: CircleSettings,
    results: AudubonResults,
    download: Path,
    model_path: Path,
    out: Path,
) -> None:
    _step("load counts", lambda: _load_audubon_download(results, download, DEFAULT_CACHE_DIR))
    _step(
        "load airport weather",
        lambda: _load_airport_weather(settings, None, DEFAULT_WEATHER_CACHE_DIR),
    )
    _step("load snow up north", lambda: _load_north_snow(settings, None, DEFAULT_WEATHER_CACHE_DIR))
    _step("load lake ice", lambda: _load_lake_ice(settings, DEFAULT_LAKE_ICE_CACHE_DIR))
    _step("load rivers", lambda: _load_rivers(settings, None, DEFAULT_RIVER_CACHE_DIR))
    _step("store the circle's boundary", lambda: _store_center(settings))
    _step("fit the model", lambda: _fit_model(settings, out, model_path))


def _store_center(settings: CircleSettings) -> None:
    with psycopg.connect(database_url()) as conn:
        migrate(conn)
        store_center(conn, _circle_id(conn, settings.results), settings.center)


def _step[T](name: str, action: Callable[[], T]) -> T:
    logger.info("== %s", name)
    started = time.monotonic()
    result = action()
    logger.info("== %s: done in %s", name, _duration(time.monotonic() - started))
    return result


def _duration(seconds: float) -> str:
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes} min {rest} s" if minutes else f"{rest} s"


def _environment() -> dict[str, str]:
    try:
        return with_env_file(os.environ)
    except EnvFileError as err:
        raise SystemExit(str(err)) from err


def _expected_effort(text: str) -> tuple[str, float]:
    name, equals, value = text.partition("=")
    if not equals or name not in EFFORT_MEASURES:
        raise argparse.ArgumentTypeError(
            f"must be MEASURE=VALUE with MEASURE one of {', '.join(EFFORT_MEASURES)}, got {text}"
        )
    try:
        number = float(value)
    except ValueError as err:
        raise argparse.ArgumentTypeError(f"{name} must be a number, got {value}") from err
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError(f"{name} must be 0 or more, got {value}")
    return name, number


def _latitude(text: str) -> float:
    try:
        value = float(text)
    except ValueError as err:
        raise argparse.ArgumentTypeError(f"must be a latitude, got {text}") from err
    if not -90 <= value <= 90:
        raise argparse.ArgumentTypeError(f"must be from -90 to 90, got {text}")
    return value


class _NorthOfRegion(argparse.Action):
    """Binds each `--north-of` to the `--region` given just before it."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: object,
        option_string: str | None = None,
    ) -> None:
        regions = namespace.region
        if not regions:
            parser.error("--north-of must follow the --region it cuts")
        region = regions[-1]
        cutoffs: dict[str, float] = getattr(namespace, self.dest)
        if region in cutoffs:
            parser.error(f"--north-of is given twice for {region}")
        setattr(namespace, self.dest, {**cutoffs, region: values})


def _positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {text}")
    return value


def _with_given_effort(
    settings: CircleSettings, given: Sequence[tuple[str, float]]
) -> CircleSettings:
    """The settings with each `--effort` value replacing its `[expected_effort]` value."""
    return replace(settings, expected_effort={**settings.expected_effort, **dict(given)})


def _forecast(settings: CircleSettings, args: argparse.Namespace) -> None:
    settings = _with_given_effort(settings, args.effort)
    try:
        model_file = None if args.model is None else read_model_file(args.model)
        if model_file is not None:
            model_file.check_circle(args.model, settings.results)
            # Refused before any download, as the database path refuses a missing center.
            model_file.model.check_covers(count_year(args.date))
        with psycopg.connect(database_url()) as conn:
            migrate(conn)
            sources = _sources(lambda window: _refreshed(conn, settings, window, args.cache_dir))
            if model_file is None:
                forecast = run_forecast(
                    conn,
                    _circle_id(conn, settings.results),
                    settings,
                    args.date,
                    datetime.now(UTC),
                    args.participants,
                    sources,
                )
            else:
                forecast = run_model_forecast(
                    model_file.circle,
                    lambda _: model_file.model,
                    settings,
                    args.date,
                    datetime.now(UTC),
                    args.participants,
                    sources,
                )
    except FORECAST_ERRORS as err:
        raise SystemExit(str(err)) from err
    _write(forecast, args.out, args.open)


def _refreshed(
    conn: psycopg.Connection, settings: CircleSettings, window: Window, cache_dir: Path
) -> Readings:
    _load_airport_weather(settings, window.target, cache_dir)
    _refresh_rivers(settings, window.target)
    _refresh_north_snow(settings, window.target)
    _refresh_lake_ice(settings)
    return DatabaseReadings(conn)


def _try(args: argparse.Namespace) -> None:
    """Downloads what the forecast reads instead of storing it, so it needs no database."""
    settings = example_settings()
    now = datetime.now(UTC)
    cache_dir = user_cache_dir(os.environ)
    try:
        count_date = count_date_to_try(args.date, local_day(now, settings.time_zone))
        model_path = args.model or example_model(PoliteDownloader(), cache_dir, now)
        model_file = read_model_file(model_path)
        model_file.check_circle(model_path, settings.results)
        model_file.model.check_covers(count_year(count_date))
    except ModelFormatError as err:
        raise SystemExit(
            f"try: {err.path} is model format {err.found}, and this cbc-forecast reads formats"
            f" {', '.join(map(str, READABLE_FORMATS))}; update it and run again:"
            f" uvx --refresh {TRY_COMMAND.removeprefix('uvx ')}"
        ) from err
    except (ExampleCountPastError, *FORECAST_ERRORS) as err:
        raise SystemExit(str(err)) from err
    except (OSError, http.client.HTTPException) as err:
        raise SystemExit(f"try: Bloomington's model file did not download: {err}") from err
    logger.info(
        "forecasting the example circle, Bloomington, MN, for %s from %s; no database needed",
        count_date,
        model_path,
    )
    sources = _sources(
        lambda window: fetch_readings(
            PoliteDownloader(min_interval_s=IEM_REQUEST_INTERVAL_S),
            PoliteDownloader(),
            PoliteDownloader(),
            settings,
            window,
            local_day(now, settings.time_zone),
        )
    )
    try:
        forecast = run_model_forecast(
            model_file.circle,
            lambda _: model_file.model,
            settings,
            count_date,
            now,
            args.participants,
            sources,
        )
    except (*FORECAST_ERRORS, BoundaryFormatError, IemFormatError) as err:
        raise SystemExit(str(err)) from err
    except (OSError, http.client.HTTPException) as err:
        raise SystemExit(f"try: a download failed: {err}") from err
    _write(forecast, cache_dir / "forecasts", not args.no_open, is_example=True)


def _sources(readings: Callable[[Window], Readings]) -> Sources:
    ebird = keyed_downloader(_environment())
    if ebird is None:
        logger.info(
            'no %s in the environment or %s, so the "seen this week" flags are off',
            KEY_VARIABLE,
            ENV_FILE,
        )
    return Sources(
        # Forecasts change with each update, so each run downloads them fresh.
        nws=retrying(PoliteDownloader(), attempts=FORECAST_ATTEMPTS, wait_s=FORECAST_RETRY_WAIT_S),
        open_meteo=retrying(
            PoliteDownloader(), attempts=FORECAST_ATTEMPTS, wait_s=FORECAST_RETRY_WAIT_S
        ),
        # The latest days fill in as the reanalysis catches up, so each run downloads afresh.
        iemre=retrying(
            PoliteDownloader(), attempts=FORECAST_ATTEMPTS, wait_s=FORECAST_RETRY_WAIT_S
        ),
        ebird=ebird,
        readings=readings,
    )


def _write(forecast: Forecast, out: Path, is_opening: bool, *, is_example: bool = False) -> None:
    json_path, markdown_path, html_path = write_forecast(out, forecast, is_example=is_example)
    logger.info(
        "%sexpected species total %.1f (80%% range %d to %d); wrote %s, %s, and %s",
        "example circle Bloomington, MN: " if is_example else "",
        forecast.expected_total,
        forecast.total_low,
        forecast.total_high,
        json_path,
        markdown_path,
        html_path,
    )
    if is_opening and not webbrowser.open(html_path.resolve().as_uri()):
        logger.warning("no browser to open %s; open the file by hand", html_path)
