import argparse
import logging
import os
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from pathlib import Path

import psycopg

from cbc_forecast.airport_weather.iem import Window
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
from cbc_forecast.cbc_results.load import (
    CircleResults,
    ResultsSource,
    fetch_circle_results,
    store_circle,
    stored_source,
)
from cbc_forecast.cbc_results.names import NAMES_FILE, load_current_names
from cbc_forecast.count_weather.codes import load_weather_codes
from cbc_forecast.count_weather.load import load_circle_weather
from cbc_forecast.count_weather.page import parse_weather_summary, weather_summary_url
from cbc_forecast.db import database_url, migrate
from cbc_forecast.fetch import CachedFetcher, PoliteDownloader, retrying
from cbc_forecast.forecast.count_day import (
    CountDateNotAheadError,
    ForecastGapError,
    MissingHoursError,
    TooFarAheadError,
)
from cbc_forecast.forecast.data import CenterNotLoadedError, NoParticipantsError, NoSnowDepthError
from cbc_forecast.forecast.ebird import KEY_VARIABLE, keyed_downloader
from cbc_forecast.forecast.report import write_forecast
from cbc_forecast.forecast.run import Sources, run_forecast
from cbc_forecast.lake_ice.load import (
    fetch_lake_ice,
    load_tracked_lakes,
    store_lake_ice,
    stored_ice_in_records,
)
from cbc_forecast.land_cover.chart import group_shares, write_chart
from cbc_forecast.land_cover.load import (
    LatLon,
    circle_name,
    fetch_class_shares,
    mrlc_fetcher,
    projected_circle,
    store_land_cover,
    stored_class_shares,
)
from cbc_forecast.model.data import (
    load_counts,
    load_freeze_by_dnr_lake_ice,
    load_freeze_by_lake_ice,
)
from cbc_forecast.model.fit import Model
from cbc_forecast.model.report import load_species_groups, write_results
from cbc_forecast.model.validate import leave_one_year_out, score
from cbc_forecast.north_snow import load as north_snow

logger = logging.getLogger(__name__)

BLOOMINGTON_CIRCLE_ID = 157
# The junction of MN Highway 77 and Old Highway 13, as the MOU's circle page gives it.
BLOOMINGTON_CENTER = LatLon(lat=44.8127, lon=-93.2199)
DEFAULT_CACHE_DIR = Path(".cache/moumn")
DEFAULT_WEATHER_CACHE_DIR = Path(".cache/iem")
DEFAULT_LAND_COVER_CACHE_DIR = Path(".cache/mrlc")
DEFAULT_LAKE_ICE_CACHE_DIR = Path(".cache/dnr")
DEFAULT_OUTPUT_DIR = Path("output")
DEFAULT_RESULTS_DIR = Path("results")
DEFAULT_FORECAST_DIR = Path("forecasts")
IEM_REQUEST_INTERVAL_S = 2.0
NWS_ATTEMPTS = 3
NWS_RETRY_WAIT_S = 10.0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # tifffile warns on every MRLC GeoTIFF that its no-data tag is "250.0", not an integer.
    logging.getLogger("tifffile").setLevel(logging.ERROR)
    if args.command == "load-weather":
        _load_weather(args.circle, args.cache_dir)
    elif args.command == "load-airport-weather":
        _load_airport_weather(args.date, args.cache_dir)
    elif args.command == "load-north-snow":
        _load_north_snow(args.date, args.cache_dir)
    elif args.command == "load-lake-ice":
        _load_lake_ice(args.cache_dir)
    elif args.command == "load-land-cover":
        _load_land_cover(args.circle, _center(parser, args), args.cache_dir)
    elif args.command == "chart-land-cover":
        _chart_land_cover(args.circle, args.output_dir)
    elif args.command == "fit-model":
        _fit_model(args.circle, args.out)
    elif args.command == "forecast":
        _forecast(args)
    elif args.audubon_file:
        _load_audubon(args.audubon_file)
    else:
        _load_cbc(args.circle, args.cache_dir)
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cbc-forecast")
    commands = parser.add_subparsers(dest="command", required=True)
    circle_option = argparse.ArgumentParser(add_help=False)
    _add_circle_argument(circle_option)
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
    load_cbc = commands.add_parser(
        "load-cbc",
        parents=[cache_option],
        help="load a count circle's CBC results into the database, from the MOU's published"
        " results or your own Audubon CBC data files",
    )
    results_source = load_cbc.add_mutually_exclusive_group()
    _add_circle_argument(results_source)
    results_source.add_argument(
        "--audubon-file",
        type=Path,
        action="append",
        metavar="CSV",
        help="a CSV file of your circle's Audubon CBC data, instead of the MOU's results;"
        " repeat for each report",
    )
    commands.add_parser(
        "load-weather",
        parents=[circle_and_cache_options],
        help="load the weather counters recorded on each count day; run load-cbc first",
    )
    iem_options = argparse.ArgumentParser(add_help=False)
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
        help="load snow depth north of the Twin Cities for each count date and the 14 days"
        " before it",
    )
    load_lake_ice = commands.add_parser(
        "load-lake-ice",
        help="load the Minnesota DNR's ice-in and ice-out dates for lakes near the circle",
    )
    load_lake_ice.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_LAKE_ICE_CACHE_DIR,
        help=f"where downloads are saved (default {DEFAULT_LAKE_ICE_CACHE_DIR})",
    )
    load_land_cover = commands.add_parser(
        "load-land-cover",
        parents=[circle_option],
        help="store a count circle's boundary and each year's land cover shares; run load-cbc"
        " first",
    )
    load_land_cover.add_argument(
        "--center",
        type=_lat_lon,
        help="circle center as lat,lon (required unless the circle is Bloomington)",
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
    forecast = commands.add_parser(
        "forecast",
        parents=[circle_option],
        help="forecast what an upcoming count will find, from the NWS forecast for count day",
    )
    forecast.add_argument(
        "--date", type=date.fromisoformat, required=True, help="the count date, YYYY-MM-DD"
    )
    forecast.add_argument(
        "--participants",
        type=_positive_int,
        help="expected participants (default: the mean of the last 5 counts)",
    )
    forecast.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_FORECAST_DIR,
        help=f"where the JSON and markdown files are written (default {DEFAULT_FORECAST_DIR})",
    )
    forecast.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_WEATHER_CACHE_DIR,
        help=f"where airport weather downloads are kept (default {DEFAULT_WEATHER_CACHE_DIR})",
    )
    return parser


def _add_circle_argument(container: argparse._ActionsContainer) -> None:
    container.add_argument(
        "--circle",
        type=_positive_int,
        default=BLOOMINGTON_CIRCLE_ID,
        help=f"circle id: the MOU's, or the one load-cbc printed for an Audubon file"
        f" (default {BLOOMINGTON_CIRCLE_ID}, Bloomington)",
    )


def _center(parser: argparse.ArgumentParser, args: argparse.Namespace) -> LatLon:
    if args.center is not None:
        center: LatLon = args.center
        return center
    if args.circle != BLOOMINGTON_CIRCLE_ID:
        parser.error(f"load-land-cover: --center is required for circle {args.circle}")
    return BLOOMINGTON_CENTER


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


def _load_audubon(paths: list[Path]) -> None:
    try:
        results = read_audubon_files(paths, load_current_names())
    except (AudubonFileError, AudubonResultsError, OSError) as err:
        raise SystemExit(f"load-cbc: {err}") from err
    with psycopg.connect(database_url()) as conn:
        migrate(conn)
        circle_id = store_circle(conn, results)
    _log_loaded(results)
    logger.info("pass --circle %d to the other commands for this circle", circle_id)
    _log_unmapped(results)


def _log_loaded(results: CircleResults) -> None:
    missing_participants = [c.count_year for c in results.counts if c.participants is None]
    logger.info(
        "loaded %s: %d counts, %d species rows; no participant count for %s",
        results.name,
        len(results.counts),
        sum(len(c.species) for c in results.counts),
        missing_participants or "no years",
    )


def _log_unmapped(results: CircleResults) -> None:
    if results.unmapped_names:
        logger.warning(
            "names not in %s, loaded as reported: %s",
            NAMES_FILE,
            ", ".join(sorted(results.unmapped_names)),
        )


def _load_weather(circle_id: int, cache_dir: Path) -> None:
    with psycopg.connect(database_url()) as conn:
        migrate(conn)
        if stored_source(conn, circle_id) is ResultsSource.AUDUBON:
            raise SystemExit(
                f"load-weather: circle {circle_id} was loaded from Audubon files, and"
                " load-weather reads the MOU's published weather summary"
            )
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
    target: date | None, cache_dir: Path, fetch: Callable[[Callable[[str], bytes], Window], T]
) -> list[T]:
    """Fetches the target's window, or every count date's when no target is given."""
    # IEM answers 429 to requests a bare second apart.
    download = PoliteDownloader(min_interval_s=IEM_REQUEST_INTERVAL_S)
    cached = CachedFetcher(cache_dir, download)
    now = datetime.now(UTC)
    with psycopg.connect(database_url()) as conn:
        migrate(conn)
        targets = [target] if target is not None else count_dates(conn)
    # An unsettled window is downloaded fresh each run, so a saved copy never hides
    # days observed since.
    return [
        fetch(cached.get_bytes if is_settled(w, now) else download, w)
        for w in (Window(t) for t in targets)
    ]


def _load_airport_weather(target: date | None, cache_dir: Path) -> None:
    weather = _fetch_iem_windows(target, cache_dir, fetch_window)
    with psycopg.connect(database_url()) as conn:
        store_windows(conn, weather)
    logger.info(
        "loaded airport weather for %d dates: %d hourly reports, %d daily records",
        len(weather),
        sum(len(w.hourly) for w in weather),
        sum(len(w.daily) for w in weather),
    )


def _load_north_snow(target: date | None, cache_dir: Path) -> None:
    snow = _fetch_iem_windows(target, cache_dir, north_snow.fetch_window)
    with psycopg.connect(database_url()) as conn:
        north_snow.store_windows(conn, snow)
    missing = sum(1 for s in snow for d in s.depths if d.snow_depth_in is None)
    logger.info(
        "loaded snow depth north of the Twin Cities for %d dates: %d daily records, %d with"
        " no depth",
        len(snow),
        sum(len(s.depths) for s in snow),
        missing,
    )


def _load_lake_ice(cache_dir: Path) -> None:
    # DNR adds each winter's dates to the same URLs as they come in, so every run downloads
    # them fresh; the saved copy is for inspecting a download that fails to parse.
    fetcher = CachedFetcher(cache_dir, PoliteDownloader(), is_refreshed=True)
    lakes = [fetch_lake_ice(fetcher.get_bytes, lake) for lake in load_tracked_lakes()]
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


def _load_land_cover(circle_id: int, center: LatLon, cache_dir: Path) -> None:
    fetcher = mrlc_fetcher(cache_dir)
    with psycopg.connect(database_url(), autocommit=True) as conn:
        migrate(conn)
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


def _chart_land_cover(circle_id: int, output_dir: Path) -> None:
    with psycopg.connect(database_url()) as conn:
        name = circle_name(conn, circle_id)
        shares = stored_class_shares(conn, circle_id)
    if not shares:
        raise SystemExit(f"chart-land-cover: no land cover stored for circle {circle_id}")
    path = output_dir / f"land_cover_{circle_id}.png"
    write_chart(path, f"Land cover inside the {name} count circle", group_shares(shares))
    logger.info("wrote %s", path)


def _lat_lon(text: str) -> LatLon:
    try:
        lat, lon = (float(part) for part in text.split(","))
    except ValueError as err:
        raise argparse.ArgumentTypeError(f"must be lat,lon in degrees, got {text}") from err
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise argparse.ArgumentTypeError(f"lat,lon out of range, got {text}")
    return LatLon(lat=lat, lon=lon)


def _fit_model(circle_id: int, out: Path) -> None:
    with psycopg.connect(database_url()) as conn:
        migrate(conn)
        counts = load_counts(conn, circle_id)
        freeze_by_ice = load_freeze_by_lake_ice(conn, circle_id)
        freeze_by_dnr_ice = load_freeze_by_dnr_lake_ice(conn, circle_id)
    model = Model(counts)
    held_out = leave_one_year_out(counts)
    validation = score(held_out, model.modeled)
    write_results(
        out,
        model,
        held_out,
        validation,
        freeze_by_ice,
        freeze_by_dnr_ice,
        load_species_groups(),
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
        " better than baseline for %d and than without weather for %d of %d species."
        " Results in %s",
        validation.brier_model,
        validation.brier_without_weather,
        validation.brier_baseline,
        validation.species_beating_baseline,
        validation.species_helped_by_weather,
        len(validation.species),
        out,
    )


def _positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {text}")
    return value


def _forecast(args: argparse.Namespace) -> None:
    sources = Sources(
        # Forecasts change with each NWS update, so each run downloads them fresh.
        nws=retrying(PoliteDownloader(), attempts=NWS_ATTEMPTS, wait_s=NWS_RETRY_WAIT_S),
        ebird=keyed_downloader(os.environ),
        refresh_airport_weather=lambda day: _load_airport_weather(day, args.cache_dir),
    )
    if sources.ebird is None:
        logger.info("no %s set, so no eBird sightings", KEY_VARIABLE)
    try:
        with psycopg.connect(database_url()) as conn:
            migrate(conn)
            forecast = run_forecast(
                conn, args.circle, args.date, datetime.now(UTC), args.participants, sources
            )
    except (
        CenterNotLoadedError,
        CountDateNotAheadError,
        ForecastGapError,
        MissingHoursError,
        NoParticipantsError,
        NoSnowDepthError,
        TooFarAheadError,
    ) as err:
        raise SystemExit(str(err)) from err
    json_path, markdown_path = write_forecast(args.out, forecast)
    logger.info(
        "expected species total %.1f (80%% range %d to %d); wrote %s and %s",
        forecast.expected_total,
        forecast.total_low,
        forecast.total_high,
        json_path,
        markdown_path,
    )
