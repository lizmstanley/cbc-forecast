import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import psycopg

from cbc_forecast.cbc_results.load import fetch_circle_results, store_circle
from cbc_forecast.cbc_results.names import NAMES_FILE, load_current_names
from cbc_forecast.count_weather.codes import load_weather_codes
from cbc_forecast.count_weather.load import load_circle_weather
from cbc_forecast.count_weather.page import parse_weather_summary, weather_summary_url
from cbc_forecast.db import database_url, migrate
from cbc_forecast.fetch import CachedFetcher, PoliteDownloader

logger = logging.getLogger(__name__)

BLOOMINGTON_CIRCLE_ID = 157
DEFAULT_CACHE_DIR = Path(".cache/moumn")


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.command == "load-weather":
        _load_weather(args.circle, args.cache_dir)
    else:
        _load_cbc(args.circle, args.cache_dir)
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cbc-forecast")
    commands = parser.add_subparsers(dest="command", required=True)
    circle_options = argparse.ArgumentParser(add_help=False)
    circle_options.add_argument(
        "--circle",
        type=_positive_int,
        default=BLOOMINGTON_CIRCLE_ID,
        help=f"MOU circle id (default {BLOOMINGTON_CIRCLE_ID}, Bloomington)",
    )
    circle_options.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help=f"where fetched pages are kept (default {DEFAULT_CACHE_DIR})",
    )
    commands.add_parser(
        "load-cbc",
        parents=[circle_options],
        help="load a count circle's published CBC results into the database",
    )
    commands.add_parser(
        "load-weather",
        parents=[circle_options],
        help="load the weather counters recorded on each count day; run load-cbc first",
    )
    return parser


def _load_cbc(circle_id: int, cache_dir: Path) -> None:
    fetcher = CachedFetcher(cache_dir, PoliteDownloader())
    results = fetch_circle_results(fetcher, circle_id, load_current_names())
    with psycopg.connect(database_url()) as conn:
        migrate(conn)
        store_circle(conn, results)
    missing_participants = [c.count_year for c in results.counts if c.participants is None]
    logger.info(
        "loaded %s: %d counts, %d species rows; no participant count for %s",
        results.name,
        len(results.counts),
        sum(len(c.species) for c in results.counts),
        missing_participants or "no years",
    )
    if results.unmapped_names:
        logger.warning(
            "names not in %s, loaded as reported: %s",
            NAMES_FILE,
            ", ".join(sorted(results.unmapped_names)),
        )


def _load_weather(circle_id: int, cache_dir: Path) -> None:
    fetcher = CachedFetcher(cache_dir, PoliteDownloader())
    url = weather_summary_url(circle_id)
    published = parse_weather_summary(fetcher.get_bytes(url), url, load_weather_codes())
    with psycopg.connect(database_url()) as conn:
        migrate(conn)
        weather = load_circle_weather(conn, circle_id, published)
    logger.info(
        "loaded weather for circle %d: %d count days from %d published rows",
        circle_id,
        len(weather),
        len(published),
    )


def _positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {text}")
    return value
