import tomllib
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime, timedelta
from importlib.resources import as_file, files
from pathlib import Path

from cbc_forecast.circle import CircleSettings, load_circle_settings

SETTINGS_FILE = "example_circle.toml"
MODEL_URL = (
    "https://raw.githubusercontent.com/bloomingtoncbc/bloomingtoncbc.github.io/main"
    "/data/cbc-forecast/bloomington-model.json"
)
MODEL_FILE = "bloomington-model.json"
# The site refits after a new Audubon download, so a day-old copy is fetched again.
MODEL_MAX_AGE = timedelta(days=1)


class ExampleCountPastError(ValueError):
    def __init__(self, count_date: date) -> None:
        super().__init__(
            f"try: Bloomington's count was on {count_date}; pass --date with a count date"
            " in about the next two weeks"
        )
        self.count_date = count_date


def example_settings() -> CircleSettings:
    with as_file(files("cbc_forecast") / SETTINGS_FILE) as path:
        return load_circle_settings(path)


def example_count_date() -> date:
    """The example circle's next count date, from its packaged settings."""
    document = tomllib.loads((files("cbc_forecast") / SETTINGS_FILE).read_text(encoding="utf-8"))
    count_date = document["example"]["count_date"]
    if not isinstance(count_date, date):
        raise TypeError(f"{SETTINGS_FILE}: example.count_date must be a date, got {count_date!r}")
    return count_date


def count_date_to_try(given: date | None, today: date) -> date:
    """@param today: the local day in the example circle.
    @raises ExampleCountPastError: no date was given and the example count is past.
    """
    if given is not None:
        return given
    planned = example_count_date()
    if planned < today:
        raise ExampleCountPastError(planned)
    return planned


def user_cache_dir(environ: Mapping[str, str]) -> Path:
    base = environ.get("XDG_CACHE_HOME")
    return (Path(base) if base else Path.home() / ".cache") / "cbc-forecast"


def example_model(get_bytes: Callable[[str], bytes], cache_dir: Path, now: datetime) -> Path:
    """The example circle's published model file, kept in `cache_dir`, downloaded again when
    the kept copy is a day old.

    @returns: the kept copy's path.
    """
    path = cache_dir / MODEL_FILE
    if path.exists() and now - datetime.fromtimestamp(path.stat().st_mtime, UTC) < MODEL_MAX_AGE:
        return path
    body = get_bytes(MODEL_URL)
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Written whole, then moved, so an interrupted download never leaves half a file.
    partial = path.with_suffix(".part")
    partial.write_bytes(body)
    partial.replace(path)
    return path
