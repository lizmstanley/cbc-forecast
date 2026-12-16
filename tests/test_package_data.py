from importlib.resources import files
from importlib.resources.abc import Traversable

PACKAGED_FILES = frozenset(
    {
        "compose.yaml",
        "example_circle.toml",
        "cbc_results/species_names.csv",
        "count_weather/weather_codes.csv",
        "forecast/irruption_outlooks.json",
        "model/species_groups.csv",
        "migrations/0001_cbc_results.sql",
        "migrations/0002_count_weather.sql",
        "migrations/0003_airport_weather.sql",
        "migrations/0004_land_cover.sql",
        "migrations/0005_river.sql",
        "migrations/0006_lake_ice.sql",
        "migrations/0007_north_snow.sql",
        "migrations/0008_audubon_results.sql",
        "migrations/0009_circle_settings.sql",
        "migrations/0011_mou_status.sql",
        "migrations/0012_audubon_download.sql",
        "migrations/0013_count_source.sql",
        "migrations/0014_audubon_accessed_on.sql",
        "migrations/0015_effort_detail.sql",
        "migrations/0016_hourly_weather_detail.sql",
        "migrations/0017_hourly_sky_cover.sql",
    }
)


def _data_files(directory: Traversable, prefix: str = "") -> set[str]:
    found: set[str] = set()
    for entry in directory.iterdir():
        path = f"{prefix}{entry.name}"
        if entry.is_dir():
            if entry.name != "__pycache__":
                found |= _data_files(entry, f"{path}/")
        elif not entry.name.endswith((".py", ".pyc")):
            found.add(path)
    return found


def test_package_holds_exactly_the_listed_data_files() -> None:
    """Run against the installed wheel in CI, so a data file the build leaves out fails here.
    Run against src/, it fails on a new data file until it is listed."""
    assert _data_files(files("cbc_forecast")) == PACKAGED_FILES
