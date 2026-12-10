import json
from collections.abc import Iterable
from pathlib import Path

from cbc_forecast.cbc_results.download import CirclePlace
from cbc_forecast.circle_setup.find import (
    DAILY_REACH_KM,
    GAUGE_BEGINS_BY,
    GAUGE_REACH_KM,
    HOURLY_BEGINS_BY,
    HOURLY_REACH_KM,
    HOURLY_STATIONS,
    LAKE_REACH_KM,
    LAKE_REPORTS,
    NORTH_FARTHEST_KM,
    NORTH_NEAREST_KM,
    NORTH_STATIONS,
    SNOW_SHARE,
    CheckedStation,
    FoundSources,
)
from cbc_forecast.circle_setup.usgs_gauges import plain_name

AUDUBON_DATA_PAGE = (
    "https://www.audubon.org/community-science/christmas-bird-count/"
    "explore-christmas-bird-count-data"
)


def settings_text(place: CirclePlace, download: Path, found: FoundSources) -> str:
    """A circle settings file that names where each source came from."""
    sections = [
        _header(place, found),
        _bird_counts(place, download),
        _airport(found),
        _north_snow(found),
        _lake_ice(found),
        _rivers(found),
    ]
    return "\n\n".join(sections) + "\n"


def _header(place: CirclePlace, found: FoundSources) -> str:
    return "\n".join(
        [
            f"# {_plain(place.name)} ({place.code}), written by `cbc-forecast init`.",
            "# Each source says where it came from and why it was picked. Edit any of them.",
            "",
            "# The time zone at the center, from Open-Meteo (https://open-meteo.com).",
            f"time_zone = {_string(found.time_zone.key)}",
            "",
            "# The latest count's center in your Audubon download.",
            "[center]",
            f"lat = {place.center.lat!r}",
            f"lon = {place.center.lon!r}",
        ]
    )


def _bird_counts(place: CirclePlace, download: Path) -> str:
    return "\n".join(
        [
            "# The base data: your own Audubon CBC raw data download, from a data request at",
            f"#   {AUDUBON_DATA_PAGE}",
            "# Use of the data follows Audubon's CBC data terms of use. If you publish work",
            "# that uses CBC data, such as a forecast page or a post, complete Audubon's online",
            "# data use form on that page. The download stays on your computer: keep it in the",
            "# audubon/ folder, which git never saves.",
            "[audubon_download]",
            f"audubon_code = {_string(place.code)}",
            f"path = {_string(download.as_posix())}",
            "# The day you received the download, which the forecast's Audubon citation gives.",
            "# Without it, a zip's own file date is used; an unzipped folder needs it.",
            "# accessed_on = 2026-12-09",
            "",
            "# Supplements only add counts newer than the download's last count; a count the",
            "# download has always comes from the download. To use one, remove the # marks.",
            "#",
            "# Supplement: the MOU's published CBC results, for a Minnesota circle. circle_id is",
            "# the cid in the circle's page URL on the MOU site.",
            "# [[supplement]]",
            '# source = "mou"',
            "# circle_id = 0",
            "#",
            "# Supplement: your own reports for a count the download doesn't have yet, in a",
            "# folder or zip named like the download's reports.",
            "# [[supplement]]",
            '# source = "file"',
            '# path = "audubon/newer_counts"',
        ]
    )


def _airport(found: FoundSources) -> str:
    daily = found.daily
    return "\n".join(
        [
            "# Airport weather from the Iowa Environmental Mesonet (IEM).",
            f"# Hourly: the {HOURLY_STATIONS} nearest online airport stations within"
            f" {HOURLY_REACH_KM:.0f} km whose hourly",
            f"# archive begins by {HOURLY_BEGINS_BY.year}. The first is preferred; the next"
            " fills a value it lacks.",
            *(
                f"#   {n.item.station_id}: {_plain(n.item.name)}, {n.distance_km:.0f} km,"
                f" from {n.item.archive_begin}"
                for n in found.hourly
            ),
            f"# Daily: the nearest climate record within {DAILY_REACH_KM:.0f} km with snow depth"
            f" on at least {SNOW_SHARE:.0%} of",
            f"# count-season days (Dec 14 to Jan 5) since {found.seasons.first_year}, IEM's"
            " threaded city records first;",
            "# where none has that much, the one checked with the most.",
            _station_line(daily),
            "[airport_weather]",
            f"hourly_stations = {_strings(n.item.station_id for n in found.hourly)}",
            f"daily_station = {_string(daily.station.station_id)}",
            f"daily_network = {_string(daily.station.network)}",
        ]
    )


def _north_snow(found: FoundSources) -> str:
    rule = [
        "# Snow depth up north, a candidate model input: up to"
        f" {NORTH_STATIONS} IEM climate records {NORTH_NEAREST_KM:.0f} to",
        f"# {NORTH_FARTHEST_KM:.0f} km away and well north of the center, with snow depth on"
        f" at least {SNOW_SHARE:.0%} of",
        f"# count-season days since {found.seasons.first_year}, threaded city records first,"
        " all in one network.",
    ]
    if not found.north_snow:
        return "\n".join([*rule, "# None found, so load-north-snow skips this circle."])
    return "\n".join(
        [
            *rule,
            *(_station_line(s) for s in found.north_snow),
            "[north_snow]",
            f"daily_stations = {_strings(s.station.station_id for s in found.north_snow)}",
            f"daily_network = {_string(found.north_snow[0].station.network)}",
        ]
    )


def _lake_ice(found: FoundSources) -> str:
    rule = [
        "# Lake ice-in and ice-out dates, a candidate model input: every lake in the Minnesota",
        f"# DNR's ice-in list within {LAKE_REACH_KM:.0f} km of the center with at least"
        f" {LAKE_REPORTS} ice-in reports.",
    ]
    if not found.lakes:
        return "\n".join([*rule, "# None found, so load-lake-ice skips this circle."])
    return "\n".join(
        [
            *rule,
            "[lake_ice]",
            'source = "mn_dnr"',
            "lakes = [",
            *(
                f"    {{ dnr_lake_id = {_string(n.item.dnr_lake_id)},"
                f" name = {_string(n.item.name)} }},"
                f"  # {n.distance_km:.0f} km, {n.item.ice_in_reports} reports"
                for n in found.lakes
            ),
            "]",
        ]
    )


def _rivers(found: FoundSources) -> str:
    rule = [
        "# River flow and temperature, with discharge a candidate model input. A river runs",
        "# through the circle when USGS lists a stream gauge on it inside the circle. For each,",
        f"# the nearest gauge on it within {GAUGE_REACH_KM:.0f} km whose daily discharge record"
        f" begins by {GAUGE_BEGINS_BY.year}",
        "# and is still running.",
    ]
    if not found.gauges:
        return "\n".join([*rule, "# None found, so load-rivers skips this circle."])
    return "\n".join(
        [
            *rule,
            *(
                f"#   {g.gauge.site_id}: {g.distance_km:.0f} km, from {g.record.begin.year}"
                for g in found.gauges
            ),
            "[rivers]",
            "gauges = [",
            *(
                f"    {{ site_id = {_string(g.gauge.site_id)}, river = {_string(g.river)},"
                f" name = {_string(plain_name(g.gauge.name))} }},"
                for g in found.gauges
            ),
            "]",
        ]
    )


def _station_line(checked: CheckedStation) -> str:
    station = checked.station
    return (
        f"#   {station.station_id}: {_plain(station.name)}, {checked.distance_km:.0f} km,"
        f" snow depth on {checked.snow_share:.0%} of those days"
    )


def _string(value: str) -> str:
    """A TOML basic string; JSON's escapes are a subset of TOML's."""
    return json.dumps(value, ensure_ascii=False)


def _strings(values: Iterable[str]) -> str:
    return "[" + ", ".join(_string(v) for v in values) + "]"


def _plain(text: str) -> str:
    """Text from a listing, on one line, so it can't end a comment early."""
    return " ".join("".join(ch if ch.isprintable() else " " for ch in text).split())
