import csv
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.resources import files

import psycopg

from cbc_forecast.lake_ice.dnr import IceReport, NoIceInError, parse_reports, reports_url

LAKES_FILE = "lakes.csv"


@dataclass(frozen=True)
class TrackedLake:
    dnr_lake_id: str
    name: str


@dataclass(frozen=True)
class IceInRecord:
    name: str
    winters: int
    first_winter: int
    last_winter: int


@dataclass(frozen=True)
class LakeIce:
    lake: TrackedLake
    lat: float
    lon: float
    reports: tuple[IceReport, ...]


def load_tracked_lakes() -> tuple[TrackedLake, ...]:
    text = files("cbc_forecast.lake_ice").joinpath(LAKES_FILE).read_text(encoding="utf-8")
    return tuple(
        TrackedLake(row["dnr_lake_id"], row["name"]) for row in csv.DictReader(text.splitlines())
    )


def fetch_lake_ice(get_bytes: Callable[[str], bytes], lake: TrackedLake) -> LakeIce:
    """The lake's ice-in and ice-out reports, one request each.

    @raises DnrFormatError: a download does not parse.
    @raises NoIceInError: DNR has no ice-in for the lake.
    """
    in_url = reports_url("ice_in", lake.dnr_lake_id)
    ice_in = parse_reports(get_bytes(in_url), in_url, "ice_in", lake.dnr_lake_id)
    if ice_in is None:
        raise NoIceInError(in_url, lake.name)
    out_url = reports_url("ice_out", lake.dnr_lake_id)
    ice_out = parse_reports(get_bytes(out_url), out_url, "ice_out", lake.dnr_lake_id)
    reports = ice_in.reports + (ice_out.reports if ice_out else ())
    return LakeIce(lake, ice_in.lat, ice_in.lon, reports)


def store_lake_ice(conn: psycopg.Connection, lakes: Sequence[LakeIce]) -> None:
    """Makes the stored lakes and their reports exactly these, in one transaction."""
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            "DELETE FROM public.lake WHERE dnr_lake_id <> ALL(%s)",
            ([ice.lake.dnr_lake_id for ice in lakes],),
        )
        cur.executemany(
            "INSERT INTO public.lake (dnr_lake_id, name, location)"
            " VALUES (%s, %s, ST_SetSRID(ST_MakePoint(%s, %s), 4326))"
            " ON CONFLICT (dnr_lake_id) DO UPDATE"
            " SET name = EXCLUDED.name, location = EXCLUDED.location",
            [(ice.lake.dnr_lake_id, ice.lake.name, ice.lon, ice.lat) for ice in lakes],
        )
        cur.execute("DELETE FROM public.lake_ice_report")
        cur.executemany(
            "INSERT INTO public.lake_ice_report (dnr_lake_id, event, reported_on, source)"
            " VALUES (%s, %s, %s, %s)",
            [
                (ice.lake.dnr_lake_id, r.event, r.reported_on, r.source)
                for ice in lakes
                for r in ice.reports
            ],
        )


def stored_ice_in_records(conn: psycopg.Connection) -> list[IceInRecord]:
    """How many winters each stored lake has an ice-in for, and the first and last, by name."""
    rows = conn.execute(
        "SELECT l.name, count(DISTINCT r.winter), min(r.winter), max(r.winter)"
        " FROM public.lake AS l"
        " JOIN public.lake_ice_report AS r ON r.dnr_lake_id = l.dnr_lake_id"
        " WHERE r.event = 'ice_in'"
        " GROUP BY l.name ORDER BY l.name"
    )
    return [IceInRecord(*row) for row in rows]
