import json
import re
from dataclasses import dataclass
from datetime import date
from typing import Literal
from urllib.parse import urlencode

DNR_URL = "https://maps.dnr.state.mn.us/cgi-bin/climatology/"
LAKE_ID = re.compile(r"[0-9]{8}")
NO_RESULTS = "Search returned no results."
type Event = Literal["ice_in", "ice_out"]
EVENTS: tuple[Event, ...] = ("ice_in", "ice_out")


class DnrFormatError(ValueError):
    """A DNR download no longer has the structure the parser expects."""

    def __init__(self, url: str, detail: str) -> None:
        super().__init__(f"DNR download {url}: {detail}")
        self.url = url
        self.detail = detail


class NoIceInError(ValueError):
    """DNR has no ice-in report for a lake the loader tracks."""

    def __init__(self, url: str, lake: str) -> None:
        super().__init__(f"DNR download {url}: no ice-in reports for {lake}")
        self.url = url
        self.lake = lake


@dataclass(frozen=True)
class IceReport:
    event: Event
    reported_on: date
    source: str


@dataclass(frozen=True)
class LakeReports:
    """One lake's reports of one event, with where DNR places the lake."""

    dnr_lake_id: str
    lat: float
    lon: float
    reports: tuple[IceReport, ...]


def reports_url(event: Event, dnr_lake_id: str) -> str:
    """The JSON behind LakeFinder's "all ice in data" and "all ice out data" pages."""
    if not LAKE_ID.fullmatch(dnr_lake_id):
        raise ValueError(f"DNR: lake id must be 8 digits, got {dnr_lake_id!r}")
    return f"{DNR_URL}{event}_by_lake.cgi?{urlencode({'id': dnr_lake_id})}"


def parse_reports(body: bytes, url: str, event: Event, dnr_lake_id: str) -> LakeReports | None:
    """Every report DNR lists for the lake, without repeats, in date order.

    @returns: None when DNR has no report of the event for the lake.
    @raises DnrFormatError: the body is not DNR's JSON for this lake.
    """
    try:
        payload = json.loads(body)
    except ValueError as err:
        raise DnrFormatError(url, "not JSON") from err
    if not isinstance(payload, dict):
        raise DnrFormatError(url, "not a JSON object")
    if payload.get("status") == "ERROR" and payload.get("message") == NO_RESULTS:
        return None
    result = payload.get("result")
    if payload.get("status") != "SUCCESS" or not isinstance(result, dict):
        raise DnrFormatError(url, f"status {payload.get('status')!r}: {payload.get('message')!r}")
    if result.get("id") != dnr_lake_id:
        raise DnrFormatError(url, f"answered for lake {result.get('id')!r}")
    try:
        reports = {
            IceReport(event, date.fromisoformat(value["date"]), _source(value["source"]))
            for value in result["values"]
        }
        return LakeReports(
            dnr_lake_id,
            float(result["lat"]),
            float(result["lon"]),
            tuple(sorted(reports, key=lambda r: (r.reported_on, r.source))),
        )
    except (KeyError, TypeError, ValueError) as err:
        raise DnrFormatError(url, f"unexpected value: {err}") from err


def _source(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"source {value!r}")
    return value.strip()
