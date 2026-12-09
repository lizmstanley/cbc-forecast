import json
from dataclasses import dataclass

from cbc_forecast.circle_setup.json_values import number, text
from cbc_forecast.lake_ice.dnr import DNR_URL, LAKE_ID, DnrFormatError
from cbc_forecast.land_cover.load import LatLon

# Without a year, DNR lists every lake with an ice-in report and its count of reports.
LAKES_URL = f"{DNR_URL}ice_in_by_year.cgi"


@dataclass(frozen=True)
class IceInLake:
    dnr_lake_id: str
    name: str
    place: LatLon
    ice_in_reports: int


def parse_lakes(body: bytes, url: str) -> tuple[IceInLake, ...]:
    """@raises DnrFormatError: not DNR's list of lakes."""
    try:
        payload = json.loads(body)
    except ValueError as err:
        raise DnrFormatError(url, "not JSON") from err
    if not isinstance(payload, dict) or payload.get("status") != "SUCCESS":
        status = payload.get("status") if isinstance(payload, dict) else None
        raise DnrFormatError(url, f"status {status!r}")
    try:
        return tuple(_lake(row) for row in payload["results"])
    except (KeyError, TypeError, ValueError) as err:
        raise DnrFormatError(url, f"unexpected lake list: {err}") from err


def _lake(row: dict[str, object]) -> IceInLake:
    lake_id = text(row["id"])
    if not LAKE_ID.fullmatch(lake_id):
        raise ValueError(f"lake id {lake_id!r}")
    reports = row["ice_in_number_of_entries"]
    if isinstance(reports, bool) or not isinstance(reports, int):
        raise ValueError(f"ice_in_number_of_entries {reports!r}")
    return IceInLake(
        dnr_lake_id=lake_id,
        name=text(row["name"]),
        place=LatLon(lat=number(row["lat"]), lon=number(row["lon"])),
        ice_in_reports=reports,
    )
