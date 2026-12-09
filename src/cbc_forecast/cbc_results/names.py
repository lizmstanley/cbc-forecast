import csv
import re
from collections.abc import Mapping
from importlib.resources import files

NAMES_FILE = "species_names.csv"
# A domestic form is not the wild species, so it never rolls up.
GROUP_NAME = re.compile(r"(?P<species>.+?) \((?![^()]*Domestic)[^()]+\)")


class SpeciesNamesError(ValueError):
    """The species name mapping file is malformed."""

    def __init__(self, detail: str) -> None:
        super().__init__(f"{NAMES_FILE}: {detail}")
        self.detail = detail


def load_current_names() -> dict[str, str]:
    """Reported common name to current name, from the committed mapping file."""
    text = files("cbc_forecast.cbc_results").joinpath(NAMES_FILE).read_text(encoding="utf-8")
    rows = list(csv.DictReader(text.splitlines()))
    if rows and set(rows[0]) != {"reported_name", "current_name"}:
        raise SpeciesNamesError(f"unexpected columns {sorted(rows[0])}")
    names: dict[str, str] = {}
    for row in rows:
        reported, current = row["reported_name"].strip(), row["current_name"].strip()
        if not reported or not current:
            raise SpeciesNamesError(f"empty name in row {row}")
        if names.setdefault(reported, current) != current:
            raise SpeciesNamesError(f"{reported!r} maps to two names")
    return names


def current_name(reported: str, current_names: Mapping[str, str]) -> str | None:
    """The reported name's current name; None when it is not mapped.

    An unmapped subspecies group such as "Dark-eyed Junco (Slate-colored)" takes the current
    name of the species it names; a domestic form such as "Mallard (Domestic type)" doesn't.
    """
    if reported in current_names:
        return current_names[reported]
    group = GROUP_NAME.fullmatch(reported)
    return None if group is None else current_names.get(group["species"])
