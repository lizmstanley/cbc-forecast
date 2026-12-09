import csv
from importlib.resources import files

NAMES_FILE = "species_names.csv"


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
