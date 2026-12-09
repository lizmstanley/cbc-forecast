import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from importlib.resources import files
from types import MappingProxyType

OUTLOOKS_FILE = "irruption_outlooks.json"
SOURCE = "Finch Research Network"
CREDIT = f"Irruption outlook summarized from the {SOURCE} (https://finchnetwork.org)"


class Direction(StrEnum):
    EXPECTED_IN = "expected in"
    EXPECTED_SCARCE = "expected scarce"


@dataclass(frozen=True)
class Link:
    title: str
    url: str


@dataclass(frozen=True)
class IrruptionOutlook:
    """One season's finch and irruption outlook for Minnesota, summarized in our own words.

    `directions` holds only the species the outlook calls clearly one way for Minnesota.
    """

    links: tuple[Link, ...]
    summary: str
    directions: Mapping[str, Direction]


def load_outlook(count_year: int) -> IrruptionOutlook | None:
    """@returns: None when the season has no entry.
    @throws ValueError: a species direction is not one of `Direction`.
    """
    text = files("cbc_forecast.forecast").joinpath(OUTLOOKS_FILE).read_text(encoding="utf-8")
    entry = json.loads(text).get(str(count_year))
    if entry is None:
        return None
    return IrruptionOutlook(
        links=tuple(Link(link["title"], link["url"]) for link in entry["links"]),
        summary=entry["summary"],
        directions=MappingProxyType(
            {name: Direction(value) for name, value in entry["species"].items()}
        ),
    )
