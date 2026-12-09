from dataclasses import dataclass
from enum import StrEnum

from cbc_forecast.forecast.choose import ChanceSource


class Band(StrEnum):
    LIKELY = "likely"
    POSSIBLE = "possible"
    LONG_SHOT = "long_shot"
    UNLIKELY = "unlikely"


BAND_FLOORS = ((Band.LIKELY, 0.7), (Band.POSSIBLE, 0.3), (Band.LONG_SHOT, 0.05))


@dataclass(frozen=True)
class SpeciesForecast:
    """A species' chance, and its chance from the model version without weather, which equals
    `chance` unless `source` is the weather version."""

    species: str
    chance: float
    source: ChanceSource
    chance_without_weather: float

    @property
    def band(self) -> Band:
        return next((band for band, floor in BAND_FLOORS if self.chance >= floor), Band.UNLIKELY)
