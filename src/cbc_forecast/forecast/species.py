from dataclasses import dataclass
from enum import StrEnum

from cbc_forecast.forecast.choose import ChanceSource
from cbc_forecast.forecast.numbers import NumberForecast


class Band(StrEnum):
    LIKELY = "likely"
    POSSIBLE = "possible"
    LONG_SHOT = "long_shot"
    UNLIKELY = "unlikely"


BAND_FLOORS = ((Band.LIKELY, 0.7), (Band.POSSIBLE, 0.3), (Band.LONG_SHOT, 0.05))


@dataclass(frozen=True)
class SpeciesForecast:
    """A species' chance, its chance from its version before any added measure, and its chance
    from the model version without weather.

    @param version_chance: equals `chance` unless a measure was added.
    @param chance_without_weather: equals `version_chance` unless `source` is the weather
        version or the pooled fit.
    @param added_input: the candidate measure added to the species' version, when its value
        was available.
    @param number: the number seen on count day, for species seen often enough to model it.
    """

    species: str
    chance: float
    source: ChanceSource
    version_chance: float
    chance_without_weather: float
    added_input: str | None = None
    number: NumberForecast | None = None

    @property
    def band(self) -> Band:
        return next((band for band, floor in BAND_FLOORS if self.chance >= floor), Band.UNLIKELY)
