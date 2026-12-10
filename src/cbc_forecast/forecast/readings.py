from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Protocol

import psycopg

from cbc_forecast.airport_weather.iem import Window
from cbc_forecast.circle import AirportStations, CircleSettings
from cbc_forecast.forecast.count_day import Observed
from cbc_forecast.forecast.data import Circle, inside_circle, load_observed
from cbc_forecast.forecast.ebird import Sighting
from cbc_forecast.model.candidates import load_forecast_values
from cbc_forecast.rivers.load import LatestDischarge, latest_discharge
from cbc_forecast.rivers.usgs import Gauge


class Readings(Protocol):
    """The public readings a forecast reads for its count's window."""

    def observed(self, stations: AirportStations, window: Window, today: date) -> Observed:
        """@raises NoSnowDepthError: the daily record has no snow depth in the span."""
        ...

    def inside_circle(self, circle: Circle, sightings: Sequence[Sighting]) -> list[Sighting]: ...

    def latest_discharge(
        self, gauges: Sequence[Gauge], window: Window, past: Mapping[str, tuple[float, ...]]
    ) -> tuple[LatestDischarge, ...]: ...

    def forecast_values(
        self, settings: CircleSettings, first_day: date, count_date: date
    ) -> dict[str, float]: ...


@dataclass(frozen=True)
class DatabaseReadings:
    """The readings stored in the database."""

    conn: psycopg.Connection

    def observed(self, stations: AirportStations, window: Window, today: date) -> Observed:
        return load_observed(self.conn, stations, window, today)

    def inside_circle(self, circle: Circle, sightings: Sequence[Sighting]) -> list[Sighting]:
        return inside_circle(self.conn, circle, sightings)

    def latest_discharge(
        self, gauges: Sequence[Gauge], window: Window, past: Mapping[str, tuple[float, ...]]
    ) -> tuple[LatestDischarge, ...]:
        return latest_discharge(self.conn, gauges, window, past)

    def forecast_values(
        self, settings: CircleSettings, first_day: date, count_date: date
    ) -> dict[str, float]:
        return load_forecast_values(self.conn, settings, first_day, count_date)
