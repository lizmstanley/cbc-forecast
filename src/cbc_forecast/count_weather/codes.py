import csv
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from importlib.resources import files

CODES_FILE = "weather_codes.csv"


class CodeField(StrEnum):
    ICE = "ice"
    CLOUD = "cloud"
    PRECIPITATION = "precipitation"
    WIND_DIRECTION = "wind_direction"


class WeatherCodesError(ValueError):
    """The weather code mapping file is malformed."""

    def __init__(self, detail: str) -> None:
        super().__init__(f"{CODES_FILE}: {detail}")
        self.detail = detail


class UnknownWeatherCodeError(ValueError):
    """A published weather value has no entry in the code mapping file."""

    def __init__(self, year: int, field: CodeField, code: str) -> None:
        super().__init__(
            f"MOU weather for {year}: unknown {field} code {code!r}; add it to {CODES_FILE}"
        )
        self.year = year
        self.field = field
        self.code = code


@dataclass(frozen=True)
class WeatherCodes:
    """Published code to stored value, per field; a value of None means not recorded."""

    by_field: Mapping[CodeField, Mapping[str, str | None]]

    def normalize(self, field: CodeField, text: str, year: int) -> str | None:
        """The stored value for a published code, matched without case.

        @returns: None for a blank cell or a code that means not recorded.
        @raises UnknownWeatherCodeError: the code is not in the mapping file.
        """
        code = text.strip().lower()
        if not code:
            return None
        mapping = self.by_field[field]
        if code not in mapping:
            raise UnknownWeatherCodeError(year, field, text.strip())
        return mapping[code]


def load_weather_codes() -> WeatherCodes:
    text = files("cbc_forecast.count_weather").joinpath(CODES_FILE).read_text(encoding="utf-8")
    rows = list(csv.DictReader(text.splitlines()))
    if rows and set(rows[0]) != {"field", "code", "value"}:
        raise WeatherCodesError(f"unexpected columns {sorted(rows[0])}")
    by_field: dict[CodeField, dict[str, str | None]] = {field: {} for field in CodeField}
    for row in rows:
        field_name, code, value = row["field"].strip(), row["code"].strip(), row["value"].strip()
        if field_name not in CodeField:
            raise WeatherCodesError(f"unknown field in row {row}")
        if not code or code != code.lower():
            raise WeatherCodesError(f"code must be non-empty lowercase in row {row}")
        mapping = by_field[CodeField(field_name)]
        if code in mapping:
            raise WeatherCodesError(f"{field_name} code {code!r} listed twice")
        mapping[code] = value or None
    return WeatherCodes(by_field)
