import json
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from datetime import date
from enum import Enum
from pathlib import Path
from types import NoneType, UnionType
from typing import Any, cast, get_args, get_origin, get_type_hints

from cbc_forecast.cbc_results.pages import MouStatus
from cbc_forecast.circle import AudubonResults, MouResults
from cbc_forecast.forecast.choose import Selection, TotalCheck
from cbc_forecast.forecast.data import Circle
from cbc_forecast.forecast.discussion import WATER_GROUPS, FoundHistory, PastCounts
from cbc_forecast.forecast.numbers import StoredNumbers
from cbc_forecast.model.candidates import Candidate
from cbc_forecast.model.fit import ChanceVersion, ValueRange
from cbc_forecast.model.permutation import MeasureTest
from cbc_forecast.pooled.forecast_model import PooledModel
from cbc_forecast.pooled.table import SHARED_TERMS

# A new format makes `run` refit, since the stored fit inputs name it.
FORMAT = 12
# Format 11 is format 12 with the number when found from a fit that could fall below the number
# over every count and without the added candidates' ranges or the pooled found-only fit; it
# reads as format 10 does, with no number when found and no candidate held to a range, until a
# refit. Format 10 is format 11 without the number fit on found counts.
# Format 9 is format 10 with raw group totals by freezing third, read as none until a refit.
# Format 8 is format 9 without each pooled species' adjusted p-values, format 7 is format 8 with
# the pooled model's terms always `SHARED_TERMS`, format 6 is format 7 without the pooled model's
# water ice estimate, format 5 is format 6 with every test family at 999 shuffles, and format 4
# is format 5 without the pooled model, so the daily forecast reads all six.
UNRAISED_WHEN_FOUND_FORMAT = 11
WITHOUT_WHEN_FOUND_FORMAT = 10
RAW_TOTALS_FORMAT = 9
WITHOUT_P_VALUES_FORMAT = 8
WITHOUT_TERMS_FORMAT = 7
WITHOUT_ICE_FORMATS = (6, 5)
EARLIER_FORMAT = 4
READABLE_FORMATS = (
    FORMAT,
    UNRAISED_WHEN_FOUND_FORMAT,
    WITHOUT_WHEN_FOUND_FORMAT,
    RAW_TOTALS_FORMAT,
    WITHOUT_P_VALUES_FORMAT,
    WITHOUT_TERMS_FORMAT,
    *WITHOUT_ICE_FORMATS,
    EARLIER_FORMAT,
)


class ModelYearError(ValueError):
    """The model's past-count summaries don't cover the count's year: a count was fitted at or
    after it."""

    def __init__(self, count_year: int, last_count_year: int) -> None:
        super().__init__(
            f"forecast: the model forecasts counts after {last_count_year}, not {count_year}"
        )
        self.count_year = count_year
        self.last_count_year = last_count_year


class ModelCircleError(ValueError):
    """The model file was fitted for another circle than the settings name."""

    def __init__(self, path: Path, fitted_for: str, settings: str) -> None:
        super().__init__(
            f"forecast: model file {path} is for circle {fitted_for}, not {settings};"
            " pass the matching --circle or --model"
        )
        self.path = path
        self.fitted_for = fitted_for
        self.settings = settings


class ModelFileError(ValueError):
    def __init__(self, path: Path, reason: str) -> None:
        super().__init__(f"model file {path}: {reason}")
        self.path = path
        self.reason = reason


class ModelFormatError(ModelFileError):
    """The model file is JSON in a format this version can't read: an older fit, or a newer
    one than this version knows.

    @param found: the file's format; None when it names none.
    """

    def __init__(self, path: Path, found: object) -> None:
        super().__init__(path, f"is format {found}, not {FORMAT}; run fit-model again")
        self.found = found


@dataclass(frozen=True)
class StoredChances:
    """The chance model versions' fitted values and how the permutation tests combine them.

    @param recent: each fitted species' found rate over the counts before the year.
    """

    weather: ChanceVersion
    without_weather: ChanceVersion
    with_candidates: Mapping[str, tuple[ChanceVersion, ...]]
    selection: Selection
    total_check: TotalCheck
    recent: Mapping[str, float]


@dataclass(frozen=True)
class AddedCandidate:
    """A candidate the selection added: to how many species' chances and numbers."""

    candidate: Candidate
    chance_species: int
    number_species: int


@dataclass(frozen=True)
class Counters:
    """Counters on the past counts with complete weather, and the default for this year.

    @param recent: the mean over the last 5 counts with counters, rounded; None without any.
    """

    past_counts: int
    past_low: int
    past_high: int
    past_average: float
    recent: int | None


@dataclass(frozen=True)
class ForecastModel:
    """Everything a forecast needs from the circle's counts, as derived values only.

    @param for_year: the summaries cover the counts before this count year.
    @param last_count_year: the latest count fitted.
    @param labels: each candidate's words, by name.
    @param history_average: the mean species total over the history before `for_year`.
    @param past_discharges: each gauge's discharge on past count days, by site.
    @param mou_statuses: each species' latest MOU mark; empty when the circle has none.
    @param recent_effort: each effort measure's mean over the last 5 counts before `for_year`
        with a value, by name; a measure no such count has is absent.
    @param candidate_ranges: each added candidate's range over the fitted counts, by name; a
        forecast value outside it takes the nearer end. Empty in a model file from before they
        were kept.
    @param pooled: the pooled fit, when `pooled-fit` found it beats the version without
        weather with forecast stand-ins; None for the current model alone.
    """

    for_year: int
    last_count_year: int
    chances: StoredChances
    numbers: StoredNumbers
    group_totals: tuple[MeasureTest, ...]
    labels: Mapping[str, str]
    added: tuple[AddedCandidate, ...]
    history_average: float
    counters: Counters
    past: PastCounts
    found: FoundHistory
    past_discharges: Mapping[str, tuple[float, ...]]
    mou_statuses: Mapping[str, MouStatus]
    recent_effort: Mapping[str, float]
    candidate_ranges: Mapping[str, ValueRange]
    pooled: PooledModel | None = None

    def check_covers(self, count_year: int) -> None:
        """@throws ModelYearError: a fitted count falls between `for_year` and the count's
        year, or the count is before `for_year`."""
        later = self.last_count_year < self.for_year <= count_year
        if count_year != self.for_year and not later:
            raise ModelYearError(count_year, self.last_count_year)


@dataclass(frozen=True)
class ModelFile:
    """@param results: the circle's results identity in its settings, as `results_key` gives
    it."""

    results: str
    circle: Circle
    model: ForecastModel

    def check_circle(self, path: Path, results: MouResults | AudubonResults) -> None:
        """@throws ModelCircleError: the settings name another circle."""
        if self.results != results_key(results):
            raise ModelCircleError(path, self.results, results_key(results))


def results_key(results: MouResults | AudubonResults) -> str:
    if isinstance(results, MouResults):
        return f"mou:{results.circle_id}"
    return f"audubon:{results.code}"


def write_model_file(path: Path, model_file: ModelFile) -> None:
    """Sorted and indented, so a refit's changes read as a diff."""
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "format": FORMAT,
        "results": model_file.results,
        "circle": _encode(model_file.circle),
        "model": _encode(model_file.model),
    }
    path.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def read_model_file(path: Path) -> ModelFile:
    """@throws ModelFormatError: the file is JSON in another format.
    @throws ModelFileError: the file is missing, isn't JSON, or a field is missing or of the
        wrong type."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as err:
        raise ModelFileError(path, str(err)) from err
    if not isinstance(document, dict):
        raise ModelFileError(path, "is not a JSON object")
    if document.get("format") not in READABLE_FORMATS:
        raise ModelFormatError(path, document.get("format"))
    if set(document) != {"format", "results", "circle", "model"}:
        raise ModelFileError(path, f"has sections {sorted(document)}")
    model = document["model"]
    if document["format"] == EARLIER_FORMAT and isinstance(model, dict):
        document["model"] = model | {"pooled": None}
    if (
        document["format"] in (WITHOUT_TERMS_FORMAT, *WITHOUT_ICE_FORMATS)
        and isinstance(model, dict)
        and isinstance(pooled := model.get("pooled"), dict)
    ):
        # Formats before 7 have no ice estimate; a format 7 file's own replaces the empty one.
        document["model"] = model | {"pooled": {"ice": {}} | pooled | {"terms": list(SHARED_TERMS)}}
    if (
        document["format"]
        not in (FORMAT, UNRAISED_WHEN_FOUND_FORMAT, WITHOUT_WHEN_FOUND_FORMAT, RAW_TOTALS_FORMAT)
        and isinstance(model := document["model"], dict)
        and isinstance(pooled := model.get("pooled"), dict)
    ):
        document["model"] = model | {"pooled": pooled | _without_p_values(pooled)}
    if (
        document["format"] not in (FORMAT, UNRAISED_WHEN_FOUND_FORMAT, WITHOUT_WHEN_FOUND_FORMAT)
        and isinstance(model := document["model"], dict)
        and isinstance(past := model.get("past"), dict)
    ):
        document["model"] = model | {"past": past | {"totals": {g: {} for g in WATER_GROUPS}}}
    if (
        document["format"] != FORMAT
        and isinstance(model := document["model"], dict)
        and isinstance(numbers := model.get("numbers"), dict)
    ):
        pooled = model.get("pooled")
        document["model"] = model | {
            "numbers": numbers | {"when_found": None},
            "candidate_ranges": {},
            "pooled": pooled | {"when_found": None} if isinstance(pooled, dict) else pooled,
        }
    return ModelFile(
        cast(str, _decode(str, document["results"], path, "results")),
        cast(Circle, _decode(Circle, document["circle"], path, "circle")),
        cast(ForecastModel, _decode(ForecastModel, document["model"], path, "model")),
    )


def _without_p_values(pooled: dict[str, Any]) -> dict[str, Any]:
    """Each family's species with no adjusted p-values, as files before format 9 kept."""
    return {
        name: family
        | {
            "species": {
                species: fitted | {"adjusted_p_values": {}} if isinstance(fitted, dict) else fitted
                for species, fitted in family["species"].items()
            }
        }
        for name in ("chances", "numbers")
        if isinstance(family := pooled.get(name), dict) and isinstance(family.get("species"), dict)
    }


def _encode(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _encode(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {_encode(key): _encode(item) for key, item in value.items()}
    if isinstance(value, frozenset):
        return sorted(str(_encode(item)) for item in value)
    if isinstance(value, tuple):
        return [_encode(item) for item in value]
    return value


# A type expression such as `tuple[float, ...]` has no static type to annotate `kind` with.
def _decode(kind: Any, value: object, path: Path, at: str) -> object:
    """The value as `kind`, built from its JSON form.

    @throws ModelFileError: the value doesn't fit `kind`.
    """
    origin, args = get_origin(kind), get_args(kind)
    if isinstance(kind, UnionType):
        return _decode_optional(args, value, path, at)
    if is_dataclass(kind):
        return _decode_dataclass(kind, value, path, at)
    if origin is tuple and len(args) == 2 and args[1] is Ellipsis:
        items = _list(value, path, at)
        return tuple(_decode(args[0], item, path, f"{at}[{i}]") for i, item in enumerate(items))
    if origin is frozenset:
        return frozenset(_decode(args[0], item, path, at) for item in _list(value, path, at))
    if origin is Mapping:
        if not isinstance(value, dict):
            raise ModelFileError(path, f"{at} is not an object")
        return {
            _decode(args[0], key, path, at): _decode(args[1], item, path, f"{at}.{key}")
            for key, item in value.items()
        }
    if isinstance(kind, type) and issubclass(kind, Enum):
        try:
            return kind(value)
        except ValueError as err:
            raise ModelFileError(path, f"{at} is not of type {kind.__name__}") from err
    return _decode_scalar(kind, value, path, at)


def _decode_optional(args: tuple[Any, ...], value: object, path: Path, at: str) -> object:
    present = [a for a in args if a is not NoneType]
    if value is None and NoneType in args:
        return None
    if len(present) != 1:
        raise ModelFileError(path, f"{at} has an unsupported type")
    return _decode(present[0], value, path, at)


def _decode_dataclass(kind: Any, value: object, path: Path, at: str) -> object:
    if not isinstance(value, dict):
        raise ModelFileError(path, f"{at} is not an object")
    names = [f.name for f in fields(kind)]
    if set(value) != set(names):
        raise ModelFileError(path, f"{at} has fields {sorted(value)}, not {sorted(names)}")
    hints = get_type_hints(kind)
    return kind(**{name: _decode(hints[name], value[name], path, f"{at}.{name}") for name in names})


def _decode_scalar(kind: Any, value: object, path: Path, at: str) -> object:
    if kind is bool and isinstance(value, bool):
        return value
    if kind is int and isinstance(value, int) and not isinstance(value, bool):
        return value
    if kind is float and isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    if kind is str and isinstance(value, str):
        return value
    if kind is date and isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError as err:
            raise ModelFileError(path, f"{at} is not a date") from err
    raise ModelFileError(path, f"{at} is not of type {getattr(kind, '__name__', kind)}")


def _list(value: object, path: Path, at: str) -> list[object]:
    if not isinstance(value, list):
        raise ModelFileError(path, f"{at} is not a list")
    return value
