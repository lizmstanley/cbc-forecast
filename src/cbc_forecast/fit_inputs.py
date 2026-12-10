"""What a model file was fitted from, kept next to it so `run` refits only when that changes."""

import dataclasses
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from cbc_forecast.forecast.model_file import FORMAT


@dataclass(frozen=True)
class FitInputs:
    """Content hashes, not timestamps, since copying a file changes its timestamp.

    @param supplements_sha256: each report files supplement, in the settings' order.
    @param model_format: the model file format, so a version that reads another format refits.
    @param accessed_on: the citation's date accessed, YYYY-MM-DD, which the model file carries;
        None when the download gives none.
    """

    download_sha256: str
    settings_sha256: str
    supplements_sha256: tuple[str, ...]
    model_format: int
    accessed_on: str | None


def fit_inputs(
    download: Path, settings: Path, supplements: Sequence[Path], accessed_on: date | None
) -> FitInputs:
    """@param download: the Audubon download, a zip or its unzipped folder.
    @param supplements: the report files supplements' paths, each a file or folder.
    @param accessed_on: the date the citation gives; None when the download gives none.
    """
    return FitInputs(
        _tree_sha256(download),
        _file_sha256(settings),
        tuple(_tree_sha256(s) for s in supplements),
        FORMAT,
        None if accessed_on is None else accessed_on.isoformat(),
    )


def inputs_path(model: Path) -> Path:
    return model.with_suffix(".inputs.json")


def stored_fit_inputs(model: Path) -> FitInputs | None:
    """The inputs written with the model file, or None when either file is missing or the
    inputs file does not read as written."""
    if not model.is_file():
        return None
    try:
        stored = json.loads(inputs_path(model).read_text(encoding="utf-8"))
        return FitInputs(
            stored["download_sha256"],
            stored["settings_sha256"],
            tuple(stored["supplements_sha256"]),
            stored["model_format"],
            stored["accessed_on"],
        )
    except OSError, ValueError, TypeError, LookupError:
        return None


def write_fit_inputs(model: Path, inputs: FitInputs) -> None:
    inputs_path(model).write_text(
        json.dumps(dataclasses.asdict(inputs), indent=2) + "\n", encoding="utf-8"
    )


def _file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _tree_sha256(path: Path) -> str:
    """A file's hash, or for a folder, the hash of each file's relative path and hash."""
    if not path.is_dir():
        return _file_sha256(path)
    digest = hashlib.sha256()
    for file in sorted(p for p in path.rglob("*") if p.is_file()):
        digest.update(f"{file.relative_to(path).as_posix()}\0{_file_sha256(file)}\n".encode())
    return digest.hexdigest()
