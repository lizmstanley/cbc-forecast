#!/usr/bin/env python3
"""Validate Audubon downloads, circle TOML settings, and species groups for cbc-forecast."""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

REQUIRED_AUDUBON_SUFFIXES = (
    "_CBC_Circle_Species_Report.csv",
    "_CBC_Effort_Summary_Report.csv",
    "_CBC_Effort_Many_Types_Report.csv",
    "_CBC_Weather_Report.csv",
)

VALID_SPECIES_GROUPS = frozenset(
    {
        "finches and irruptives",
        "ground feeders",
        "gulls",
        "other",
        "owls",
        "raptors",
        "waterfowl",
        "woodpeckers",
    }
)


def _is_gitignored(path: Path) -> bool | None:
    git_bin = shutil.which("git")
    if git_bin is None:
        return None
    resolved = path.resolve()
    cwd = resolved if resolved.is_dir() else resolved.parent
    try:
        res = subprocess.run(  # noqa: S603
            [git_bin, "-C", str(cwd), "check-ignore", "-q", str(resolved)],
            check=False,
            capture_output=True,
        )
    except OSError:
        return None
    if res.returncode == 0:
        return True
    if res.returncode == 1:
        return False
    return None


def _inspect_effort_stream(
    text_stream: io.TextIOBase,
    target: str | None,
) -> tuple[int, str | None, bool, int]:
    circles: set[str] = set()
    target_years: set[int] = set()
    target_name: str | None = None
    reader = csv.reader(text_stream)
    next(reader, None)
    for row in reader:
        if len(row) < 4:
            continue
        code = row[1].strip().upper()
        if not code:
            continue
        circles.add(code)
        if target and code == target:
            if target_name is None and row[2].strip():
                target_name = row[2].strip()
            with contextlib.suppress(ValueError):
                target_years.add(int(row[3]))
    return len(circles), target_name, bool(target and target in circles), len(target_years)


def check_audubon_data(data_path: Path, circle_code: str | None) -> dict[str, object]:
    if not data_path.exists():
        return {"ok": False, "error": f"Path not found: {data_path}"}

    target = circle_code.strip().upper() if circle_code else None
    is_zip = data_path.is_file() and data_path.suffix.lower() == ".zip"
    found: dict[str, str] = {}
    missing: list[str] = []

    if is_zip:
        try:
            zf = zipfile.ZipFile(data_path)
        except zipfile.BadZipFile as err:
            return {"ok": False, "error": f"Invalid zip archive: {err}"}
        with zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]
            for suffix in REQUIRED_AUDUBON_SUFFIXES:
                match = next((n for n in names if n.endswith(suffix)), None)
                if match is None:
                    missing.append(f"*{suffix}")
                else:
                    found[f"*{suffix}"] = match
            result: dict[str, object] = {
                "ok": len(missing) == 0,
                "kind": "zip",
                "needs_accessed_on": False,
                "gitignored": _is_gitignored(data_path),
                "found_files": found,
                "missing_patterns": missing,
            }
            if missing:
                return result
            with zf.open(found["*_CBC_Circle_Species_Report.csv"]) as raw_sp:
                header_line = raw_sp.readline().decode("utf-8-sig", errors="replace")
            sp_header = next(csv.reader([header_line]), [])
            missing_cols = sorted(
                {"abbrev", "latitude", "longitude", "count_yr", "com_name"}
                - {c.strip().lower() for c in sp_header}
            )
            if missing_cols:
                result["ok"] = False
                result["missing_species_columns"] = missing_cols
                return result
            with (
                zf.open(found["*_CBC_Effort_Summary_Report.csv"]) as raw_eff,
                io.TextIOWrapper(raw_eff, encoding="utf-8-sig", errors="replace") as txt,
            ):
                total_circles, target_name, target_found, target_years = _inspect_effort_stream(
                    txt, target
                )
    elif data_path.is_dir():
        for suffix in REQUIRED_AUDUBON_SUFFIXES:
            match = next(data_path.glob(f"*{suffix}"), None)
            if match is None:
                missing.append(f"*{suffix}")
            else:
                found[f"*{suffix}"] = match.name
        result = {
            "ok": len(missing) == 0,
            "kind": "directory",
            "needs_accessed_on": True,
            "gitignored": _is_gitignored(data_path),
            "found_files": found,
            "missing_patterns": missing,
        }
        if missing:
            return result
        sp_file = data_path / found["*_CBC_Circle_Species_Report.csv"]
        with sp_file.open(encoding="utf-8-sig", errors="replace") as f:
            sp_header = next(csv.reader([f.readline()]), [])
        missing_cols = sorted(
            {"abbrev", "latitude", "longitude", "count_yr", "com_name"}
            - {c.strip().lower() for c in sp_header}
        )
        if missing_cols:
            result["ok"] = False
            result["missing_species_columns"] = missing_cols
            return result
        eff_file = data_path / found["*_CBC_Effort_Summary_Report.csv"]
        with eff_file.open(encoding="utf-8-sig", errors="replace") as f:
            total_circles, target_name, target_found, target_years = _inspect_effort_stream(
                f, target
            )
    else:
        return {"ok": False, "error": f"Expected a .zip archive or folder: {data_path}"}

    result["total_circles"] = total_circles
    if target:
        result["target_circle"] = target
        result["target_name"] = target_name
        result["target_found"] = target_found
        result["target_count_years"] = target_years
        if not target_found:
            result["ok"] = False
    return result


def check_circle_toml(toml_path: Path) -> dict[str, object]:
    if not toml_path.exists():
        return {"ok": False, "error": f"File not found: {toml_path}"}
    try:
        raw = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as err:
        return {"ok": False, "error": f"Invalid TOML: {err}"}

    issues: list[str] = []
    if not isinstance(raw.get("time_zone"), str) or not raw["time_zone"].strip():
        issues.append("missing time_zone")
    center = raw.get("center")
    if not isinstance(center, dict) or "lat" not in center or "lon" not in center:
        issues.append("missing [center] lat/lon")
    if "audubon_download" not in raw and "results" not in raw:
        issues.append("missing [audubon_download] or [results]")
    if "airport_weather" not in raw:
        issues.append("missing [airport_weather]")

    aud = raw.get("audubon_download")
    data_exists: bool | None = None
    if isinstance(aud, dict):
        raw_path = aud.get("path")
        if isinstance(raw_path, str):
            base = toml_path.resolve().parent.parent
            p = Path(raw_path).expanduser()
            resolved = p if p.is_absolute() else (base / p).resolve()
            data_exists = resolved.exists()
            if resolved.is_dir() and not aud.get("accessed_on"):
                issues.append("unzipped audubon_download folder requires accessed_on date")
        else:
            issues.append("audubon_download missing path")

    optional_present = [
        k for k in ("north_snow", "lake_ice", "rivers", "supplement", "expected_effort") if k in raw
    ]
    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "audubon_data_exists": data_exists,
        "optional_sections": optional_present,
    }


def check_species_groups(csv_path: Path) -> dict[str, object]:
    if not csv_path.exists():
        return {"ok": False, "error": f"File not found: {csv_path}"}
    seen: set[str] = set()
    duplicates: list[str] = []
    invalid_groups: list[dict[str, str]] = []
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sp = (row.get("species") or "").strip()
            grp = (row.get("group") or "").strip()
            if sp in seen:
                duplicates.append(sp)
            seen.add(sp)
            if grp not in VALID_SPECIES_GROUPS:
                invalid_groups.append({"species": sp, "group": grp})
    return {
        "ok": len(duplicates) == 0 and len(invalid_groups) == 0,
        "species_count": len(seen),
        "duplicates": duplicates,
        "invalid_groups": invalid_groups,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate cbc-forecast circle setup inputs.")
    parser.add_argument("--data", type=Path, help="Audubon CBC .zip archive or unzipped folder.")
    parser.add_argument("--circle", type=str, help="Audubon CBC circle code (e.g., MNBL).")
    parser.add_argument("--toml", type=Path, help="Path to circles/<name>.toml.")
    parser.add_argument(
        "--check-species-groups",
        action="store_true",
        help="Validate src/cbc_forecast/model/species_groups.csv.",
    )
    args = parser.parse_args(argv)

    report: dict[str, object] = {}
    if args.data:
        report["audubon"] = check_audubon_data(args.data, args.circle)
    if args.toml:
        report["toml"] = check_circle_toml(args.toml)
    if args.check_species_groups:
        csv_path = Path("src/cbc_forecast/model/species_groups.csv")
        report["species_groups"] = check_species_groups(csv_path)

    if not report:
        parser.error("Provide at least one of --data, --toml, or --check-species-groups.")
        return 2

    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    all_ok = all(bool(v.get("ok")) for v in report.values() if isinstance(v, dict))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
