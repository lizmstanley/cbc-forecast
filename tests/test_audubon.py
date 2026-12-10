import os
import shutil
import time
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from cbc_forecast.cbc_results.audubon import (
    AudubonFileError,
    AudubonResultsError,
    read_audubon_files,
    read_table,
)
from cbc_forecast.cbc_results.load import AudubonCircle, SpeciesCount
from cbc_forecast.cbc_results.names import load_current_names

FIXTURES = Path(__file__).parent / "fixtures" / "audubon"
COUNT_REPORT = FIXTURES / "count_report.csv"
SPECIES_REPORT = FIXTURES / "species_report.csv"
EFFORT_REPORT = FIXTURES / "effort_report.csv"
NAMES = load_current_names()
COUNT_HEADER = "COUNT NAME,COUNT CODE,YEAR,COUNT DATE,NUM. PARTICIPANTS,NUM. HOURS,SPECIES,NUMBER\n"
SPECIES_HEADER = "ABBREV,NAME,COUNT_YR,CNT_DT,COM_NAME,HOW_MANY\n"
EFFORT_HEADER = "ABBREV,COUNT_YR,FIELD_COUNTERS,HOURS\n"


def _write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_count_report_loads_each_count_with_its_effort_and_mapped_names() -> None:
    results = read_audubon_files([COUNT_REPORT], NAMES)

    assert results.circle == AudubonCircle("ZZEX")
    assert results.name == "Example Lake Area"
    assert [
        (c.count_number, c.count_year, c.count_date, c.participants, c.party_hours)
        for c in results.counts
    ] == [
        (124, 2023, date(2023, 12, 16), 31, Decimal("62.5")),
        (125, 2024, date(2024, 12, 14), None, None),
        (126, 2025, date(2026, 1, 2), 28, Decimal(70)),
    ]
    first = results.counts[0]
    # Smew's row has no number, so it was not found and loads no row.
    assert first.species == (
        SpeciesCount("Canada Goose", "Branta canadensis", "Canada Goose", 1204, False, None, None),
        SpeciesCount(
            "Herring Gull", "Larus argentatus", "American Herring Gull", None, True, None, None
        ),
    )
    assert [(s.reported_name, s.species) for s in results.counts[1].species] == [
        ("Canada Goose", "Canada Goose"),
        ("Common Redpoll", "Redpoll"),
        ("gull sp.", "gull sp."),
    ]
    assert results.unmapped_names == {"Made-up Warbler"}


def test_raw_reports_sum_party_hours_over_each_transportation_row() -> None:
    results = read_audubon_files([SPECIES_REPORT, EFFORT_REPORT], NAMES)

    assert results.name == "Example Lake"
    assert [
        (c.count_year, c.count_date, c.participants, c.party_hours) for c in results.counts
    ] == [
        (2023, date(2023, 12, 16), 31, Decimal("62.5")),
        (2024, date(2024, 12, 14), None, None),
    ]
    assert [
        (s.reported_name, s.scientific_name, s.species, s.number_seen, s.is_count_week)
        for s in results.counts[0].species
    ] == [
        ("Canada Goose", None, "Canada Goose", 1204, False),
        ("Bald Eagle", None, "Bald Eagle", 5, False),
        ("Thayer's Gull", None, "Iceland Gull", None, True),
    ]


def test_report_files_are_dated_by_the_newest_file(tmp_path: Path) -> None:
    paths = [Path(shutil.copy(p, tmp_path)) for p in (SPECIES_REPORT, EFFORT_REPORT)]
    for path, day in zip(paths, (9, 4), strict=True):
        changed = time.mktime((2026, 2, day, 12, 0, 0, 0, 0, -1))
        os.utime(path, (changed, changed))

    assert read_audubon_files(paths, NAMES).accessed_on == date(2026, 2, 9)


def test_species_report_alone_loads_without_participants() -> None:
    results = read_audubon_files([SPECIES_REPORT], NAMES)

    assert [(c.participants, c.party_hours) for c in results.counts] == [(None, None)] * 2


def test_table_keeps_only_the_columns_it_reads() -> None:
    table = read_table(COUNT_REPORT)

    assert table.rows[0].number == 5
    assert "COMPILER S" not in table.rows[0].cells
    assert set(table.rows[0].cells) == {
        "COUNT NAME",
        "COUNT CODE",
        "YEAR",
        "COUNT DATE",
        "NUM PARTICIPANTS",
        "NUM HOURS",
        "SPECIES",
        "NUMBER",
    }


def test_windows_1252_file_decodes(tmp_path: Path) -> None:
    path = tmp_path / "species.csv"
    path.write_bytes(
        (SPECIES_HEADER + "ZZEX,Example Lake,124,12/16/2023,Le Conte\u2019s Sparrow,1\n").encode(
            "cp1252"
        )
    )

    results = read_audubon_files([path], NAMES)

    assert results.counts[0].species[0].reported_name == "Le Conte’s Sparrow"


def test_a_file_passed_twice_stops_the_load() -> None:
    with pytest.raises(AudubonResultsError, match="a file is passed more than once"):
        read_audubon_files([SPECIES_REPORT, EFFORT_REPORT, EFFORT_REPORT], NAMES)


def test_count_whose_rows_report_no_number_is_left_out(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "species.csv",
        SPECIES_HEADER
        + "ZZEX,Example Lake,124,12/16/2023,Smew,\n"
        + "ZZEX,Example Lake,125,12/14/2024,Smew,2\n",
    )

    results = read_audubon_files([path], NAMES)

    assert [c.count_number for c in results.counts] == [125]


@pytest.mark.parametrize(
    ("files", "message"),
    [
        pytest.param(
            {"a.csv": "ABBREV,NAME,COUNT_YR\nZZEX,Example Lake,124\n"},
            "no header row with the columns of a report",
            id="no-known-header",
        ),
        pytest.param(
            {
                "a.csv": SPECIES_HEADER
                + "ZZEX,Example Lake,124,,Smew,1\n"
                + "ZZEY,Other Lake,124,,Smew,1\n"
            },
            r"rows for circles \['ZZEX', 'ZZEY'\]",
            id="two-circles",
        ),
        pytest.param(
            {
                "a.csv": SPECIES_HEADER + "ZZEX,Example Lake,124,,Smew,1\n",
                "b.csv": COUNT_HEADER + "Example Lake,ZZEX,2023 [124],,,,Smew,1\n",
            },
            "not both",
            id="count-and-raw-reports",
        ),
        pytest.param(
            {"a.csv": EFFORT_HEADER + "ZZEX,124,31,6\n"},
            "needs the raw data species report",
            id="effort-only",
        ),
        pytest.param(
            {
                "a.csv": SPECIES_HEADER
                + "ZZEX,Example Lake,124,12/16/2023,Smew,1\n"
                + "ZZEX,Example Lake,124,12/17/2023,Mallard,1\n"
            },
            r"count 124 rows give different dates: \['2023-12-16', '2023-12-17'\]",
            id="dates-differ",
        ),
        pytest.param(
            {
                "a.csv": COUNT_HEADER
                + "Example Lake,ZZEX,2023 [124],,30,5,Smew,1\n"
                + "Example Lake,ZZEX,2023 [124],,31,5,Mallard,1\n"
            },
            "count 124 rows give different efforts",
            id="count-report-effort-differs",
        ),
        pytest.param(
            {
                "a.csv": SPECIES_HEADER + "ZZEX,Example Lake,124,,Smew,1\n",
                "b.csv": EFFORT_HEADER + "ZZEX,124,30,5\nZZEX,124,31,5\n",
            },
            "count 124 rows give different field counters",
            id="field-counters-differ",
        ),
        pytest.param(
            {
                "a.csv": SPECIES_HEADER + "ZZEX,Example Lake,124,,Smew,1\n",
                "b.csv": EFFORT_HEADER + "ZZEX,124,30,5\n",
                "c.csv": EFFORT_HEADER + "ZZEX,124,30,5\n",
            },
            "count 124 has effort in more than one file",
            id="effort-in-two-files",
        ),
        pytest.param(
            {
                "a.csv": SPECIES_HEADER + "ZZEX,Example Lake,124,,Smew,1\n",
                "b.csv": EFFORT_HEADER + "ZZEX,125,30,5\n",
            },
            r"effort for counts \[125\] has no species rows",
            id="effort-without-species",
        ),
        pytest.param(
            {
                "a.csv": SPECIES_HEADER
                + "ZZEX,Example Lake,124,,Smew,1\n"
                + "ZZEX,Example Lake,124,,Smew,2\n"
            },
            r"count 124 lists \['Smew'\] more than once",
            id="repeated-species",
        ),
        pytest.param(
            {"a.csv": SPECIES_HEADER + "ZZEX,Example Lake,124,12/16/2025,Smew,1\n"},
            r"count 124 \(2023\) is dated 2025-12-16",
            id="date-outside-season",
        ),
        pytest.param(
            {"a.csv": COUNT_HEADER + "Example Lake,ZZEX,2024 [124],,,,Smew,1\n"},
            "row 2: YEAR '2024 \\[124\\]' pairs a year with another count number",
            id="year-and-count-number-disagree",
        ),
        pytest.param(
            {"a.csv": COUNT_HEADER + "Example Lake,ZZEX,124,,,,Smew,1\n"},
            "YEAR must look like",
            id="year-without-count-number",
        ),
        pytest.param(
            {"a.csv": SPECIES_HEADER + "ZZEX,Example Lake,124,,Smew,cw\n"},
            "row 2: HOW MANY must be a number, got 'cw'",
            id="number-not-a-number",
        ),
        pytest.param(
            {"a.csv": SPECIES_HEADER + "ZZEX,Example Lake,124,,Smew,1.5\n"},
            "HOW MANY must be a whole number",
            id="number-not-whole",
        ),
        pytest.param(
            {"a.csv": SPECIES_HEADER + "ZZEX,Example Lake,124,,Smew,-1\n"},
            "HOW MANY must be a number 0 or more",
            id="number-negative",
        ),
        pytest.param(
            {"a.csv": SPECIES_HEADER + "ZZEX,Example Lake,0,,Smew,1\n"},
            "COUNT YR must be a CBC count number",
            id="count-number-zero",
        ),
        pytest.param(
            {"a.csv": SPECIES_HEADER + "ZZEX,Example Lake,124,Dec 16 2023,Smew,1\n"},
            "CNT DT must be a date, got 'Dec 16 2023'",
            id="date-unreadable",
        ),
        pytest.param(
            {"a.csv": SPECIES_HEADER + ",Example Lake,124,,Smew,1\n"},
            "ABBREV is blank",
            id="code-blank",
        ),
        pytest.param(
            {"a.csv": SPECIES_HEADER + "ZZEX,Example Lake,124,,Smew,\n"},
            "no species row reports a number",
            id="nothing-found",
        ),
    ],
)
def test_files_that_do_not_make_one_circles_results_stop_the_load(
    tmp_path: Path, files: dict[str, str], message: str
) -> None:
    paths = [_write(tmp_path, name, text) for name, text in files.items()]

    with pytest.raises((AudubonFileError, AudubonResultsError), match=message):
        read_audubon_files(paths, NAMES)
