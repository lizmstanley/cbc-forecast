from pathlib import Path

import pytest

from cbc_forecast import cli
from cbc_forecast.env_file import EnvFileError, read_env_file, with_env_file


def test_read_env_file_reads_names_and_values(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text(
        "# eBird\n\nEBIRD_API_KEY=abc123  # my key\nexport QUOTED = \"a # b\"\nSINGLE='x=y'\n"
        'QUOTED_NOTE="v" # note\nTABBED=x\t# tab\nEMPTY=\n',
        encoding="utf-8",
    )

    assert read_env_file(path) == {
        "EBIRD_API_KEY": "abc123",
        "QUOTED": "a # b",
        "SINGLE": "x=y",
        "QUOTED_NOTE": "v",
        "TABBED": "x",
        "EMPTY": "",
    }


def test_read_env_file_without_a_file_has_no_values(tmp_path: Path) -> None:
    assert read_env_file(tmp_path / ".env") == {}


def test_read_env_file_names_the_bad_line_but_not_its_text(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text("A=1\nsecret-key-without-a-name\n", encoding="utf-8")

    with pytest.raises(EnvFileError, match="line 2 is not NAME=value") as caught:
        read_env_file(path)

    assert "secret" not in str(caught.value)


def test_with_env_file_lets_the_environment_win(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text("EBIRD_API_KEY=from-file\nOTHER=1\n", encoding="utf-8")

    merged = with_env_file({"EBIRD_API_KEY": "from-environment"}, path)

    assert merged == {"EBIRD_API_KEY": "from-environment", "OTHER": "1"}


def test_the_forecast_takes_the_ebird_key_from_the_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("EBIRD_API_KEY", raising=False)
    (tmp_path / ".env").write_text("EBIRD_API_KEY=from-file\n", encoding="utf-8")

    assert cli._environment()["EBIRD_API_KEY"] == "from-file"


def test_the_forecast_stops_on_a_bad_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("not a setting\n", encoding="utf-8")

    with pytest.raises(SystemExit, match="line 1 is not NAME=value"):
        cli._environment()
