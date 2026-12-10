import shutil
import subprocess
from collections.abc import Sequence
from importlib.resources import files
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from cbc_forecast.cli import main
from cbc_forecast.database_service import DOCKER_INSTALL_URL, DockerMissingError, run_compose
from cbc_forecast.db import LOCAL_DATABASE_URL

DOCKER = "/usr/bin/docker"


class FakeDocker:
    """Answers `docker compose version` with compose_status and every other call with 3."""

    def __init__(self, compose_status: int) -> None:
        self.compose_status = compose_status
        self.calls: list[list[str]] = []

    def run(self, args: Sequence[str], **_: object) -> subprocess.CompletedProcess[bytes]:
        self.calls.append(list(args))
        status = self.compose_status if list(args[1:]) == ["compose", "version"] else 3
        return subprocess.CompletedProcess(args, status)


def _install(
    monkeypatch: pytest.MonkeyPatch, docker: str | None, compose_status: int = 0
) -> FakeDocker:
    fake = FakeDocker(compose_status)
    monkeypatch.setattr(shutil, "which", lambda name: docker)
    monkeypatch.setattr(subprocess, "run", fake.run)
    return fake


def test_the_packaged_compose_file_serves_the_default_database_port() -> None:
    compose = (files("cbc_forecast") / "compose.yaml").read_text(encoding="utf-8")
    url = urlsplit(LOCAL_DATABASE_URL)
    assert f'"{url.hostname}:{url.port}:5432"' in compose
    assert "name: cbc-forecast" in compose


@pytest.mark.parametrize(
    ("action", "arguments"), [("up", ["up", "--detach", "--wait"]), ("down", ["down"])]
)
def test_compose_runs_on_the_packaged_file_and_returns_docker_status(
    monkeypatch: pytest.MonkeyPatch, action: str, arguments: list[str]
) -> None:
    fake = _install(monkeypatch, DOCKER)

    assert run_compose(action) == 3

    command = fake.calls[-1]
    assert command[:3] == [DOCKER, "compose", "--file"]
    assert Path(command[3]).name == "compose.yaml"
    assert Path(command[3]).is_file()
    assert command[4:] == arguments


@pytest.mark.parametrize(
    ("docker", "compose_status", "missing"),
    [(None, 0, "Docker"), (DOCKER, 1, "Docker Compose")],
)
def test_compose_names_what_to_install_when_docker_is_missing(
    monkeypatch: pytest.MonkeyPatch, docker: str | None, compose_status: int, missing: str
) -> None:
    fake = _install(monkeypatch, docker, compose_status)

    with pytest.raises(DockerMissingError) as raised:
        run_compose("up")

    assert raised.value.missing == missing
    assert DOCKER_INSTALL_URL in str(raised.value)
    assert all("up" not in call for call in fake.calls)


def test_db_up_exits_with_the_install_link_when_docker_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install(monkeypatch, None)

    with pytest.raises(SystemExit, match=DOCKER_INSTALL_URL):
        main(["db", "up"])


def test_db_returns_docker_status(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, DOCKER)

    assert main(["db", "down"]) == 3
