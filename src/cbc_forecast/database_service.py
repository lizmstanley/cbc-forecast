"""Starts and stops the local PostGIS database from the compose file in the package."""

import shutil
import subprocess
from importlib.resources import as_file, files

DOCKER_INSTALL_URL = "https://docs.docker.com/get-started/get-docker/"
COMPOSE_ARGUMENTS = {"up": ("up", "--detach", "--wait"), "down": ("down",)}


class DockerMissingError(RuntimeError):
    """Docker, or its Compose plugin, is not installed."""

    def __init__(self, missing: str) -> None:
        super().__init__(
            f"database: {missing} is not installed; install Docker with Compose from"
            f" {DOCKER_INSTALL_URL}"
        )
        self.missing = missing


def run_compose(action: str) -> int:
    """Runs `docker compose <action>` on the packaged compose file.

    @param action: a key of COMPOSE_ARGUMENTS.
    @returns: docker's exit status.
    @raises DockerMissingError: docker or docker compose is not installed.
    """
    docker = _docker()
    with as_file(files("cbc_forecast") / "compose.yaml") as compose_file:
        command = [docker, "compose", "--file", str(compose_file), *COMPOSE_ARGUMENTS[action]]
        # Fixed arguments to docker from PATH: a packaged file and a known action.
        return subprocess.run(command, check=False).returncode  # noqa: S603


def _docker() -> str:
    docker = shutil.which("docker")
    if docker is None:
        raise DockerMissingError("Docker")
    # Fixed arguments to docker from PATH.
    version = subprocess.run(  # noqa: S603
        [docker, "compose", "version"], capture_output=True, check=False
    )
    if version.returncode != 0:
        raise DockerMissingError("Docker Compose")
    return docker
