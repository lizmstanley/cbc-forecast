import re
from collections.abc import Mapping
from pathlib import Path

ENV_FILE = Path(".env")
_LINE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_QUOTED = re.compile(r"""(["'])(.*?)\1(?:\s+#.*)?""")


class EnvFileError(ValueError):
    """A line in the .env file is not `NAME=value`."""

    def __init__(self, path: Path, line_number: int) -> None:
        # The line itself is left out: it may hold a key.
        super().__init__(f"env file {path}: line {line_number} is not NAME=value")
        self.path = path
        self.line_number = line_number


def with_env_file(environ: Mapping[str, str], path: Path = ENV_FILE) -> dict[str, str]:
    """The file's values under the environment's, so a variable already set wins.

    @raises EnvFileError: a line is not blank, a comment, or `NAME=value`.
    """
    return {**read_env_file(path), **environ}


def read_env_file(path: Path) -> dict[str, str]:
    """`NAME=value` lines; blank lines and `#` comments are skipped, a value may be wrapped
    in single or double quotes, and a `#` after whitespace starts a comment. No file means
    no values.

    @raises EnvFileError: a line is not blank, a comment, or `NAME=value`.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    values: dict[str, str] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE.fullmatch(stripped)
        if match is None:
            raise EnvFileError(path, number)
        values[match.group(1)] = _unquoted(match.group(2).strip())
    return values


def _unquoted(value: str) -> str:
    """A quoted value as written; an unquoted one up to a `#` comment after whitespace."""
    quoted = _QUOTED.fullmatch(value)
    if quoted is not None:
        return quoted.group(2)
    return re.split(r"\s#", value, maxsplit=1)[0].rstrip()
