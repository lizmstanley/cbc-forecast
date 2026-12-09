import os
import re
from importlib.resources import files

import psycopg

LOCAL_DATABASE_URL = "postgresql://cbc_forecast:cbc_forecast@127.0.0.1:5433/cbc_forecast"
MIGRATION_FILE = re.compile(r"(?P<version>[0-9]{4})_[a-z0-9_]+\.sql")


def database_url() -> str:
    return os.environ.get("DATABASE_URL", LOCAL_DATABASE_URL)


def migrate(conn: psycopg.Connection) -> list[int]:
    """Applies each migration not yet recorded, in version order, in one transaction.

    @returns: the versions applied by this call.
    """
    with conn.transaction():
        conn.execute(
            "CREATE TABLE IF NOT EXISTS public.schema_migration ("
            " version integer PRIMARY KEY,"
            " applied_at timestamptz NOT NULL DEFAULT now())"
        )
        conn.execute("LOCK TABLE public.schema_migration IN EXCLUSIVE MODE")
        applied = {row[0] for row in conn.execute("SELECT version FROM public.schema_migration")}
        pending = [(v, sql) for v, sql in _migrations() if v not in applied]
        for version, sql in pending:
            conn.execute(sql.encode())
            conn.execute("INSERT INTO public.schema_migration (version) VALUES (%s)", (version,))
    return [version for version, _ in pending]


def _migrations() -> list[tuple[int, str]]:
    migrations = []
    for entry in files("cbc_forecast.migrations").iterdir():
        match = MIGRATION_FILE.fullmatch(entry.name)
        if match:
            migrations.append((int(match["version"]), entry.read_text(encoding="utf-8")))
    versions = [version for version, _ in migrations]
    if len(set(versions)) != len(versions):
        raise ValueError(f"migrations: duplicate version among {sorted(versions)}")
    return sorted(migrations)
