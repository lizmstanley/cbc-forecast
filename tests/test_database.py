import psycopg

DATABASE_URL = "postgresql://cbc_forecast:cbc_forecast@127.0.0.1:5433/cbc_forecast"


def test_database_has_postgis_with_geos_and_proj() -> None:
    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute("SELECT postgis_full_version()").fetchone()

    assert row is not None
    version = row[0]
    assert "GEOS=" in version
    assert "PROJ=" in version
