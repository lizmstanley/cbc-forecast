import math
from collections.abc import Iterator

import psycopg
import pytest

from cbc_forecast.db import database_url, migrate
from cbc_forecast.land_cover.load import (
    CIRCLE_RADIUS_M,
    CircleNotLoadedError,
    ClassShare,
    LatLon,
    projected_centers,
    projected_circle,
    store_center,
    store_land_cover,
    stored_class_shares,
)
from cbc_forecast.land_cover.nlcd import CLASSES

CIRCLE_ID = 900
CENTER = LatLon(lat=44.8127, lon=-93.2199)
SHARES = (
    ClassShare(1985, CLASSES[22], 3, 0.75),
    ClassShare(1985, CLASSES[82], 1, 0.25),
    ClassShare(2024, CLASSES[23], 4, 1.0),
)
SHARE_ROWS = (
    "SELECT year, nlcd_class, class_name, pixel_count, share FROM public.land_cover_share"
    " WHERE circle_id = %s ORDER BY year, nlcd_class"
)


@pytest.fixture
def conn() -> Iterator[psycopg.Connection]:
    """A connection whose work is rolled back, so tests leave the database as they found it."""
    with psycopg.connect(database_url()) as connection, connection.transaction(force_rollback=True):
        migrate(connection)
        connection.execute(
            "INSERT INTO public.cbc_circle (circle_id, name) VALUES (%s, 'Made-up')", (CIRCLE_ID,)
        )
        yield connection


def test_reload_stores_identical_shares_and_a_circle_of_the_right_size(
    conn: psycopg.Connection,
) -> None:
    store_land_cover(conn, CIRCLE_ID, CENTER, SHARES)
    first = conn.execute(SHARE_ROWS, (CIRCLE_ID,)).fetchall()
    store_land_cover(conn, CIRCLE_ID, CENTER, SHARES[:2])
    store_land_cover(conn, CIRCLE_ID, CENTER, SHARES)

    assert conn.execute(SHARE_ROWS, (CIRCLE_ID,)).fetchall() == first
    assert first[0] == (1985, 22, "Developed, Low Intensity", 3, 0.75)
    assert stored_class_shares(conn, CIRCLE_ID) == SHARES
    row = conn.execute(
        "SELECT ST_Area(ST_Transform(boundary, 5070)), ST_Contains(boundary, center),"
        " ST_Y(center), ST_X(center)"
        " FROM public.cbc_circle WHERE circle_id = %s",
        (CIRCLE_ID,),
    ).fetchone()
    assert row is not None
    area, contains_center, lat, lon = row
    assert area == pytest.approx(math.pi * CIRCLE_RADIUS_M**2, rel=2e-4)
    assert contains_center
    assert (lat, lon) == pytest.approx((CENTER.lat, CENTER.lon))


def test_storing_the_same_center_keeps_the_class_shares_and_a_moved_one_drops_them(
    conn: psycopg.Connection,
) -> None:
    store_land_cover(conn, CIRCLE_ID, CENTER, SHARES)
    moved = LatLon(lat=45.0, lon=-93.0)

    store_center(conn, CIRCLE_ID, CENTER)
    assert stored_class_shares(conn, CIRCLE_ID) == SHARES
    store_center(conn, CIRCLE_ID, moved)

    assert stored_class_shares(conn, CIRCLE_ID) == ()
    row = conn.execute(
        "SELECT ST_Y(center), ST_X(center), ST_Contains(boundary, center)"
        " FROM public.cbc_circle WHERE circle_id = %s",
        (CIRCLE_ID,),
    ).fetchone()
    assert row == (pytest.approx(moved.lat), pytest.approx(moved.lon), True)
    with pytest.raises(CircleNotLoadedError):
        store_center(conn, CIRCLE_ID + 1, CENTER)


def test_projected_circle_matches_the_stored_boundary(conn: psycopg.Connection) -> None:
    store_land_cover(conn, CIRCLE_ID, CENTER, SHARES)

    circle = projected_circle(conn, CIRCLE_ID, CENTER)

    row = conn.execute(
        "SELECT ST_Distance(ST_Transform(center, 5070), ST_SetSRID(ST_MakePoint(%s, %s), 5070))"
        " FROM public.cbc_circle WHERE circle_id = %s",
        (circle.x, circle.y, CIRCLE_ID),
    ).fetchone()
    assert row is not None
    assert row[0] == pytest.approx(0.0, abs=1e-6)


def test_land_cover_for_a_circle_not_loaded_is_refused(conn: psycopg.Connection) -> None:
    with pytest.raises(CircleNotLoadedError):
        projected_circle(conn, CIRCLE_ID + 1, CENTER)
    with pytest.raises(CircleNotLoadedError):
        store_land_cover(conn, CIRCLE_ID + 1, CENTER, SHARES)


def test_projected_centers_match_one_circle_projections_in_order(conn: psycopg.Connection) -> None:
    moved = LatLon(lat=45.0, lon=-93.0)

    circles = projected_centers(conn, [moved, CENTER])

    assert circles == [
        pytest.approx(projected_circle(conn, CIRCLE_ID, moved)),
        pytest.approx(projected_circle(conn, CIRCLE_ID, CENTER)),
    ]
