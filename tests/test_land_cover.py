import pytest
from land_cover_fixtures import GEO_KEYS_4326, MapFetcher, coverage_description, geotiff

from cbc_forecast.fetch import retrying
from cbc_forecast.land_cover.load import MRLC_RETRY_ON, fetch_class_shares, validated
from cbc_forecast.land_cover.mrlc import (
    Bounds,
    Coverage,
    CoverageFormatError,
    TruncatedDescriptionError,
    WcsExceptionError,
    cache_file_name,
    coverage_description_url,
    land_cover_url,
    parse_coverage_description,
    snapped_bounds,
)
from cbc_forecast.land_cover.raster import (
    Circle,
    RasterFormatError,
    TruncatedRasterError,
    UnknownLandCoverError,
    class_pixel_counts,
    read_geotiff,
)

URL = "https://example.test/raster"
# 5 by 5 pixels of 30 m; the circle around the middle pixel's center, 45 m across the
# radius, holds the middle 3 by 3 pixels and none of the outer ring.
GRID = [
    [11, 11, 11, 11, 11],
    [11, 21, 21, 82, 11],
    [11, 21, 22, 82, 11],
    [11, 41, 41, 41, 11],
    [11, 11, 11, 11, 11],
]
CIRCLE = Circle(x=75.0, y=225.0, radius_m=45.0)
EXCEPTION_REPORT = (
    b'<?xml version="1.0" encoding="UTF-8"?><ows:ExceptionReport version="2.0.0">'
    b"<ows:Exception>Failed to read the coverage</ows:Exception></ows:ExceptionReport>"
)


def test_pixel_counts_include_only_pixel_centers_inside_the_circle() -> None:
    raster = read_geotiff(geotiff(GRID, left=0.0, top=300.0), URL)

    assert class_pixel_counts(raster, CIRCLE, URL) == {21: 3, 22: 1, 41: 3, 82: 2}


def test_pixel_counts_reject_a_code_outside_the_legend_inside_the_circle() -> None:
    grid = [row.copy() for row in GRID]
    grid[2][2] = 250
    raster = read_geotiff(geotiff(grid, left=0.0, top=300.0), URL)

    with pytest.raises(UnknownLandCoverError) as caught:
        class_pixel_counts(raster, CIRCLE, URL)
    assert caught.value.codes == frozenset({250})


def test_pixel_counts_ignore_unknown_codes_outside_the_circle() -> None:
    grid = [row.copy() for row in GRID]
    grid[0][0] = 250
    raster = read_geotiff(geotiff(grid, left=0.0, top=300.0), URL)

    assert sum(class_pixel_counts(raster, CIRCLE, URL).values()) == 9


def test_pixel_counts_reject_a_raster_that_does_not_cover_the_circle() -> None:
    raster = read_geotiff(geotiff(GRID, left=60.0, top=300.0), URL)

    with pytest.raises(RasterFormatError, match="does not cover the circle"):
        class_pixel_counts(raster, CIRCLE, URL)


def test_read_geotiff_takes_the_upper_left_corner_from_the_transform() -> None:
    raster = read_geotiff(geotiff(GRID, left=207375.0, top=2440215.0), URL)

    assert (raster.left, raster.top) == (207375.0, 2440215.0)
    assert raster.values.shape == (5, 5)


@pytest.mark.parametrize(
    ("body", "detail"),
    [
        pytest.param(
            geotiff(GRID, 0.0, 300.0, geo_keys=GEO_KEYS_4326), "not in EPSG:5070", id="crs"
        ),
        pytest.param(geotiff(GRID, 0.0, 300.0, pixel_size=10.0), "pixel size", id="pixel-size"),
        pytest.param(b"<html>busy</html>", "not a TIFF", id="not-tiff"),
    ],
)
def test_read_geotiff_rejects_other_grids(body: bytes, detail: str) -> None:
    with pytest.raises(RasterFormatError, match=detail):
        read_geotiff(body, URL)


def test_read_geotiff_rejects_a_cut_off_download() -> None:
    body = geotiff(GRID, left=0.0, top=300.0)

    with pytest.raises(TruncatedRasterError):
        read_geotiff(body[:-1], URL)


def test_parse_coverage_description_reads_years_and_grid_corner() -> None:
    coverage = parse_coverage_description(
        coverage_description([1986, 1985], left=-2415585.0, top=3314805.0), URL
    )

    assert coverage == Coverage(years=(1985, 1986), left=-2415585.0, top=3314805.0)


def test_parse_coverage_description_rejects_a_description_with_no_years() -> None:
    with pytest.raises(CoverageFormatError, match="no years"):
        parse_coverage_description(coverage_description([]), URL)


def test_snapped_bounds_hold_the_circle_on_the_coverage_grid() -> None:
    coverage = Coverage(years=(1985,), left=-15.0, top=315.0)

    bounds = snapped_bounds(coverage, x=100.0, y=200.0, radius_m=40.0)

    assert bounds == Bounds(left=45.0, bottom=135.0, right=165.0, top=255.0)


def test_fetch_class_shares_gives_each_year_shares_that_sum_to_one() -> None:
    coverage = Coverage(years=(1985, 2024), left=0.0, top=300.0)
    bounds = snapped_bounds(coverage, CIRCLE.x, CIRCLE.y, CIRCLE.radius_m)
    inner = [row[1:4] for row in GRID[1:4]]
    developed = [[24, 24, 24], [24, 24, 24], [24, 24, 82]]
    fetcher = MapFetcher(
        {
            coverage_description_url(): coverage_description([1985, 2024]),
            land_cover_url(1985, bounds): geotiff(inner, bounds.left, bounds.top),
            land_cover_url(2024, bounds): geotiff(developed, bounds.left, bounds.top),
        }
    )

    shares = fetch_class_shares(fetcher, CIRCLE)

    assert [(s.year, s.land_cover.code, s.pixel_count) for s in shares] == [
        (1985, 21, 3),
        (1985, 22, 1),
        (1985, 41, 3),
        (1985, 82, 2),
        (2024, 24, 8),
        (2024, 82, 1),
    ]
    assert shares[4].share == pytest.approx(8 / 9)
    assert shares[4].land_cover.name == "Developed, High Intensity"


def test_validated_rejects_an_exception_report_before_it_is_cached() -> None:
    download = validated(lambda url: EXCEPTION_REPORT)

    with pytest.raises(WcsExceptionError, match="Failed to read the coverage"):
        download(coverage_description_url())


def test_validated_rejects_a_cut_off_coverage_description() -> None:
    body = coverage_description(range(1985, 2026))
    download = validated(lambda _: body[: body.index(b"2000-01-01")])

    with pytest.raises(TruncatedDescriptionError):
        download(coverage_description_url())


@pytest.mark.parametrize(
    ("shift_left", "shift_top"),
    [pytest.param(-15.0, 0.0, id="left"), pytest.param(0.0, 15.0, id="top")],
)
def test_fetch_class_shares_rejects_a_raster_off_the_requested_grid(
    shift_left: float, shift_top: float
) -> None:
    coverage = Coverage(years=(1985,), left=0.0, top=300.0)
    bounds = snapped_bounds(coverage, CIRCLE.x, CIRCLE.y, CIRCLE.radius_m)
    shifted = geotiff(GRID, bounds.left + shift_left, bounds.top + shift_top)
    fetcher = MapFetcher(
        {
            coverage_description_url(): coverage_description([1985]),
            land_cover_url(1985, bounds): shifted,
        }
    )

    with pytest.raises(RasterFormatError, match="requested"):
        fetch_class_shares(fetcher, CIRCLE)


def test_mrlc_retries_a_cut_off_coverage_description() -> None:
    whole = coverage_description([1985, 1986])
    responses = [whole[:-10], whole]
    download = retrying(
        validated(lambda _: responses.pop(0)),
        attempts=2,
        wait_s=0.0,
        retry_on=MRLC_RETRY_ON,
        sleep=lambda _: None,
    )

    assert download(coverage_description_url()) == whole


def test_validated_rejects_a_cut_off_raster() -> None:
    url = land_cover_url(1985, Bounds(0.0, 150.0, 150.0, 300.0))
    body = geotiff(GRID, left=0.0, top=300.0)
    download = validated(lambda _: body[:-10])

    with pytest.raises(TruncatedRasterError):
        download(url)


def test_cache_file_names_are_short_and_differ_by_year() -> None:
    bounds = Bounds(207405.0, 2416005.0, 231585.0, 2440155.0)
    names = {cache_file_name(land_cover_url(year, bounds)) for year in (1985, 1986)}

    assert len(names) == 2
    assert all(name.startswith("GetCoverage_19") and len(name) < 64 for name in names)
