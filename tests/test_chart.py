import pytest
from conftest import NOT_ENOUGH_VALUES_SVG, read_fixture

from cbc_forecast.cbc_results.chart import ChartFormatError, decode_participants

PARTICIPANT_LINE = 'stroke="darkred" stroke-width="0.75px" d="M140 310.01L150 296"'


def test_participants_decode_from_known_points() -> None:
    participants = decode_participants(read_fixture("chart_mallard.svg"), "url")

    # x 140 and 150 on a 10 px per year axis from 2020 at x 100; y on 2 px per participant
    # from 0 at y 400, with 310.01 rounding to 45.
    assert participants == {2024: 45, 2025: 52}


def test_zero_participants_decode_as_zero() -> None:
    participants = decode_participants(read_fixture("chart_goose.svg"), "url")

    assert participants == {2023: 0, 2024: 45}


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (">50</text>", ">60</text>", "labeled 60.0 is off the axis"),
        (PARTICIPANT_LINE, PARTICIPANT_LINE.replace("M140", "M145"), "year value 2024.500"),
        (PARTICIPANT_LINE, PARTICIPANT_LINE.replace("310.01", "311"), "participants value 44.500"),
        (PARTICIPANT_LINE, PARTICIPANT_LINE.replace("L150", "L140"), "year 2024 plotted twice"),
        ('stroke="darkred" stroke-width="0.75px"', 'stroke="red" stroke-width="0.75px"', "lines"),
        ('<text x="185" y="414">2030</text>', "", "3 ticks for 1 labels"),
    ],
    ids=["axis-label", "between-years", "fraction", "duplicate-year", "no-line", "one-label"],
)
def test_changed_chart_is_a_format_error(old: str, new: str, message: str) -> None:
    svg = read_fixture("chart_mallard.svg").replace(old.encode(), new.encode(), 1)

    with pytest.raises(ChartFormatError, match=message):
        decode_participants(svg, "url")


def test_chart_too_small_to_draw_has_no_participants() -> None:
    assert decode_participants(NOT_ENOUGH_VALUES_SVG, "url") == {}
