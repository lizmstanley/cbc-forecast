from pathlib import Path

import pytest

from cbc_forecast.cli import main
from cbc_forecast.land_cover.chart import group_shares, write_chart
from cbc_forecast.land_cover.load import ClassShare
from cbc_forecast.land_cover.nlcd import CLASSES


def _share(year: int, code: int, share: float) -> ClassShare:
    return ClassShare(year, CLASSES[code], pixel_count=1, share=share)


def test_group_shares_sum_classes_and_fill_absent_years_with_zero() -> None:
    shares = [
        _share(1985, 21, 0.25),
        _share(1985, 22, 0.25),
        _share(1985, 82, 0.5),
        _share(1986, 24, 1.0),
    ]

    assert group_shares(shares) == {
        "Developed": {1985: 0.5, 1986: 1.0},
        "Planted/Cultivated": {1985: 0.5, 1986: 0.0},
    }


def test_write_chart_writes_a_png(tmp_path: Path) -> None:
    path = tmp_path / "charts" / "land_cover.png"

    write_chart(path, "Land cover", group_shares([_share(1985, 11, 1.0), _share(1986, 11, 1.0)]))

    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_a_command_for_a_circle_with_no_settings_file_names_the_file() -> None:
    with pytest.raises(SystemExit) as caught:
        main(["load-land-cover", "--circle", "nowhere"])

    assert str(caught.value.code).startswith("circle settings circles/nowhere.toml: cannot read")


def test_a_circle_name_with_a_path_is_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        main(["load-land-cover", "--circle", "../secrets"])

    assert caught.value.code == 2
    assert "circle name must be lowercase letters" in capsys.readouterr().err
