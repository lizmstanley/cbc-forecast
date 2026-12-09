import json
from importlib.resources import files

from cbc_forecast.cbc_results.names import load_current_names
from cbc_forecast.forecast.outlook import OUTLOOKS_FILE, Direction, load_outlook


def test_a_season_with_an_entry_loads_its_summary_links_and_directions() -> None:
    outlook = load_outlook(2026)

    assert outlook is not None
    assert [link.url for link in outlook.links] == [
        "https://finchnetwork.org/winter-finch-forecast-2026-2027",
        "https://finchnetwork.org/winter-finch-forecast-2026-2027-update",
    ]
    assert outlook.directions["Pine Siskin"] is Direction.EXPECTED_IN
    assert outlook.directions["Pine Grosbeak"] is Direction.EXPECTED_SCARCE
    assert "Redpoll" not in outlook.directions


def test_a_season_with_no_entry_has_no_outlook() -> None:
    assert load_outlook(2025) is None


def test_every_season_loads_and_uses_only_names_the_forecast_can_produce() -> None:
    text = files("cbc_forecast.forecast").joinpath(OUTLOOKS_FILE).read_text(encoding="utf-8")
    names = set(load_current_names().values())

    for year in json.loads(text):
        outlook = load_outlook(int(year))
        assert outlook is not None
        assert set(outlook.directions) <= names, year
