import pytest

from cbc_forecast.cbc_results.names import current_name

NAMES = {
    "Dark-eyed Junco": "Dark-eyed Junco",
    "Mallard": "Mallard",
    "Herring Gull": "American Herring Gull",
    "Redpoll (Hoary)": "Redpoll",
    "Made-up/Other Snipe": "Made-up Snipe",
    "Other Warbler": "Other Warbler",
}


@pytest.mark.parametrize(
    ("reported", "current"),
    [
        pytest.param("Herring Gull", "American Herring Gull", id="mapped"),
        pytest.param("Redpoll (Hoary)", "Redpoll", id="mapped-group"),
        pytest.param("Dark-eyed Junco (Slate-colored)", "Dark-eyed Junco", id="unmapped-group"),
        pytest.param("Herring Gull (American)", "American Herring Gull", id="renamed-species"),
        pytest.param("Mallard (Domestic type)", None, id="domestic-form"),
        pytest.param("Made-up/Other Snipe", "Made-up Snipe", id="mapped-two-species-name"),
        pytest.param("Made-up/Other Warbler", None, id="unmapped-two-species-name"),
        pytest.param("Made-up Warbler", None, id="unmapped"),
        pytest.param("Made-up Warbler (Odd)", None, id="group-of-unmapped-species"),
        pytest.param("Spinus sp. (goldfinch sp.)", None, id="group-of-unmapped-spuh"),
    ],
)
def test_a_subspecies_group_takes_its_species_current_name(
    reported: str, current: str | None
) -> None:
    assert current_name(reported, NAMES) == current
