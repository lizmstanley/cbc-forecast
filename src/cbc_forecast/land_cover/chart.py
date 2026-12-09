from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from cbc_forecast.land_cover.load import ClassShare

# Fixed per group so a group keeps its color in every chart.
GROUP_COLORS = {
    "Water": "#257de0",
    "Developed": "#f47230",
    "Wetlands": "#00b894",
    "Planted/Cultivated": "#f2a600",
    "Herbaceous": "#ee7fac",
    "Forest": "#008a17",
    "Shrubland": "#6a4ce2",
    "Barren": "#ec4647",
}
TEXT_SECONDARY = "#6b6b6b"
GRID = "#e5e5e5"


def group_shares(shares: Iterable[ClassShare]) -> dict[str, dict[int, float]]:
    """Share of the circle per NLCD group and year, 0 for a year a group is absent.

    @returns: group to year to share, groups in legend order.
    """
    by_group: defaultdict[str, defaultdict[int, float]] = defaultdict(lambda: defaultdict(float))
    years: set[int] = set()
    for s in shares:
        by_group[s.land_cover.group][s.year] += s.share
        years.add(s.year)
    return {
        group: {year: by_group[group][year] for year in sorted(years)}
        for group in GROUP_COLORS
        if group in by_group
    }


def write_chart(path: Path, title: str, shares_by_group: Mapping[str, Mapping[int, float]]) -> None:
    """Writes a line chart of each group's share of the circle over time, as PNG."""
    figure = Figure(figsize=(9, 5.5), layout="constrained")
    axes = figure.add_subplot()
    for group, by_year in shares_by_group.items():
        axes.plot(
            list(by_year.keys()),
            list(by_year.values()),
            label=group,
            color=GROUP_COLORS[group],
            linewidth=2,
        )
    axes.set_title(title, loc="left")
    axes.set_ylabel("Share of circle")
    axes.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axes.set_ylim(bottom=0)
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)
    axes.tick_params(colors=TEXT_SECONDARY)
    axes.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    figure.supxlabel(
        "Source: Annual National Land Cover Database, MRLC (mrlc.gov)",
        x=0.01,
        ha="left",
        color=TEXT_SECONDARY,
        fontsize=8,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
