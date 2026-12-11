import re
from collections.abc import Iterable
from html import escape

from cbc_forecast.airport_weather.iem import DAYS_BEFORE
from cbc_forecast.cbc_results.pages import MouStatus
from cbc_forecast.forecast.discussion import WeatherDiscussion
from cbc_forecast.forecast.outlook import SOURCE as OUTLOOK_SOURCE
from cbc_forecast.forecast.outlook import IrruptionOutlook
from cbc_forecast.forecast.report import (
    BAND_HEADINGS,
    FREEZING_NOTE,
    METHOD_URL,
    PUSH_HEADING,
    Forecast,
    by_chance,
    input_rows,
    long_range_note,
    number_cell,
    number_note,
    push_lines,
    push_note,
    total_check_text,
)
from cbc_forecast.forecast.species import Band

AUDUBON_URL = "https://www.audubon.org"
REPOSITORY_URL = "https://github.com/lizmstanley/cbc-forecast"
BAND_NOTES = {
    Band.LIKELY: "Found most years.",
    Band.POSSIBLE: "Found some years and missed others.",
    Band.LONG_SHOT: "A good find if your party gets one.",
}
MOU_MARKS = {MouStatus.RARE: "rare", MouStatus.FIRST: "first record"}
LINKED_URL = re.compile(r"https://[^\s),\]]+")
STYLE = """
:root {
  color-scheme: light dark;
  --text: #212121;
  --muted: #555;
  --paper: #f6f4ef;
  --card: #fff;
  --line: rgba(33, 33, 33, 0.12);
  --accent: #b8862b;
  --link: #1d5c8c;
}
@media (prefers-color-scheme: dark) {
  :root {
    --text: #e6e6e6;
    --muted: #a8a8a8;
    --paper: #1b1b1b;
    --card: #262626;
    --line: rgba(255, 255, 255, 0.16);
    --accent: #d9a74a;
    --link: #8cc4ef;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--paper);
  color: var(--text);
  font: 16px/1.55 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
}
main { max-width: 48rem; margin: 0 auto; padding: 1rem 1rem 3rem; }
h1 { font-size: 1.7rem; line-height: 1.2; }
h2 { font-size: 1.3rem; margin-top: 2rem; }
a { color: var(--link); }
.card {
  background: var(--card);
  border: 1px solid var(--line);
  border-left: 4px solid var(--accent);
  border-radius: 6px;
  padding: 1rem 1.25rem;
  margin: 1.5rem 0;
}
.card h2 { margin: 0 0 0.5rem; }
.total-range { font-size: 1.1rem; }
.meta { font-size: 0.88rem; color: var(--muted); }
.long-range, .example { border-left: 4px solid var(--accent); padding-left: 0.75rem; }
.table-wrap { overflow-x: auto; }
table {
  border-collapse: collapse;
  background: var(--card);
  border: 1px solid var(--line);
  font-size: 0.95rem;
}
th, td { padding: 0.4rem 0.8rem; text-align: left; border-bottom: 1px solid var(--line); }
thead th {
  font-size: 0.78rem;
  text-transform: uppercase;
  letter-spacing: 0.03em;
  color: var(--muted);
}
.num { text-align: right; }
summary { cursor: pointer; margin: 0.5rem 0; }
.mark {
  display: inline-block;
  margin-left: 0.4rem;
  padding: 0 0.35rem;
  border: 1px solid var(--line);
  border-radius: 3px;
  font-size: 0.72rem;
  font-weight: 400;
  color: var(--muted);
}
aside {
  background: var(--card);
  border-left: 4px solid var(--line);
  border-radius: 6px;
  padding: 0.75rem 1.25rem;
  margin: 1.25rem 0;
}
aside h3 { margin: 0; }
dt { font-weight: 600; }
dd { margin: 0 0 0.75rem; }
footer { margin-top: 2.5rem; border-top: 1px solid var(--line); }
"""


def to_html(forecast: Forecast, *, is_example: bool = False) -> str:
    """The forecast as one self-contained page: inline style, no scripts, nothing fetched.

    @param is_example: the forecast is for the example circle, so the page says so.
    """
    title = f"CBC Forecast: {forecast.circle_name}, {forecast.count_date}"
    sections = (
        _header(forecast, is_example),
        _total(forecast),
        _weather(forecast),
        _this_year(forecast.discussion, forecast.outlook),
        _section("Turnout", _p(forecast.turnout.text(forecast.count_sources))),
        _worth_noting(forecast.worth_noting.items),
        *(_band(forecast, band) for band in BAND_HEADINGS),
        _pushes(forecast),
        _key(forecast),
        _how_it_works(),
        _sources(forecast.attribution),
    )
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{escape(title)}</title>\n<style>{STYLE}</style>\n</head>\n"
        f"<body>\n<main>\n{''.join(sections)}</main>\n</body>\n</html>\n"
    )


def _header(forecast: Forecast, is_example: bool) -> str:
    day = forecast.count_date
    intro = (
        f"What the {forecast.circle_name} Christmas Bird Count on {day:%A, %B} {day.day}"
        " will likely find, from the circle's past counts and the weather forecast for count day."
    )
    long_range = (
        f'<p class="long-range">{escape(long_range_note(forecast))}</p>\n'
        if forecast.uses_long_range
        else ""
    )
    example = (
        f'<p class="example">{escape(forecast.circle_name)} is CBC Forecast\'s'
        " example circle. To forecast your own circle from your Audubon CBC data, see"
        f" {_a(REPOSITORY_URL, 'CBC Forecast on GitHub')}.</p>\n"
        if is_example
        else ""
    )
    return (
        f"<h1>CBC Forecast: {escape(forecast.circle_name)}</h1>\n{example}{_p(intro)}"
        f"<p><strong>Generated {forecast.generated_at:%Y-%m-%d %H:%M %Z}.</strong></p>\n"
        f"{long_range}"
    )


def _total(forecast: Forecast) -> str:
    return (
        '<section class="card">\n'
        f"<h2>Expected species total: {forecast.expected_total:.0f}</h2>\n"
        f'<p class="total-range">Likely <strong>{forecast.total_low} to'
        f" {forecast.total_high}</strong> species. The last 10 counts averaged"
        f" {forecast.history_average:.0f}.</p>\n"
        f"{_p(total_check_text(forecast.total_check), 'meta')}"
        "</section>\n"
    )


def _weather(forecast: Forecast) -> str:
    rows = "".join(
        f'<tr><th scope="row">{escape(name)}</th><td>{escape(value)}</td>'
        f"<td>{escape(source)}</td></tr>\n"
        for name, value, source in input_rows(forecast)
    )
    return _section(
        "Count-day weather",
        _p(
            'What the forecast expects for count day. "Forecast" values come from the National'
            " Weather Service, or from Open-Meteo where named."
        )
        + _table(("Input", "Value", "Source"), rows)
        + _p(FREEZING_NOTE, "meta"),
    )


def _this_year(discussion: WeatherDiscussion, outlook: IrruptionOutlook | None) -> str:
    body = _p(f"How count day and the {DAYS_BEFORE} days before compare with past counts.")
    body += _ul([r.text for r in discussion.ranks] + [r.text for r in discussion.rivers])
    if discussion.freeze is not None:
        body += f"<p><strong>What the counts show.</strong> {escape(discussion.freeze.text)}</p>\n"
    if discussion.numbers:
        body += "<p><strong>What the numbers show.</strong></p>\n"
        body += _ul(n.text for n in discussion.numbers)
    if discussion.general_context or outlook is not None:
        body += _general_knowledge(discussion, outlook)
    return _section("This year's weather", body)


def _general_knowledge(discussion: WeatherDiscussion, outlook: IrruptionOutlook | None) -> str:
    body = "<h3>General birding knowledge</h3>\n" + _p(
        "Not drawn from this circle's counts.", "meta"
    )
    if discussion.general_context:
        body += _ul(c.text for c in discussion.general_context)
    if outlook is not None:
        links = " and ".join(_a(link.url, link.title) for link in outlook.links)
        body += _p(outlook.summary)
        body += f'<p class="meta">Our summary of the {escape(OUTLOOK_SOURCE)}\'s {links}.</p>\n'
    return f"<aside>\n{body}</aside>\n"


def _worth_noting(items: Iterable[str]) -> str:
    listed = tuple(items)
    return _section("Worth noting", _ul(listed)) if listed else ""


def _band(forecast: Forecast, band: Band) -> str:
    members = by_chance([s for s in forecast.species if s.band is band])
    heading = BAND_HEADINGS[band]
    if not members:
        return _section(heading, _p(BAND_NOTES[band]) + _p("None this year."))
    sightings = forecast.sightings
    header = ("Species", "Chance", "Typical number (range)") + (
        () if sightings is None else ("Seen this week",)
    )
    rows = "".join(
        f'<tr><th scope="row">{escape(s.species)}'
        f"{_mark(forecast.mou_statuses.get(s.species))}</th>"
        f'<td class="num">{s.chance:.0%}</td><td>{escape(number_cell(s.number))}</td>'
        + (
            ""
            if sightings is None
            else f"<td>{'Yes' if s.species in sightings.species else ''}</td>"
        )
        + "</tr>\n"
        for s in members
    )
    return _section(
        heading,
        _p(BAND_NOTES[band])
        + f"<details>\n<summary>Show {len(members)} species</summary>\n"
        + _table(header, rows)
        + "</details>\n",
    )


def _pushes(forecast: Forecast) -> str:
    if not forecast.weather_pushes:
        return ""
    lines = push_lines(forecast)
    return _section(
        PUSH_HEADING,
        _p(push_note(forecast))
        + f"<details>\n<summary>Show {len(lines)} species</summary>\n"
        + _ul(lines)
        + "</details>\n",
    )


def _mark(status: MouStatus | None) -> str:
    mark = None if status is None else MOU_MARKS.get(status)
    return "" if mark is None else f' <span class="mark">{mark}</span>'


def _key(forecast: Forecast) -> str:
    shown = [s for s in forecast.species if s.band is not Band.UNLIKELY]
    has_marks = any(forecast.mou_statuses.get(s.species) in MOU_MARKS for s in shown)
    terms = [
        (
            "Chance",
            "How likely the count is to find the species at all, from how often past counts"
            " like this one found it.",
        ),
        ("Typical number (range)", number_note(forecast)),
    ]
    if has_marks:
        terms.append(
            (
                "rare or first record",
                "The MOU's published CBC results mark the species rare for this count, or a"
                " first county winter record, on the last count that recorded it.",
            )
        )
    if forecast.sightings is not None:
        terms.append(
            (
                "Seen this week",
                "Someone reported the species to eBird inside the count circle in the 7 days"
                " before this forecast. Shown for interest: these sightings don't change the"
                " chance or the number.",
            )
        )
    entries = "".join(f"<dt>{escape(t)}</dt>\n<dd>{escape(d)}</dd>\n" for t, d in terms)
    return _section(
        "Reading the tables",
        f"<dl>\n{entries}</dl>\n" + _p("Chances under 5% are in the JSON file.", "meta"),
    )


def _how_it_works() -> str:
    return _section(
        "How it works",
        _p(
            "The forecast starts from this circle's past counts: which birds each count found,"
            " how many of each, and how many people counted. Each count is lined up with the"
            f" weather that day and over the {DAYS_BEFORE} days before."
        )
        + _p(
            "A species' chance comes mostly from how often recent counts found it and how many"
            " people usually turn out. The weather changes a chance or a number only where tests"
            " on past counts showed it helps."
        )
        + _p(
            "A chance is not a promise: a species at 30% is missed most years. The total is a"
            " range because some years are better than others for reasons no forecast sees: a"
            " big flock in the right place, one open pond, a sharp-eyed party."
        )
        + f"<p>{_a(METHOD_URL, 'How this forecast is made')}, with the tests behind each"
        " choice.</p>\n",
    )


def _sources(attribution: Iterable[str]) -> str:
    credits = "".join(f"<li>{_credit_html(line)}</li>\n" for line in attribution)
    return f"<footer>\n<h2>Sources</h2>\n<ul>\n{credits}</ul>\n</footer>\n"


def _credit_html(line: str) -> str:
    """A credit line with each URL linked, and Audubon's name linked to its site."""
    linked = LINKED_URL.sub(r'<a href="\g<0>">\g<0></a>', escape(line))
    return linked.replace(
        "National Audubon Society", _a(AUDUBON_URL, "National Audubon Society"), 1
    )


def _section(heading: str, body: str) -> str:
    return f"<section>\n<h2>{escape(heading)}</h2>\n{body}</section>\n"


def _p(text: str, css_class: str | None = None) -> str:
    attribute = "" if css_class is None else f' class="{css_class}"'
    return f"<p{attribute}>{escape(text)}</p>\n"


def _a(url: str, text: str) -> str:
    return f'<a href="{escape(url)}">{escape(text)}</a>'


def _ul(items: Iterable[str]) -> str:
    return "<ul>\n" + "".join(f"<li>{escape(item)}</li>\n" for item in items) + "</ul>\n"


def _table(header: Iterable[str], rows: str) -> str:
    heads = "".join(f'<th scope="col">{escape(h)}</th>' for h in header)
    return (
        f'<div class="table-wrap">\n<table>\n<thead><tr>{heads}</tr></thead>\n'
        f"<tbody>\n{rows}</tbody>\n</table>\n</div>\n"
    )
