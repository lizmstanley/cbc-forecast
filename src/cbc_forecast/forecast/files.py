import json
from pathlib import Path

from cbc_forecast.forecast.page import to_html
from cbc_forecast.forecast.report import Forecast, to_json, to_markdown


def write_forecast(
    out: Path, forecast: Forecast, *, is_example: bool = False
) -> tuple[Path, Path, Path]:
    """Writes `<date>.json`, `<date>.md`, and `<date>.html` into `out`.

    @param is_example: the forecast is for the example circle, so the page says so.

    @returns: the JSON, markdown, and HTML paths.
    """
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / f"{forecast.count_date}.json"
    markdown_path = out / f"{forecast.count_date}.md"
    html_path = out / f"{forecast.count_date}.html"
    json_path.write_text(
        json.dumps(to_json(forecast), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    markdown_path.write_text(to_markdown(forecast), encoding="utf-8")
    html_path.write_text(to_html(forecast, is_example=is_example), encoding="utf-8")
    return json_path, markdown_path, html_path
