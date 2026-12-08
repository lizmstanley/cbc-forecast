# CBC Forecast

How much does count-day weather shape Christmas Bird Count (CBC) results, and what will this year's count likely find?

A CBC is a one-day bird census inside a fixed circle 15 miles across. Each year's totals swing for many reasons. Weather on count day is one the counters cannot control: snow cover, wind, cold, and open water change both where birds are and how well people find them. This project measures that effect, with habitat held constant, and turns it into the CBC Forecast: before a count, it uses the weather forecast for count day to predict which species the count will likely find and the expected species total.

Status: setup. Data loading and analysis come next.

## Approach

1. Load each year's published results for one count circle: species, individuals, and party hours.
2. Load count-day weather from the nearest airport weather stations (ASOS): temperature, wind, and precipitation.
3. Summarize land cover inside the circle, so habitat stays a fixed control when more circles are added.
4. Model, per species, the chance it is found under the day's weather, plus species totals, in PostGIS and Python.
5. Before each count, run the CBC Forecast: feed the National Weather Service forecast for count day through the model.
6. Map the circle, stations, and land cover in QGIS and publish the write-up.

## Data sources

- **CBC results:** published results for the Bloomington count circle.
- **Forecast:** the [National Weather Service](https://www.weather.gov/documentation/services-web-api) forecast for count day.
- **Weather:** ASOS station observations from the [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/request/download.phtml) archive.
- **Land cover:** [National Land Cover Database](https://www.mrlc.gov/data) (NLCD) from the Multi-Resolution Land Characteristics Consortium.

## Setup

Requires Docker and [uv](https://docs.astral.sh/uv/).

```sh
docker compose up -d --wait
uv sync
```

PostGIS listens on `127.0.0.1:5433`, database and user `cbc_forecast`. Port 5433 leaves 5432 free for another local Postgres.

Checks:

```sh
uv run ruff format --check
uv run ruff check
uv run mypy
uv run pytest
```

## License

- **Code:** [PolyForm Noncommercial 1.0.0](LICENSE.md). Free for noncommercial use; keep the license text or its URL, plus the `Required Notice` line, with any copy.
- **Write-up, figures, derived data, and docs (including this README):** [CC BY-NC 4.0](LICENSE-CC-BY-NC.txt). Credit Liz Stanley; no commercial use.
