# CBC Forecast

How much does count-day weather shape Christmas Bird Count (CBC) results, and what will this year's count likely find?

A CBC is a one-day bird census inside a fixed circle 15 miles across. Each year's totals swing for many reasons. Weather on count day is one the counters cannot control: snow cover, wind, cold, and open water change both where birds are and how well people find them. This project measures that effect, with habitat held constant, and turns it into the CBC Forecast: before a count, it uses the weather forecast for count day to predict which species the count will likely find and the expected species total.

Status: CBC results and the weather counters recorded on count day load into PostGIS. Airport weather, land cover, and the analysis come next.

## Approach

1. Load each year's published results for one count circle: species, individuals, count week, and the number of participants.
2. Load count-day weather from the nearest airport weather stations (ASOS): temperature, wind, and precipitation.
3. Summarize land cover inside the circle, so habitat stays a fixed control when more circles are added.
4. Model, per species, the chance it is found under the day's weather, plus species totals, in PostGIS and Python.
5. Before each count, run the CBC Forecast: feed the National Weather Service forecast for count day through the model.
6. Map the circle, stations, and land cover in QGIS and publish the write-up.

## Data sources

- **CBC results:** the MOU's published CBC results ([Minnesota Ornithologists' Union](https://moumn.org/CBC/)) for the Bloomington count circle.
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

## Load CBC results

```sh
uv run cbc-forecast load-cbc
```

This loads every count year for Bloomington from the MOU's published CBC results: the count date, each species with the number seen and the count week flag, and the number of participants. Pass `--circle <id>` for another MOU circle; the id is the `cid` in the circle's page URL on the MOU site.

- **Polite fetching.** It waits at least one second between requests, and keeps each page it fetches in `.cache/moumn/` (gitignored, since the MOU's pages are All Rights Reserved). A rerun reads the cache, so it makes no requests and stores the same rows. Delete the cache to pick up a new count year.
- **Participants.** The MOU publishes no turnout table, but each species chart on a circle's results has a second line for the number of participants per year. The loader reads that line, using the chart's own axis labels, from the species seen in the most years, and adds more species until every year has a value. When two charts disagree on a year, the load stops. A year no chart covers, or that shows 0, loads with no participant count. Party hours are only on the compiler login page, so they're not loaded.
- **Species names.** The MOU already shows each species under its current name. [`species_names.csv`](src/cbc_forecast/cbc_results/species_names.csv) maps every name reported so far to the species it counts as, which folds forms like `Redpoll (Hoary)` into `Redpoll`. A name not in the file loads as reported and is listed at the end of the run, so it can be added.

Tables: `cbc_circle`, `cbc_count` (one row per count year), and `cbc_species_count` (one row per species reported, with `reported_name` and the mapped `species`). Two reported forms can map to the same species in a year, so sum by `species` when counting individuals. Migrations in `src/cbc_forecast/migrations/` run in order at the start of each load. Set `DATABASE_URL` to load somewhere other than the local PostGIS.

## Load count-day weather

```sh
uv run cbc-forecast load-weather
```

This loads the weather the counters recorded on each count day, from the weather summary in the MOU's published CBC results: low and high temperature (°F), low and high wind speed (mph) with direction, snow depth (inches), lake and stream ice, and cloud cover and precipitation for morning and afternoon. It takes the same `--circle` and `--cache-dir` options as `load-cbc` and fetches the same polite way. Run `load-cbc` first: each weather row belongs to a loaded count, and the command stops and says so when a count with weather has no results loaded. Reloading CBC results removes the circle's weather, so run `load-weather` again after `load-cbc`.

Cleaning rules:

- **Codes.** The page mixes code styles across years (`cl` and `clr`, `no`, `n`, and `None`, `O` and `o`, `nw` and `Northwest`). [`weather_codes.csv`](src/cbc_forecast/count_weather/weather_codes.csv) maps each published code, matched without case, to one stored value per field. A blank value in the file means the code records nothing (`na`) and loads as null. A code not in the file stops the load with the year and the code, so the file gets a new line instead of the value being dropped.
- **Ice** uses the CBC's ordered scale, stored as the `ice_cover` type so levels compare: open, mostly open, partly open, partly frozen, mostly frozen, frozen (`o`, `mo`, `po`, `pf`, `mf`, `f`).
- **Cloud cover:** clear, partly cloudy, mostly cloudy, overcast (`cl`, `pc`, `mc`, `tc`), and light, moderate, or thick fog (`lf`, `mf`, `tf`). `fg` loads as fog with no density given.
- **Precipitation:** none, light rain, light snow, heavy snow (`no`, `lr`, `ls`, `hs`). `Light` with no type loads as light. The MOU publishes no key for `lc` and `is`, so they load as null.
- **Wind.** Each wind cell holds a speed and a direction, like `21 Northwest`. Directions load as compass points (`nw`), `calm`, or `variable`. A speed with no direction, or `NA`, loads the speed with a null direction.
- **Snow.** A range such as `6-8` loads as its midpoint, 7.
- **Placeholders.** A row that records nothing but zeros and blanks is a placeholder, not data, and is dropped. A year with only placeholders gets no row.
- **Repeated years.** When a year appears more than once, the row dated on the count date from `load-cbc` wins; among the rest, the row that records the most values. Rows that still differ stop the load with the year.
- **Missing values** load as null. A zero in a real row is a real zero, such as 0 °F or no snow.

Table: `cbc_count_weather`, one row per count, keyed like `cbc_count` by `(circle_id, count_number)`.

## License

- **Code:** [PolyForm Noncommercial 1.0.0](LICENSE.md). Free for noncommercial use; keep the license text or its URL, plus the `Required Notice` line, with any copy.
- **Write-up, figures, derived data, and docs (including this README):** [CC BY-NC 4.0](LICENSE-CC-BY-NC.txt). Credit Liz Stanley; no commercial use.
