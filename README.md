# CBC Forecast

**What will this year's Christmas Bird Count find, and does the weather change it?**

A Christmas Bird Count (CBC) is a one-day bird census inside a fixed circle 15 miles across, run every winter since 1900. CBC Forecast takes a circle's count history, decades of weather, river, lake ice, snow, and land-cover records, and the forecast for count day, and predicts which species the count will likely find, how many of each, and the species total. Then it tests whether the weather earns its place in that prediction. It runs for any count circle, from that circle's Audubon CBC raw data download.

**Example run:** Bloomington, Minnesota. Its [CBC Forecast](https://bloomingtoncbc.org/cbc-forecast/) on bloomingtoncbc.org updates every morning for the two weeks before count day, through count day itself.

## Try it

See what it does in a minute or two, with only [uv](https://docs.astral.sh/uv/) installed. No Audubon data, Docker, database, or clone:

```sh
uvx --from git+https://github.com/lizmstanley/cbc-forecast cbc-forecast try
```

`try` forecasts the example circle, Bloomington, from the model file the site publishes and today's public weather, river, snow, and lake ice readings, then opens the forecast page in your browser. The model file holds only derived values fitted from Bloomington's Audubon download. `try` keeps it, and the page, in `~/.cache/cbc-forecast/` (or `$XDG_CACHE_HOME/cbc-forecast/`), and downloads the model file again once it's a day old.

- It forecasts Bloomington's next count, December 19, 2026, so with no `--date` it runs in the two weeks before that count. `--date 2026-12-20` forecasts another day, from today to about two weeks out, the reach of the weather forecasts.
- `--participants 78` sets the expected counters, as for `forecast`.
- `--model bloomington-model.json` uses your own copy of the model file instead of downloading it.
- `--no-open` writes the page without opening it.
- Without `EBIRD_API_KEY` in the environment or a `.env` file, it says the "seen this week" flags are off and runs without them.
- A model file newer than your copy of CBC Forecast can read stops it with a note to update: `uvx --refresh --from git+https://github.com/lizmstanley/cbc-forecast cbc-forecast try`.

To forecast your own circle, see [Quickstart](#quickstart).

## What it found

Bloomington's results, from 60 counts, 1967 to 2025:

- **Cold sends gulls away.** Compared with the counts just before it, counts in the mildest third tallied a median of 0.83 times their recent gull average, and counts in the coldest third 0.04 times. Freezing degree-days before the count carry it. Gull totals also rose sharply from 1992 to 2012 and fell after, so each count is compared with its own recent counts to keep that out, and the gap holds with the 10 counts after each change left out. It's the reverse of gulls crowding onto the last open water.
- **Open lakes keep ground feeders around.** In counts where some metro lakes were still open, counters found about 2 more ground-feeding species (13.6 compared with 11.6), with more lingering blackbirds and sparrows and about twice the juncos. That holds after allowing for the cold, but rests on 8 such counts: a lead, not a finding.
- **Weather barely moves whether a species is found.** For found or not, weather passes the tests for no species group. Most of the skill comes from turnout, the long-term trend, and each species' recent history.
- **Wind and precipitation type don't pass either.** Wind alone, snow, rain, freezing rain, fog, gusts, wind chill, and the wind from the north before the count, each tested alone, pass for no species group. Most lean the expected way, with fewer small birds found in wind and gusts, but none by more than chance gives.
- **The numbers forecast beats a species' own 10-count average for 71 of 80 species**, and its 80% range held the real number in 77% of held-out years.
- **The species total is hard to beat.** A plain 10-count average predicts it about as well as the full model (mean miss 6.3 vs. 6.7 species), so the forecast shows both.

## How it works

- **Data:** CBC results, airport and climate-station weather, river flow, lake ice, northern snow depth, and 41 years of land cover clipped to the circle, all in PostGIS.
- **Model:** for each species, a ridge logistic regression for found or not, and a ridge regression on log(number + 1) for how many.
- **Testing:** every score comes from held-out years, each count predicted by a model that never saw it. An input stays only if it beats the same input shuffled across years (shuffled within decades), with a false discovery rate correction across the 40 tests.
- **Forecast:** the National Weather Service forecast within 7 days, Open-Meteo out to 16, plus recent eBird sightings in the circle and the Finch Research Network's winter outlook. It runs from a model file fitted once per download, which holds only derived values. A daily GitHub Action builds it and publishes it to the site.
- **Stack:** Python 3.14, PostGIS, NumPy, scikit-learn, uv, ruff, strict mypy, and pytest.

The full method, with the numbers behind each choice and its known limits, is in [`docs/method.md`](docs/method.md).

## Data sources

- **CBC results:** the base data is your own Audubon CBC raw data download, from a data request at [Audubon's CBC data page](https://www.audubon.org/community-science/christmas-bird-count/explore-christmas-bird-count-data), used under Audubon's CBC data terms of use. It gives each count's species and numbers, and its effort as field counters and party hours. If you publish work that uses CBC data, such as a forecast page or a post, complete Audubon's online data use form on that page. Supplements only add counts newer than the download: for Bloomington, the MOU's published CBC results ([Minnesota Ornithologists' Union](https://moumn.org/CBC/)). A circle without a download can load the MOU's published CBC results or Audubon report files instead. The forecast credits Audubon first, with its credit line and its requested citation, then the MOU as a supplement.
- **Forecast:** the [National Weather Service](https://www.weather.gov/documentation/services-web-api) forecast for count day, and past its range, the [Open-Meteo](https://open-meteo.com) forecast ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), free for non-commercial use).
- **Weather:** hourly airport observations (ASOS) and daily climate records near the circle, for Bloomington those for Minneapolis-St. Paul, Duluth, Grand Rapids, and International Falls from the [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/) (IEM) at Iowa State University, and IEM's [daily reanalysis](https://mesonet.agron.iastate.edu/iemre/) (IEMRE) of temperature at each circle's center before its counts, for water ice.
- **Rivers:** daily discharge and water temperature from U.S. Geological Survey stream gauges, through the [USGS Water Data APIs](https://api.waterdata.usgs.gov/).
- **Land cover:** [Annual National Land Cover Database](https://www.mrlc.gov/data) (Annual NLCD) from the Multi-Resolution Land Characteristics Consortium (MRLC).
- **Lake ice:** ice-in and ice-out dates from the [Minnesota DNR](https://www.dnr.state.mn.us/ice_in/index.html) State Climatology Office, as LakeFinder shows them.

## Quickstart

Requires Docker and [uv](https://docs.astral.sh/uv/), plus your own Audubon CBC download (see [Data sources](#data-sources)). No clone needed.

Run any command without installing:

```sh
uvx --from git+https://github.com/lizmstanley/cbc-forecast cbc-forecast --help
```

Work in one folder: commands read `circles/` and `.env` in the current directory and write `models/`, `forecasts/`, `output/`, `results/`, and `.cache/` there. Put your download in an `audubon/` folder there. Then install, and forecast your circle's count with its code in Audubon's data (`MNBL` for Bloomington) and the count date:

```sh
uv tool install git+https://github.com/lizmstanley/cbc-forecast
cbc-forecast run MNBL --data audubon/20250205_FullSet_AllCountries_AllYears_CBC_Data_Request.zip --date 2026-12-19
```

`run` does each step below in order, prints each one and how long it took, and opens the forecast page in your browser:

1. Starts the database (`db up`). Without Docker or Docker Compose, it stops before anything else and says where to get them.
2. Writes the circle's settings, `circles/mnbl.toml`, if there are none (`init`). Read the file over afterward: each source says why it was picked, and you can change any of them (see [Circle settings](#circle-settings)). Once the file exists, `run` uses it, and stops if its download path isn't the `--data` you passed.
3. Loads the counts and the weather, snow, lake ice, and river records (`load-cbc`, `load-airport-weather`, `load-north-snow`, `load-lake-ice`, `load-rivers`), and stores the circle's boundary.
4. Fits the model (`fit-model`), writing results to `output/mnbl/` and the model file to `models/mnbl.json`.
5. Forecasts the count from the model file (`forecast --model models/mnbl.json --open`).

The first run takes most of an hour. For Bloomington, writing the settings took 6 minutes, the airport weather 9, and the fit 15. The river records can add up to an hour when USGS slows its answers. Downloads are cached, so a run that stops partway picks up quickly. Next to the model file, `models/mnbl.inputs.json` keeps a SHA-256 hash of the download, the settings file, and each report files supplement, and the date Audubon's citation gives. A later run whose hashes and date match skips steps 3 and 4 and only forecasts, which takes a few minutes, most of it downloading. A new download, an edited settings file, a changed report files supplement, or a new citation date loads and fits again. A new count on the MOU's site doesn't change a hash: to add it, delete `.cache/moumn/` and `models/mnbl.inputs.json`. The forecast refreshes the weather, river, snow, and lake ice records for its own window on every run.

- `--participants 70` sets the expected counters, as for `forecast`.
- `--no-open` writes the page without opening it.
- `--with-land-cover` also runs `load-land-cover`. Land cover feeds the write-up, not the forecast, and it's the slowest load.

`cbc-forecast db down` stops the database and keeps its data. PostGIS listens on `127.0.0.1:5433`, database and user `cbc_forecast`. Port 5433 leaves 5432 free for another local Postgres.

### Step by step

Each step of `run` is also its own command:

1. Start the database:

   ```sh
   cbc-forecast db up
   ```

   `db up` starts PostGIS in Docker from the compose file that ships with the package and waits until it is ready. Without Docker, it says what to install.

2. Write your circle's settings:

   ```sh
   cbc-forecast init MNBL --data audubon/20250205_FullSet_AllCountries_AllYears_CBC_Data_Request.zip
   ```

3. Load the counts and the weather, river, lake ice, snow, and land cover records:

   ```sh
   for command in load-cbc load-airport-weather load-north-snow load-lake-ice load-rivers load-land-cover; do
     cbc-forecast $command --circle mnbl
   done
   ```

4. Fit the model, then forecast a count. `--out` keeps your fit apart from other runs. `fit-model` also writes the model file, `models/mnbl.json`, which holds only derived values; the forecast reads it, so after this step it needs no counts loaded (see [From the model file](#from-the-model-file)):

   ```sh
   cbc-forecast fit-model --circle mnbl --out output/mnbl
   cbc-forecast forecast --circle mnbl --date 2026-12-19 --model models/mnbl.json
   ```

The eBird flags are optional: put `EBIRD_API_KEY=<your key>` in a `.env` file in that folder. See [Recent eBird sightings](#forecast-a-count).

### From a clone

To change the code, clone the repository and work from its root, where `audubon/`, `.env`, `models/`, and `output/` are gitignored. `results/` holds the published Bloomington results. Prefix each command with `uv run`:

```sh
git clone https://github.com/lizmstanley/cbc-forecast
cd cbc-forecast
uv sync
uv run cbc-forecast db up
```

The database's Compose project is `cbc-forecast`. If your database came from a clone in a folder of another name, set `COMPOSE_PROJECT_NAME` to that folder's name for `db up` and `db down`, or it starts an empty database.

Checks:

```sh
uv run ruff format --check
uv run ruff check
uv run mypy
uv run pytest
```

`pytest` runs tests in parallel on every CPU core. Each worker creates its own database on the server `DATABASE_URL` names (the local database by default), migrates it, and drops it at the end; pass `-n 0` to run one test at a time.

## Circle settings

Each count circle has one settings file in [`circles/`](circles/), and every command reads it. [`circles/bloomington.toml`](circles/bloomington.toml) is the default in a clone; pass `--circle <name>` to any command to use `circles/<name>.toml` instead.

```toml
time_zone = "America/Chicago"   # count days and weather windows are local days here

[center]                        # the circle's center, from its compiler or the MOU's circle page
lat = 44.8127
lon = -93.2199

# The bird counts: your own Audubon CBC raw data download, requested at
# https://www.audubon.org/community-science/christmas-bird-count/explore-christmas-bird-count-data
# Use follows Audubon's CBC data terms of use. If you publish work that uses CBC data,
# such as a forecast page or a post, complete Audubon's online data use form on that page.
[audubon_download]
audubon_code = "MNBL"           # the circle's code in Audubon's data
path = "audubon/20250205_FullSet_AllCountries_AllYears_CBC_Data_Request.zip"  # zip or folder
accessed_on = 2026-12-09        # the day you received the download, for Audubon's citation

# Supplements only add counts newer than the download's last count.
[[supplement]]                  # supplement 1: the MOU's published CBC results
source = "mou"
circle_id = 157                 # the cid in the circle's page URL on the MOU site

# [[supplement]]                # supplement 2, if needed: your own reports for a newer count
# source = "file"
# path = "audubon/newer_counts"

[airport_weather]
hourly_stations = ["MSP", "FCM"]  # IEM ASOS ids; the first is preferred, the rest fill gaps
daily_station = "MNTMSP"          # IEM daily climate record for snow depth and precipitation
daily_network = "MNCLIMATE"       # the IEM network that record belongs to

[north_snow]                      # optional: daily climate records up north
daily_stations = ["MNTDLH", "MN3303", "MNTINL"]
daily_network = "MNCLIMATE"

[lake_ice]                        # optional: lake ice-in and ice-out dates
source = "mn_dnr"                 # the Minnesota DNR, the only source so far
lakes = [
    { dnr_lake_id = "19002100", name = "Alimagnet" },
    # ...
]
regional_lakes = [                # optional: lakes across the wider region
    { dnr_lake_id = "04013000", name = "Bemidji" },
    # ...
]

[rivers]                          # optional: USGS stream gauges in or near the circle
gauges = [
    { site_id = "USGS-05330000", river = "Minnesota River", name = "Minnesota River near Jordan, MN" },
    # ...
]
ice_gauges = [                    # optional: gauges upstream, for river ice
    { site_id = "USGS-05325000", river = "Minnesota River", name = "Minnesota River at Mankato, MN" },
    # ...
]

[expected_effort]                 # optional: this year's expected effort, for the forecast
party_hours = 150
feeder_hours = 20
```

The bird counts come from `[audubon_download]`, with any `[[supplement]]` entries after it (see [From your own Audubon CBC data](#from-your-own-audubon-cbc-data)). A circle without a download sets `[results]` instead, to the MOU's published CBC results (`source = "mou"` and `circle_id`) or to Audubon report files; it takes no supplements. Every other field is required except `accessed_on` in `[audubon_download]`, the date Audubon's citation gives (see [Both](#both)), and the `[north_snow]`, `[lake_ice]`, `[rivers]`, and `[expected_effort]` tables, and the `regional_lakes` and `ice_gauges` lists in them: a circle without one of the first three skips `load-north-snow`, `load-lake-ice`, or `load-rivers`, and one without a list skips that measure. `[expected_effort]` takes any of `party_hours`, `foot_miles`, `car_miles`, `feeder_hours`, `owling_hours`, and `owling_miles`, each 0 or more, and `forecast` uses them in place of the recent mean (see [Forecast a count](#forecast-a-count)). A missing field, or one with the wrong type or shape, stops the command and names the file and field. Commands look for `circles/` in the current directory, so run them from your working folder.

### Add a circle

```sh
cbc-forecast init <code> --data <download>
```

`init` writes `circles/<code in lowercase>.toml` from your Audubon download and public listings. It reads the circle's name and its latest count's center from the download's species report, on your computer. Only the center goes out, to the services below. Each source in the file comes with a comment saying how it was picked, and a source the area lacks is left out with a comment saying what was searched, so the loaders skip it.

- **Time zone:** [Open-Meteo](https://open-meteo.com)'s time zone at the center.
- **Airport weather:** IEM's network list, which gives each network's area, then the station lists of the networks near the center, across state lines. The hourly stations are the 2 nearest online airports within 60 km whose hourly archive begins by 1990. The daily record is the nearest one within 60 km with snow depth on at least 90% of count-season days (December 14 to January 5) since 1965, IEM's threaded city records (such as `MNTMSP`, which joins the downtown and airport records) first. Listings don't say how much snow depth a record has, so `init` downloads each candidate's record since 1965 to check, up to 8 of them. Where snow is rare and no record reaches 90%, it takes the one checked with the most.
- **Snow depth up north:** up to 3 records 150 to 500 km away and at least 150 km farther north, checked the same way, threaded records first, all in one IEM network.
- **Lake ice:** every lake in the Minnesota DNR's ice-in list within 20 km of the center with at least 25 ice-in reports.
- **Rivers:** a river runs through the circle when USGS lists a stream gauge on it inside the circle; for each, the nearest gauge on it within 50 km whose daily discharge record begins by 1990 and is still running.

It takes a minute or two, most of it reading the download and checking snow depth records. The bird counts come from `[audubon_download]`. The supplements go in commented out, since `init` can't find them: for an MOU circle, set `circle_id` to the `cid` in the circle's page URL on the [MOU site](https://moumn.org/CBC/). `init` won't replace a settings file you've edited; pass `--force` to start over.

`init` doesn't write `regional_lakes` or `ice_gauges`; add them by hand, as Bloomington's settings do.

For Bloomington, `init MNBL` picks the same lakes, river gauges, and daily record as [`circles/bloomington.toml`](circles/bloomington.toml), which was written by hand. The hourly stations differ: St. Paul downtown (STP) is nearer than Flying Cloud (FCM). Up north it picks Duluth, International Falls, and Isle, where the hand-written file has Grand Rapids for Isle.

To write the settings by hand instead, copy `circles/bloomington.toml` to `circles/<name>.toml`, with `<name>` in lowercase letters, digits, `-`, and `_`, and set each table. Without a download, replace `[audubon_download]` with `[results]`: for an MOU circle, `source = "mou"` and `circle_id`. Then run the loaders and the forecast with `--circle <name>`.

### Adapting to your circle (AI skill)

This repository bundles a cross-tool Agent Skill at `.agents/skills/adapt-circle/SKILL.md` (with a local validator at `.agents/skills/adapt-circle/scripts/check_setup.py`) to help set up a new CBC circle, validate an Audubon download (zip or folder), tune regional settings (`ice_gauges`, `[[supplement]]`, state lake-ice options), update `species_groups.csv` for non-Minnesota species, and choose neighboring `--region` codes for `pooled-fit`.

- **Codex, Gemini CLI, GitHub Copilot, Antigravity:** discover `.agents/skills/adapt-circle/SKILL.md` and root `AGENTS.md` automatically.
- **Claude Code:** loads `CLAUDE.md` (which imports `AGENTS.md`) and reads `.agents/skills/adapt-circle/SKILL.md` on demand.

Ask your assistant to use the `adapt-circle` skill with your circle code, target count date, and Audubon download path, or run the validator directly:

```sh
python3 .agents/skills/adapt-circle/scripts/check_setup.py \
  --data audubon/CBC_Data_Request.zip --circle MNBL \
  --toml circles/bloomington.toml --check-species-groups
```

## Load CBC results

```sh
cbc-forecast load-cbc
```

For a circle set to `[results] source = "mou"`, this loads every count year from the MOU's published CBC results: the count date; each species with the number seen, the count week flag, and the MOU's status mark; and the number of participants.

- **Polite fetching.** It waits at least one second between requests, retries HTTP 429 and 503 with growing waits, and keeps each page it fetches in `.cache/moumn/` (gitignored, since the MOU's pages are All Rights Reserved). A rerun reads the cache, so it makes no requests and stores the same rows. Delete the cache to pick up a new count year.
- **Cross-check.** Each year's results page is the source, since only it gives the count date and the count week flag. The loader also reads the circle's all-years species table and checks every species and year with the results pages. A species found only in count week shows 0 in both. Any difference stops the load and names the species, the year, and both numbers, so a page parsed wrong never stores wrong numbers. The table is cached with the other pages, so if the MOU corrects a past count, delete the cache to fetch both again.
- **Participants.** The MOU publishes no turnout table, but each species chart on a circle's results has a second line for the number of participants per year. The loader reads that line, using the chart's own axis labels, from the species seen in the most years, and adds more species until every year has a value. When two charts disagree on a year, the load stops. The chart adds one participant value for each time the MOU's published weather summary lists a count, so the loader divides a year's value by the number of real entries for that year: Bloomington's 2018 chart shows 142 for two identical entries, which loads as 71. All-zero placeholder entries add an amount no public page shows, so a year with placeholders, with entries that differ, or with a value that doesn't divide evenly keeps its best estimate and is listed at the end of the run as approximate. The weather summary's codes go through the same mapping file as `load-weather`, so an unknown code stops this load too. A year no chart covers, or that shows 0, loads with no participant count. Party hours are only on the compiler login page, so they're not loaded.
- **Status marks.** The same species table marks each species in each year it was recorded, count week included, as Occasional, Rare, or First Winter Record in County, or leaves it unmarked. Each species row stores that year's mark as `mou_status`: `occasional`, `rare`, `first`, or `plain` for no mark. A database loaded before marks were stored has none, and `forecast` stops until `load-cbc` runs again.
- **Species names.** The MOU already shows each species under its current name, and Audubon files use names as of the early 2010s. [`species_names.csv`](src/cbc_forecast/cbc_results/species_names.csv) maps every name reported so far to the species it counts as, which folds forms like `Redpoll (Hoary)` into `Redpoll` and renames older names like `Herring Gull` to `American Herring Gull`. Audubon reports some birds under a two-species name. `Wilson's/Common Snipe` maps to `Wilson's Snipe` for every circle, since Common Snipe in North America is a rare visitor to western Alaska. A split whose current name depends on where the circle is maps to the species found in Minnesota: `Pacific/Winter Wren` to `Winter Wren` and `Marsh Wren` to `Eastern Marsh-Wren`. For a circle in the West, change those rows before loading. A two-species name that stays unresolved, like `Greater/Lesser Scaup`, maps to a ` sp.` name such as `scaup sp.`, so it adds no species to the count. A name not in the file loads as reported and is listed at the end of the run, so it can be added. An Audubon subspecies group whose species is in the file takes that species' name (see [From your own Audubon CBC data](#from-your-own-audubon-cbc-data)).

### From your own Audubon CBC data

```toml
[audubon_download]
audubon_code = "MNBL"           # the circle's code in Audubon's data
path = "audubon/CBC_Data_Request.zip"   # the zip as Audubon sends it, or its unzipped folder
accessed_on = 2026-12-09        # the day you received the download; needed for a folder
```

Or, for per-circle report files instead of a download, in place of `[audubon_download]`:

```toml
[results]
source = "audubon"
audubon_code = "MNBL"
files = ["audubon/count_report.csv"]
```

A compiler of any circle can load its history from Audubon's CBC data. The command reads only the data you point it at and never contacts Audubon.

1. Request your data on [Audubon's CBC data page](https://www.audubon.org/community-science/christmas-bird-count/explore-christmas-bird-count-data): the full download from a raw data request, or your circle's historical results from the online portal (the count report). Audubon's [terms of use](https://www.audubon.org/content/policy-regarding-use-christmas-bird-count-data) forbid automated access to the portal, so download by hand.
2. Put the download (the zip as Audubon sends it, or its unzipped folder) or the report files in `audubon/` in this folder. `audubon/` is gitignored, so the data stays on your machine. Save a portal report as CSV (from Excel, save each sheet as its own CSV file).
3. In the circle's settings, set `[audubon_download]` or `[results]` as above, with the path from your working folder, and run `load-cbc --circle <name>`. The database gives the circle an id the first time, and the other commands find it by the code, so run `load-cbc` first. Reloading the same circle keeps its id and replaces its rows, so a second load of the same data stores the same rows.

Loading works for any circle. `load-land-cover` and `forecast` need a circle in the contiguous US, the area Annual NLCD and the NWS forecast cover. `fit-model` stops and names any modeled species missing from [`species_groups.csv`](src/cbc_forecast/model/species_groups.csv), which lists Bloomington's species; add them and rerun.

#### The full download

The download holds every circle in the hemisphere in four reports, found by the end of their file names. The loader streams each report and keeps only the circle's rows, so it needs little memory, and a load takes about 20 seconds. Columns are matched without case or punctuation:

| Report | Columns read |
|---|---|
| `*_CBC_Circle_Species_Report.csv` | `abbrev`, `name`, `latitude`, `longitude`, `count_yr`, `cnt_dt`, `com_name`, `sci_name`, `how_many` |
| `*_CBC_Effort_Summary_Report.csv` | `abbrev`, `count_yr`, `field_counters`, `feeder_hrs`, `nocturnal_hrs`, `nocturnal_distance` |
| `*_CBC_Effort_Many_Types_Report.csv` | `abbrev`, `count_yr`, `description`, `distance`, `distance_unit`, `hours` |
| `*_CBC_Weather_Report.csv` | `abbrev`, `count_yr`, `min_temp`, `max_temp`, `min_wind`, `max_wind`, `wind_direction`, `max_snow`, `still_water`, `moving_water`, `am_cloud`, `pm_cloud`, and the AM and PM rain and snow conditions |

- **Effort.** Participants are `field_counters`, the field observers, without feeder watchers. Party hours are the sum of `hours` over each way parties traveled. Miles on foot and by car are the sum of `distance` over the `foot` and `car` rows, with kilometers turned into miles; a count with travel rows but none for one way has 0 miles for it, and a row whose distance is negative or whose unit is neither miles nor kilometers, or a count with no row naming a way of travel, leaves those miles blank. Feeder hours are `feeder_hrs`, and owling hours and miles are `nocturnal_hrs` and `nocturnal_distance`, taken as miles. Rows that repeat another row exactly count once. Summary rows for one count that give different counters stop the load; summary rows that differ on a feeder or owling value, or give a negative one, leave it blank and log a warning. The `feeder_hrs`, `nocturnal_hrs`, `nocturnal_distance`, `description`, `distance`, and `distance_unit` columns are optional; a report without them leaves those values blank.
- **Center.** The latest count's `latitude` and `longitude`, stored on `cbc_circle` as `audubon_center`. Set `[center]` in the settings to the same point; `load-land-cover` stores that one as the circle's `center`.
- **Weather.** `load-cbc` stores the count-day weather in `cbc_count_weather`, in the report's units (°F, mph, inches): low and high temperature, rounded to whole degrees; low and high wind, with the day's one wind direction on both; `max_snow` as the snow depth; still water as lake ice and moving water as stream ice. Cloud keeps Audubon's terms (`clear`, `partly_clear`, `partly_cloudy`, `cloudy`, `fog`, `local_fog`). Each half day's precipitation is the heaviest rain and snow any party reported: `none`, `light_rain`, `heavy_rain`, `light_snow`, `heavy_snow`, or `rain_and_snow`. `Unknown`, blank, and a negative wind speed load as blank, and a day with nothing recorded stores no row. A value the loader doesn't know stops the load and names the column and row.
- **Skipped.** Effort and weather for a count that loads no species are listed in the log and skipped.

#### Counts newer than the download

A download stops at the last count Audubon had when it was sent. Supplements add the counts after it:

```toml
[audubon_download]
audubon_code = "MNBL"
path = "audubon/CBC_Data_Request.zip"

# Supplements only add counts newer than the download's last count.
[[supplement]]                  # supplement 1: the MOU's published CBC results, Minnesota circles
source = "mou"
circle_id = 157

[[supplement]]                  # supplement 2: your own reports, a folder or zip
source = "file"
path = "audubon/newer"
```

Supplements are numbered in the order listed, and messages name them that way.

- **What loads.** From each supplement, only counts with a count number above the download's last count, with their species numbers, count-week species, participants and party hours, and count-day weather where the supplement has them. Counts the download has come only from the download. A circle with no `[[supplement]]` entries loads the download alone.
- **The MOU.** `circle_id` is the `cid` in the circle's page URL on the [MOU site](https://moumn.org/CBC/). The loader reads the circle's results the same way as [Load CBC results](#load-cbc-results), with the same checks, one-second spacing, and `.cache/moumn/` cache, so the first load fetches every count year's page and a new count year needs the cache deleted. A supplement that adds no count is named in a warning. Participants come from the MOU's charts; party hours aren't published. MOU status marks aren't stored for these counts, since the download's counts have none to compare them with.
- **Your own reports.** A folder or zip with files named like the download's reports. `*_CBC_Circle_Species_Report.csv` is required, with the columns in the table above (`latitude` and `longitude` may be blank); the effort and weather reports are optional. Use it for a count the download doesn't have yet.
- **Checks.** The load stops when two supplements give the same count, naming the count and both supplements, or when a supplement's count year isn't 1899 plus its count number.
- **Credit.** Each count's `source` is stored on `cbc_count`. A forecast for a circle with counts from the MOU credits the MOU's published CBC results as a supplement after Audubon's credit line and citation, and the turnout sentence names both.

#### Report files

The loader finds each file's header row (title lines above it are skipped) and reads only these columns, matched without case or punctuation:

| Report | Columns |
|---|---|
| Count report | `COUNT NAME`, `COUNT CODE`, `YEAR` (like `2023 [124]`), `COUNT DATE`, `NUM. PARTICIPANTS`, `NUM. HOURS`, `SPECIES` (like `American Coot [Fulica americana]`), `NUMBER` |
| Raw data species report | `ABBREV`, `NAME`, `COUNT_YR`, `CNT_DT`, `COM_NAME`, `HOW_MANY` |
| Raw data effort report (optional) | `ABBREV`, `COUNT_YR`, `FIELD_COUNTERS`, `HOURS` |

- **Participants and party hours.** Participants are `NUM. PARTICIPANTS` or `FIELD_COUNTERS`, the field observers, without feeder watchers. Party hours are `NUM. HOURS`, or the sum of the effort report's `HOURS` over each way parties traveled. With only the raw data species report, both are blank, and a 0 loads as blank.
- **Checks.** The load stops and says why when a file is passed twice, the files hold more than one circle, effort for a count comes from more than one file, or the files mix the count report with raw data reports. It also stops when the files are for a different circle code than the settings name.
- **Not loaded.** Count-day weather: the portal's report files don't include it. Use the full download, whose weather report `load-cbc` loads. For `load-land-cover`, set `[center]` in the settings to the circle's `LATITUDE` and `LONGITUDE` from the file.

#### Both

- **Count year.** Audubon numbers counts from the 1900-1901 season, so count 124 is the 2023 count year.
- **Count week.** A number of 0 means seen in count week but not on count day, and loads with the count week flag. A blank number means not found, so no row. A count whose rows all lack a number isn't loaded.
- **Species names.** Names go through [`species_names.csv`](src/cbc_forecast/cbc_results/species_names.csv). A subspecies group the file doesn't list, such as `Dark-eyed Junco (Slate-colored)`, takes the current name of the species it names.
- **Checks.** The load stops and says why when the data lists a species twice in a count, or gives one count different dates or efforts.
- **Not loaded.** Editor comments, and from [report files](#report-files), feeder, owling, and travel miles. Compiler and participant names are never read. The model leaves out a count with no participants. Pick airport stations near the circle as in [Add a circle](#add-a-circle).

Audubon's terms of use apply to the data and to anything you publish from them. Raw data is for your own use and isn't shared, and keeping it in a permanent, queryable database needs Audubon's written permission, so check with Audubon (cbcadmin@audubon.org) that your use fits before loading. If you publish work that uses CBC data, such as a forecast page or a post, complete Audubon's online data use form on [Audubon's CBC data page](https://www.audubon.org/community-science/christmas-bird-count/explore-christmas-bird-count-data). Published results such as the forecast carry Audubon's required credit line:

> CBC data assets are provided by the National Audubon Society and through the generous efforts of Birds Canada and countless volunteers across the Western Hemisphere.

They also carry the citation Audubon asks for, with links to [audubon.org](https://www.audubon.org) and [christmasbirdcount.org](https://www.christmasbirdcount.org). Its date is the day you received the download, which `load-cbc` logs with where it came from. Set it as `accessed_on` in `[audubon_download]`, a date such as `2026-12-09`. Without it, a zip gives its own file date on disk, the day your browser saved it, which a copy that changes the file date also changes. An unzipped folder needs `accessed_on`, since its reports keep the date Audubon wrote them, so `load-cbc` stops and asks for it. A new date, from `accessed_on` or the zip, makes `run` load and fit again. For per-circle report files, the date is the newest file's date. For a download received December 9, 2026:

> National Audubon Society (2026). The Christmas Bird Count Historical Results [Online]. Available https://www.christmasbirdcount.org [December 9, 2026]

### Tables

`cbc_circle` (with its results `source`, `mou` or `audubon`, the Audubon circle code, the center from an Audubon download, and `audubon_accessed_on`, the date accessed the citation gives; a circle loaded without that date stops `fit-model` and `forecast` until you run `load-cbc` again), `cbc_count` (one row per count year, with `party_hours`, `foot_miles`, `car_miles`, `feeder_hours`, `owling_hours`, and `owling_miles` when the source gives them, and the count's `source`: `mou`, `audubon`, or `file` for your own reports), and `cbc_species_count` (one row per species reported, with `reported_name`, the mapped `species`, and `mou_status`; Audubon rows have no `mou_bird_id` or `mou_status`). Two reported forms can map to the same species in a year, so sum by `species` when counting individuals. Migrations in `src/cbc_forecast/migrations/` run in order at the start of each load. Set `DATABASE_URL` to load somewhere other than the local PostGIS.

## Load count-day weather

```sh
cbc-forecast load-weather
```

> [!NOTE]
> With Audubon's full download, skip this step. `load-cbc` already loads the count-day weather from the download's weather report. `load-weather` is only for a circle loaded from the MOU's published CBC results, and it stops for an Audubon circle.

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

## Load airport weather

```sh
cbc-forecast load-airport-weather
cbc-forecast load-airport-weather --date 2026-12-19
```

The first form loads weather for every count date of the circle in `cbc_count`, so run `load-cbc` first. The second loads one date, such as an upcoming count. Each date's window is that day and the 14 days before it, as local days in the circle's time zone. The stations come from the circle's settings; Bloomington's are below.

- **Hourly observations** come from IEM's [ASOS download service](https://mesonet.agron.iastate.edu/request/download.phtml): routine hourly reports of temperature, wind speed and direction, gusts, present-weather codes (such as `-SN BR`), and the sky cover of each cloud layer (such as `FEW BKN`) from Minneapolis-St. Paul (`MSP`, from 1931) and Flying Cloud (`FCM`, from 1983 with gaps). One request per station per window. A database loaded before direction, gusts, present weather, or sky cover were stored has them blank: run `load-airport-weather` again, which downloads each window fresh, since the request changed.
- **Snow depth and precipitation** come from IEM's [daily climate data](https://mesonet.agron.iastate.edu/request/coop/fe.phtml) for the Minneapolis-St Paul Area threaded record (`MNTMSP`), which joins the downtown and airport records. Its daily snow depth starts in 1899, and since 1966 it misses only part of March and April 1997, so it covers every count season. The airport's own climate station (`MN5435`) starts snow depth in 1938, and IEM's ASOS daily summaries have no snow depth for MSP in the 1960s. A missing value loads as null. A trace loads as 0.0001, as IEM reports it. Hourly reports carry no snow depth, and before the 1990s only some hours carry precipitation, so both come from the daily record.
- **Polite fetching.** IEM answers requests a bare second apart with HTTP 429, so the loader waits two seconds between requests. When IEM still answers 429 (or 503), the loader waits and tries again: as long as a `Retry-After` header asks, else 5 seconds doubling each try, at most 2 minutes per wait. It logs each wait and stops after 6 tries, naming the URL. Downloads are kept in `.cache/iem/` (gitignored). A window that ended less than three days ago is downloaded fresh each run instead, because IEM is still filling it in. A rerun replaces each window's rows, so it stores the same rows. A download that does not parse stops the load and names its URL; delete its file in `.cache/iem/` and rerun.

Tables: `weather_hourly` (one row per station and report, in UTC) and `weather_daily` (one row per day of the daily record). The function `airport_weather_on(date, daily_station, time_zone)` gives one row per hourly station with readings in the date's window, with these measures:

- `low_f`, `high_f`, `mean_wind_mph`: from the count day's hourly reports.
- `freezing_degree_days`: the sum over the 14 days before the count of max(0, 32 °F minus the day's mean temperature), where a day's mean is the mean of its hourly readings.
- `snow_depth_in`, `precip_in`: the count day's values from the daily record, the same for both stations.

A day with fewer than 20 hourly readings gets no low, high, mean, or wind, and freezing degree-days stay null unless all 14 days before have a mean. Before a count, `freezing_degree_days` is ready once the day before is observed; the count-day values fill in on a rerun after the count.

`fit-model` also reads the hourly reports for the weather details it tests one at a time: the share of count hours with snow, rain, freezing rain, and fog, the strongest wind or gust, the lowest wind chill, and the wind from the north over the 3 days before (see [`docs/method.md`](docs/method.md#weather-one-input-at-a-time)).

Weather data courtesy of the Iowa Environmental Mesonet, Iowa State University.

## Load snow depth up north

```sh
cbc-forecast load-north-snow
cbc-forecast load-north-snow --date 2026-12-19
```

Deep snow up north can push seed eaters and raptors south toward the count. This loads daily snow depth for the stations in the circle's `[north_snow]` settings, for every count date of the circle in `cbc_count` and the 14 days before it, or for one date such as an upcoming count. `fit-model` tests it as a model input (see [Fit the weather model](#fit-the-weather-model)). Bloomington's stations:

| Station | IEM id | Record | Daily record starts |
|---|---|---|---|
| Duluth | `MNTDLH` | Duluth Area threaded record | 1871 |
| Grand Rapids | `MN3303` | Grand Rapids Forest Lab co-op station | 1915 |
| International Falls | `MNTINL` | International Falls Area threaded record | 1895 |

All three come from IEM's [daily climate data](https://mesonet.agron.iastate.edu/request/coop/fe.phtml), the same source as the MSP record, and each has snow depth on every Bloomington count day from 1967 through 2025. From December 1 to January 6 of every season since 1965, the only missing days are 8 at International Falls in the 2001 and 2002 seasons. Brainerd, the obvious central Minnesota choice, isn't used: its threaded record (`MNTBRD`) and co-op stations miss snow depth in most seasons since 1998. Grand Rapids stands in for it.

- **One request per date** asks for all three stations, with the same two-second spacing, retries, and `.cache/iem/` cache as `load-airport-weather`. A window less than three days past is downloaded fresh each run.
- **Upcoming counts.** Grand Rapids is a volunteer co-op station whose reports can arrive only after the month ends, so before a December count it may have no depth for any December day. Duluth and International Falls report daily.

Table: `north_snow_depth` (one row per station and day). The function `north_snow_on(circle_id, date)` gives, for each station, the snow depth on that date and its rank among that date and the circle's counts before it: 1 is the deepest, ties share a rank, and `counts_ranked` is how many of those dates have a reading. A count is ranked only among earlier counts, so its rank is what it would have been on its own count day. A day not yet observed has no depth and no rank, so before a count, pass the latest observed day, such as yesterday, to rank the latest depth among every past count. The view `cbc_count_north_snow` gives the same for every dated count.

Weather data courtesy of the Iowa Environmental Mesonet, Iowa State University.

## Load river gauges

```sh
cbc-forecast load-rivers
cbc-forecast load-rivers --date 2026-12-19
```

When lakes freeze, waterfowl and gulls crowd onto the rivers that stay open, and the Minnesota River runs through the Bloomington circle and meets the Mississippi inside it at Fort Snelling. This loads daily mean discharge and, where the gauge measured it, daily mean water temperature at each gauge in the circle's `[rivers]` table, for each of the circle's count dates and the 14 days before it, so run `load-cbc` first. `--date` loads one date instead, such as an upcoming count; USGS posts a day's mean the day after, so before a count the window fills up through yesterday.

Bloomington's gauges are the nearest on each river with a daily record that is still running:

| Gauge | USGS site | Discharge (ft³/s) | Water temperature (°C) |
|---|---|---|---|
| Minnesota River near Jordan, MN | [05330000](https://waterdata.usgs.gov/monitoring-location/USGS-05330000/) | from October 1934 | July 1973 to March 1999 |
| Mississippi River at St. Paul, MN | [05331000](https://waterdata.usgs.gov/monitoring-location/USGS-05331000/) | from March 1892 | October 1977 to December 1990 |

Jordan is upstream of the circle and St. Paul downstream of the confluence, so St. Paul carries both rivers. Discharge covers every count. Water temperature covers count days only from 1973 to 1997 at Jordan (11 counts) and 1977 to 1989 at St. Paul (12), since neither gauge has measured it since. The Minnesota River gauge at Fort Snelling State Park sits inside the circle, but its daily discharge runs only from 2004 to 2019, so it can't serve an upcoming count or most past ones.

The `ice_gauges` list loads the same way, for whether ice has reached the rivers feeding the circle. Bloomington's are the gauges upstream on the Minnesota, the Mississippi, and their larger tributaries whose records mark ice-affected days from the 1991 winter on: the Minnesota River near Jordan, at Mankato, and at Montevideo, the Mississippi River at Aitkin, the Crow River at Rockford, and the Rum River near St. Francis. Anoka, St. Cloud, Royalton, and Brainerd start marking later, so they're left out.

- **What's stored.** USGS's daily mean (statistic `00003`) for discharge (parameter `00060`) and water temperature (`00010`), as published, in ft³/s and °C. A day USGS gives no value for has no row. Each row keeps whether USGS has approved it and its qualifiers. Winter discharge often carries `ESTIMATED`, because ice on the river throws off the stage-to-flow rating, so USGS estimates it. USGS's daily values mark it only once a value is approved, and these gauges mark none before the 1991 winter.
- **Polite fetching.** One request per gauge per date, at least one second apart, with the same 429 and 503 retries as the other loaders. A download is kept in `.cache/usgs/` (gitignored) only once USGS has approved every value in it. Provisional values, such as the last year or so of counts and any upcoming count, can still change, so they're downloaded fresh on every run until approved. A rerun replaces each window's rows, so it stores the same rows. A download that does not parse stops the load and names its URL; if a saved copy is the one that fails, delete its file in `.cache/usgs/` and rerun.

Tables: `river_gauge` (one row per gauge, with its river) and `river_daily` (one row per gauge, day, and measure: `discharge_cfs` or `water_temp_c`). The function `river_on(circle_id, date)` gives one row per loaded gauge with a reading on that date, from any circle's settings, like `north_snow_on`: `discharge_cfs` and `water_temp_c`, and for each, its rank among that date and the circle's counts before it (1 is the lowest; ties share a rank) and how many of those dates have a reading (`counts_with_discharge`, `counts_with_water_temp`). A count is ranked only among earlier counts, so its rank is what it would have been on its own count day. Before a count, pass the latest day loaded, such as yesterday, to rank it among every past count. The view `cbc_count_river` gives the same for every dated count. `fit-model` tests discharge as a model input; water temperature can't be tested (see [Fit the weather model](#fit-the-weather-model)).

River data: U.S. Geological Survey, [USGS Water Data](https://waterdata.usgs.gov/), public domain.

## Load land cover

```sh
cbc-forecast load-land-cover
cbc-forecast chart-land-cover
```

`load-land-cover` stores the count circle and each land cover class's share of it for every year [Annual NLCD](https://www.mrlc.gov/data) covers (1985 onward). Run `load-cbc` first; the circle's row comes from it.

- **The circle.** The center comes from the circle's settings; Bloomington's is the junction of MN Highway 77 and Old Highway 13, as the MOU's circle page gives it. The boundary is a 7.5-mile radius buffer drawn in CONUS Albers Equal Area (EPSG:5070), the grid Annual NLCD is published on, and stored in `cbc_circle.boundary` in latitude and longitude (EPSG:4326).
- **Shares.** A pixel counts toward the circle when its center falls inside it. Each class's share is its pixel count over all pixels inside, by NLCD class code and name. A pixel inside with no data or a code outside the NLCD legend stops the load.
- **Fetching only the circle.** MRLC's web coverage service clips each year on the server, so a year is about 2 MB instead of a full CONUS raster. Requests ask for the box around the circle on the 30 m grid itself, so the pixels are MRLC's, not resampled. The service is slow and sometimes fails a request, so the loader waits up to 3 minutes for each, retries failures, and caches only complete responses (the coverage description, which lists the years, and each year's GeoTIFF) in `.cache/mrlc/` (gitignored). A rerun reads the cache and stores the same rows. Delete the cache to pick up a new year.

`chart-land-cover` charts each land cover group's share of the circle over time, from the stored shares, to `output/land_cover_<circle id>.png` (gitignored). Pass `--output-dir` to write it somewhere else.

Table: `land_cover_share` (one row per circle, year, and class present, with `pixel_count` and `share`).

Land cover data: Annual NLCD, U.S. Geological Survey and the Multi-Resolution Land Characteristics Consortium, [mrlc.gov](https://www.mrlc.gov/).

## Load lake ice

```sh
cbc-forecast load-lake-ice
```

This loads every ice-in and ice-out date the Minnesota DNR publishes for the lakes in the circle's settings, 9 Twin Cities lakes and 16 regional lakes for Bloomington, so each count can say whether the lakes had actually frozen, instead of reading ice from temperature alone. Run it again any time: each run downloads both records for every lake fresh, since DNR adds this winter's dates as they're reported, and replaces what's stored. `fit-model` tests the share of lakes frozen as a model input (see [Fit the weather model](#fit-the-weather-model)).

**Lakes.** Every lake in DNR's ice-in list within 20 km of the circle center with at least 25 ice-in reports, listed in the `[lake_ice]` table of [`circles/bloomington.toml`](circles/bloomington.toml). A circle without that table skips `load-lake-ice`. The circle's radius is 12 km, so 20 km takes in the Minneapolis chain of lakes; 25 reports leaves out lakes with only a few years.

**Regional lakes.** Every lake in DNR's ice-in list at or north of 45.5° N, from St. Cloud north, with an ice-in in at least 40 of the 59 winters from 1967 to 2025, listed as `regional_lakes`: 16 lakes from Big Watab near St. Cloud to Bemidji and Turtle. `fit-model` tests their share frozen as a separate measure from the local lakes'.

| Lake | Inside the circle | km from center | Winters with an ice-in | First and last |
|---|---|---|---|---|
| Alimagnet | yes | 7.6 | 35 | 1968 to 2014 |
| Crystal (Burnsville) | yes | 10.7 | 39 | 1973 to 2024 |
| Nokomis | yes | 10.8 | 34 | 1964 to 2025 |
| Harriet | no | 13.9 | 45 | 1963 to 2025 |
| Powderhorn | no | 14.7 | 27 | 1963 to 2025 |
| Bde Maka Ska | no | 16.1 | 45 | 1962 to 2024 |
| Lake of the Isles | no | 17.3 | 59 | 1912 to 2025 |
| Lower Prior | no | 17.6 | 34 | 1966 to 2025 |
| Loring | no | 18.1 | 28 | 1964 to 2025 |

Records have gaps: a lake's winters are the ones somebody reported, not every year between the first and last. The load logs each lake's count.

- **Source.** The JSON behind LakeFinder's "all ice in data" and "all ice out data" pages for each lake, one request per lake and event, at most one a second. DNR lists reports from several sources (the Pollution Control Agency, the State Climatology Office, and other DNR programs) side by side, sometimes days apart in the same winter. All are stored with their source. A download that doesn't parse stops the load and names its URL. A copy of each download is saved in `.cache/dnr/` (gitignored) for inspecting one that fails.
- **Winter.** A report belongs to the winter it falls in, numbered like the MOU's count year: a December or January ice-in and the next spring's ice-out share one winter.
- **Frozen by a date.** A lake is frozen when its latest report on or before the date that winter is an ice-in. So the earliest ice-in counts, and an ice-out before the date (a lake that froze and opened again) makes it open. A lake is open when its first ice-in that winter comes after the date, and unknown when DNR has no ice-in for that winter.

**DNR terms.** DNR's [disclaimers and policies](https://www.dnr.state.mn.us/aboutdnr/disclaimers_and_policies.html) provide the data as is, with no warranty, and claim copyright on the site's material: viewing and printing for personal and fair use is allowed, and republishing needs permission. So downloads stay in the gitignored cache, test data is made up, and the repo commits only summaries, never a lake's dates.

Tables: `lake` (one row per tracked lake, with DNR's id and location) and `lake_ice_report` (one row per lake, event, date, and source, with its `winter`). Views and a function:

- `cbc_count_lake_ice`: one row per count and lake, with `is_inside_circle` (null until `load-land-cover` stores the boundary), the winter's first `ice_in` and last `ice_out`, `frozen`, and how this count compares with the lake's past: `past_winters` (earlier winters with an ice-in), `past_winters_frozen` (how many of those were frozen by the same day of the season), and `typical_ice_in` (the median first ice-in, as a date this season).
- `cbc_count_lake_ice_total`: per count, `lakes` tracked, regional lakes included, `lakes_known` (frozen or open), and `lakes_frozen`.
- `lake_ice_on(date)`: the same per-lake measures for any date in the count season, such as an upcoming count, so this year's freeze-up so far can be set beside past counts. Many springs have no ice-out report, so a spring date can read frozen.

Lake ice data: Minnesota Department of Natural Resources, State Climatology Office.

## Fit the weather model

```sh
cbc-forecast fit-model
```

This fits, for each species, the chance it is found on count day and the number seen, and checks how well that predicts a year it never saw. It reads the database, so run `load-cbc`, `load-weather` (MOU circles only), and `load-airport-weather` first, and `load-north-snow`, `load-lake-ice`, and `load-rivers` for the candidate measures below; a circle whose settings leave one out skips that measure. Results and figures go to [`results/`](results/) (`--out` to change it), and a rerun on the same data writes the same files. It also writes the model file the daily forecast reads, `models/<circle>.json` (`--model` to change it; see [From the model file](#from-the-model-file)). That needs the circle's center, so run `load-land-cover` first. Fitting, validating, and testing the measures takes about an hour.

**Inputs.** Only what is known before count day, so the forecast can feed the same model: the count day's low and high temperature, mean wind, precipitation, and snow depth, the freezing degree-days over the 14 days before, the number of participants, and the count year. Airport weather comes from MSP, with FCM filling a value only where MSP has none. The weather counters record (ice, cloud, precipitation codes) is not an input, since no forecast gives it.

The model also takes each species' found rate over the 10 counts before. The species total rose from the 40s in the 1970s and 1980s to the 60s around 2000, and has fallen since, and a straight-line year trend can't follow that, while the rate over recent counts can. A count with no count before it has no rate, so the first count (1967) is never fitted or scored.

**What counts as found.** A species seen on count day (`number_seen > 0`). Count week birds don't count, and neither do entries like `gull sp.` that aren't identified to species. 1966 has no date or participants, so it's left out.

**The model.** For each species found in at least 5 years and missed in at least 5, a logistic regression on the standardized inputs, with L2 regularization at C = 0.1. Species found nearly every year (22) or in fewer than 5 years (47) get their found rate as their chance, and are listed as such in `species.csv`. The species total is the sum of the chances, and its 80% range comes from treating each species as an independent coin flip (a Poisson-binomial distribution).

**Validation.** Each year is held out in turn: the model is fitted on every other year, then predicts the held-out year. Two things it has to beat:

- History: the mean species total, or a species' found rate, over the 10 counts before the held-out year (fewer near the start).
- The same model without weather: participants, count year, and recent found rate only, fitted on the same years. This is what tells whether weather adds anything.

C = 0.1 was picked from 0.03, 0.1, 0.3, and 1 by this same validation, so the model's scores are slightly optimistic.

Over 58 held-out years (1968 to 2025):

| | Model | Without weather | History |
|---|---|---|---|
| Species total, mean absolute error | 6.7 | 6.7 | 6.3 |
| 75 modeled species, mean Brier score (lower is better) | 0.149 | 0.146 | 0.156 |
| Actual species total inside the model's 80% range | 40% of years | | |

What that says:

- Weather doesn't improve the predictions overall. The model beats history for 48 of 75 species, but the version without weather does slightly better still, so that gain comes from participants, the year, and recent found rates.
- Weather helps for 23 of 75 species. The biggest gains are Ring-billed Gull, Double-crested Cormorant, Snowy Owl, Golden-crowned Kinglet, American Coot, Ring-necked Duck, and American Herring Gull, and 10 of the 23 are waterfowl or gulls. For the other 52, the weather terms add noise, and by group, no gain beats chance (see Which measures beat chance, below).
- For the species total, neither model beats history. The year-to-year swing in the total is shared across species (a good year is good for many species at once), and per-species chances don't capture that.
- The 80% range is too narrow: the actual total lands inside it only 40% of the time. Species aren't independent coin flips, for the same reason. The forecast doesn't use it; its range comes from the held-out errors instead (see [Forecast a count](#forecast-a-count)).
- The fitted weather coefficients are small, half a unit of log-odds per standard deviation at most, and out of sample they mostly don't hold up, so treat their signs as leads to check. The most consistent is freezing: after a cold two weeks, the fits give all 4 gull species and 16 of 21 waterfowl a lower chance, which fits open water freezing over. Ring-billed Gull is also the species weather helps most.
- Freezing degree-days only roughly track the lake ice counters record ([`freeze_by_lake_ice.csv`](results/freeze_by_lake_ice.csv)). The 2 counts with open lakes averaged 24 and the 1 mostly open count 83; partly open, partly frozen, and frozen all averaged 160 to 175, and the 3 mostly frozen counts 328. Open water does show up as a low value, but the frozen levels overlap too much to read ice from it.
- Compared with DNR's ice-in dates, freezing degree-days do much better ([`freeze_by_dnr_lake_ice.csv`](results/freeze_by_dnr_lake_ice.csv)). Pooling every lake and count DNR covers, counts with the lake frozen averaged 188 and counts with it still open 34, and a frozen count had more freezing degree-days than an open one 96% of the time (87% to 100% by lake). So freezing degree-days separate counts with these lakes frozen from counts with them open, which the counters' ice codes didn't show. Most counts find the lakes frozen, though: of 304 lake and count pairs, 26 were open, from 8 count years, so the open side rests on few counts.

**Candidate measures.** Five more measures load into the database, and each is tested as one extra input, one at a time, the way weather was:

- **What's tested.** Each value is from the day before the count, so it's known before count day. Snow depth up north is the mean over the circle's `[north_snow]` stations. Lake ice is the share of the circle's tracked lakes DNR has frozen, leaving out a lake DNR has no ice-in for that winter. Discharge is the log of the daily mean at each gauge in `[rivers]`, one candidate per gauge. Regional lake ice is the same share over `regional_lakes`. Upstream river ice is the share of `ice_gauges` whose value USGS marks `ESTIMATED`, over gauges with an approved value on or after the gauge's first marked day; it covers counts from 1991 only, and none before a count, since USGS hasn't approved those values yet. A count missing a value gets the mean of the counts the model is fitted on, and a held-out year missing one is scored without the measure, as a forecast without a reading is; in the fit described here, only lake ice missed any (2 of 59 counts). Upstream river ice misses every count before 1991. A measure missing on more than half the counts isn't tested.
- **Effort.** For a circle loaded from Audubon data, party hours, miles on foot, and miles by car are tested for every group; feeder hours for ground feeders, finches and irruptives, and woodpeckers; and owling hours and miles for owls. Each is tested only for its own groups, and the correction counts only the tests that ran. [`docs/method.md`](docs/method.md#effort-on-count-day) states each one's expected direction, and [its results](docs/method.md#effort-on-count-day-tested) follow under Results.
- **Not tested: water temperature.** Neither gauge has measured it since 1999, so it covers only 11 and 12 counts, and no forecast could give it.
- **How.** Each measure is added as one more input, one at a time, and every year is held out and predicted again. Measures aren't combined.

Per species, about a quarter do better with each measure, and three quarters worse. That is what an input with no real effect does here: weather, which makes the predictions worse overall, also did better for 23 of 75 species. So the forecast doesn't pick measures species by species. It tests them by group, below.

**Which measures beat chance.** The forecast uses weather, or a candidate measure, for a species group only when the group does better with it than chance gives:

- **Real change.** The group's mean held-out Brier score with the measure, minus without. Below 0 is better.
- **Shuffles.** The same change with the measure's values shuffled among the count years in the same 10-year block (1967 to 1976, 1977 to 1986, and so on, to 2017 to 2025), everything else kept. Each family of tests gets enough shuffles, in steps of 1,000, that a test no shuffle beats can pass its correction alone: 999 for up to 50 tests, 1,999 for up to 100. A shuffled measure keeps its slow rise or fall across the decades but loses its year-to-year swings, so these changes show what the measure's extra input does by luck plus whatever it gets from tracking the long-term trend. A measure that only follows the trend does about as well shuffled as real, and can't pass. Weather's six inputs move together as one block.
- **p-value.** The share of shuffles whose change is at or below the real one, counting the real run as one of the shuffles: 1 / (1 + shuffles) when no shuffle beats it, 0.001 at 999 shuffles.
- **Regional freeze-up.** The two regional measures are tested only for raptors, waterfowl, and gulls, the groups the idea of a last open water is about, so they add 6 tests to each family. [`docs/method.md`](docs/method.md#regional-freeze-up-stated-before-the-tests) states the direction expected for each before it ran, and two single-species tests: Bald Eagle and Common Goldeneye.
- **Correction for many tests.** 8 groups times weather and 4 candidates is 40 tests, and at p ≤ 0.05 about 2 would pass by chance alone. So each p-value is adjusted by the Benjamini-Hochberg method over all 40, which holds the expected share of false passes among the passes to about 5%. A lone pair passes only when no shuffle beats it (0.001 × 40 = 0.04); several strong pairs make each other easier to pass.
- **Rule.** The group uses the measure when the real change is below 0 and the adjusted p-value is 0.05 or less.
- **Order.** Weather is tested first. Each candidate is then added to the group's version: with weather where weather passed, else without. Since the candidate tests build on weather's answer, weather's pass is decided before they run, counting each of them as p = 1; a group that passes then also passes the full correction. When more than one candidate passes for a group, the one with the lowest real change is added.
- **Repeats.** Each measure's shuffles come from a seed set by its name, so a rerun on the same data gives the same answer. The tests fit the same regularized logistic regression as the model, solved for all species and years at once, and agree with it to within its stopping tolerance.
- **Weather one input at a time.** Mean wind alone and 7 weather details from the hourly airport reports (count hours with snow, rain, freezing rain, and fog; the strongest wind or gust; the lowest wind chill; and the wind from the north over the 3 days before) are each added alone to the version without weather and tested the same way, as their own family of 64 tests. By the shuffle rule above, 64 tests get 1,999 shuffles. A detail that passes is added like a candidate, except to a group that takes weather. [`docs/method.md`](docs/method.md#weather-one-input-at-a-time) gives each one's expected effect and the results.

Over the same 58 held-out years ([`measure_tests.csv`](results/measure_tests.csv)), the groups that pass:

| Measure | Group | Species | Real change | Median shuffled change | Shuffles beaten | p-value | Adjusted p-value |
|---|---|---|---|---|---|---|---|
| Share of lakes frozen | ground feeders | 13 | −0.0056 | +0.0007 | 100% | 0.001 | 0.040 |

What that says:

- Weather passes for no group, so every modeled species gets the version without weather. Gulls come closest: weather lowers their mean Brier score by 0.0027 and beats 96% of shuffles (p = 0.042), but adjusted for 40 tests that's 0.45. Waterfowl beat 82% of shuffles but still do worse with weather (+0.0014).
- Neither river's discharge passes for any group. Gulls do better with both, beating 96% and 90% of shuffles; adjusted, 0.45 and 0.53.
- Snow up north passes for no group once shuffles stay inside a decade. Its best is other species, beating 98% of shuffles (p = 0.017, adjusted 0.34). Owls and waterfowl, which beat 97% of shuffles across all years, beat 86% and 94% inside decades: much of what snow up north seemed to add for them was the long-term trend.
- Lake ice for ground feeders is the one pass: no shuffle beat it, even inside decades. It's not a group open water should matter to; it may stand in for the cold and snow that bring them to feeders. One pass is a lead to check, not a finding.
- With lake ice added for ground feeders, the chances the forecast uses go from a mean Brier score of 0.146 to 0.145, and the species total's mean error from 6.70 to 6.65. The tests pick the measures on these same years, so those numbers run a little optimistic.

**Number seen.** A second model predicts how many of each species the count sees, for each species seen on count day on at least 10 counts (80 species, including the 22 found nearly every year). Count-week birds and species not reported count as 0.

- **Scale.** Counts swing with flocks: a species can go from a dozen to thousands. So the model works on log(number + 1), where a flock of 2,000 compared with 1,000 is the same step as 20 compared with 10, and a few huge flocks don't decide the score. Validation scores the same scale: the mean squared error of log(number + 1) on held-out years.
- **The model.** For each species, a ridge regression (linear regression with an L2 penalty) on the same standardized inputs as the chance model, with the species' mean log(number + 1) over the 10 counts before in place of its found rate. Ridge strength 10, picked from 1, 3, 10, 30, and 100 by the same held-out error, so the scores run a little optimistic. A negative binomial count model was the other choice; it needs a dispersion per species from about 58 counts and an iterative fit inside every shuffle below, and the log scale already keeps flocks from dominating.
- **The number shown.** exp(prediction) − 1: a typical count, closer to a median than a mean. The mean of a flocking species is pulled up by its rare huge flocks, so it would rarely be the number counters see.
- **The 80% range.** The prediction plus the 10th and 90th percentiles of the species' own held-out errors, turned back into birds. Checked by leaving each year's own error out of the percentiles: the actual number lands inside the range in 77% of held-out years, a little short of 80%.
- **The number when found.** The model above counts a miss as 0, so a species found on half the counts gets a typical number under 1 even when the counts that find it see several. The same versions are fitted again on only the counts that found each species, with the same inputs and added measure, and that fit's number is what the forecast shows, as "when found", with its range from the species' held-out errors on the years that found it. A species whose number comes from the pooled fit takes its number when found from the pooled fit refitted on found counts only, fed the same forecast weather. The number when found is never below the number over every count, which averages in the misses as 0: where a found-only fit falls below it, the forecast raises it to that number, in the held-out scores too. At least 1, since a count that finds a species sees at least 1. See [`docs/method.md`](docs/method.md#the-number-when-found) for how it was picked and how it scored.
- **Tests.** The same tests as chances, by species group, on the change in held-out squared error: weather as one block, then each candidate added to the group's version, within-decade shuffles sized to the family by the same rule, and Benjamini-Hochberg over all 40 tests. Number versions are picked on their own, so a group can use weather for numbers and not for chances.
- **Group totals.** Each group's total, all individuals of its species in `species_groups.csv`, gets the same model on log(1 + total) and its own tests: weather, freezing degree-days alone, and each candidate, each added to the version without weather. That's 8 groups times 6 measures, 48 tests, corrected as their own family. They feed the weather discussion, not the species numbers.

Over the 58 held-out years ([`numbers.csv`](results/numbers.csv), [`number_tests.csv`](results/number_tests.csv), [`group_total_tests.csv`](results/group_total_tests.csv)):

| 80 species, mean squared error of log(number + 1) | |
|---|---|
| History (mean over the 10 counts before) | 0.855 |
| Model without weather | 0.738 |
| Model with weather for every species | 0.737 |
| Versions the tests pick | 0.701 |

The species and group-total tests that pass:

| Tested on | Measure | Group | Species | Real change | Median shuffled change | p-value | Adjusted p-value |
|---|---|---|---|---|---|---|---|
| Species numbers | Weather | gulls | 4 | −0.470 | +0.187 | 0.001 | 0.040 |
| Species numbers | Share of lakes frozen | ground feeders | 17 | −0.017 | +0.011 | 0.002 | 0.040 |
| Species numbers | Share of lakes frozen | gulls | 4 | −0.121 | +0.065 | 0.007 | 0.047 |
| Species numbers | Snow depth up north | owls | 4 | −0.012 | +0.003 | 0.004 | 0.047 |
| Species numbers | Snow depth up north | waterfowl | 18 | −0.017 | +0.011 | 0.007 | 0.047 |
| Group total | Weather | gulls | | −1.202 | +0.410 | 0.002 | 0.032 |
| Group total | Freezing degree-days | gulls | | −1.515 | +0.106 | 0.001 | 0.024 |
| Group total | Share of lakes frozen | gulls | | −0.424 | +0.125 | 0.001 | 0.024 |

What that says:

- The number model beats history: 71 of 80 species do better with the versions the tests pick, and the mean error drops from 0.855 to 0.701. Most of that is participants, the year, and recent numbers; weather for every species gains almost nothing (0.737 vs. 0.738).
- Weather moves gull numbers, and by a lot, unlike gull chances. Freezing degree-days alone carry it for the gull total. The direction is the reverse of concentration. Gull totals rose sharply from 1992 to 2012 (a median of 712 a count, compared with 2 before 1992) and fell after (24 from 2013), and 10 of the 20 mildest counts fall in 1992 to 2012, so a plain split by third mixes the decades in. Compared with each count's own 10 counts before, as the model's recent history takes them, the median ratio of a count's gull total to its own recent average is 0.83 on the mildest third of counts by freezing degree-days, 0.71 on the middle third, and 0.04 on the coldest. The ratio still carries a sudden rise or drop into the 10 counts after it, so leaving out 1992 to 2001 and 2013 to 2022, the coldest third is 0.02 times, compared with 0.71 for the other counts, and the mildest 0.57, compared with 0.08. After a cold stretch, gulls leave rather than crowd onto the last open water. The within-decade shuffles keep the decades' trend too, so the pass rests on the year-to-year swings.
- Waterfowl numbers don't follow weather: weather makes them worse (+0.013). Snow up north passes for them and is added to their 18 species; lake ice passes too, by a little less (−0.015). The waterfowl total passes nothing; lake ice comes closest (adjusted 0.056). The median waterfowl total is 5,178 on the mildest third and 3,585 to 3,812 on the others, so a cold stretch doesn't pile up more ducks and geese here either.
- Lake ice passes for ground feeder numbers as it did for their chances, again not a group open water should matter to. Snow up north passes for owl numbers. Both are leads to check.
- Neither river's discharge passes for numbers.

Files in `results/`:

- `validation.json`: the scores above and the settings behind them.
- `species.csv`: each species' status, years found, chance (for species not modeled), coefficients (log-odds per standard deviation of each input), and Brier scores for the model, the model without weather, and history.
- `groups.csv`: for each species group and weather input, the number of modeled species, the mean coefficient, and how many are positive and negative. Groups come from [`species_groups.csv`](src/cbc_forecast/model/species_groups.csv); a species the chance or number model fits that's missing from it stops the run with its name.
- `freeze_by_lake_ice.csv`: mean freezing degree-days for each lake ice level the counters recorded.
- `freeze_by_dnr_lake_ice.csv`: for each tracked lake, then all lakes pooled, over counts where DNR says the lake was frozen or open: the number of counts and frozen counts, mean freezing degree-days for each, and the chance a frozen count had more freezing degree-days than an open one. Run `load-lake-ice` first, or it has only its header.
- `species_total.png`: each year's actual species total, the model's prediction with its 80% range, and the baseline.
- `coefficients.png`: each weather coefficient by species group.
- `measure_tests.csv`: for weather and each candidate, by species group: the number of modeled species, the real Brier change, the median shuffled change, the share of shuffles the real change beats, the p-value, the adjusted p-value, whether it passes, and whether the forecast uses it. A weather row can show an adjusted p-value of 0.05 or less and not pass, since weather is decided before the candidate tests (see Order, above).
- `candidates.json`: the number of shuffles, the block size in years, and the false discovery rate; for weather, the groups that passed and use it, and how many species; for each candidate, its label, how many counts have a value, the groups that passed and use it, and how many species it's added to; any candidate not tested for missing values; and the chances' Brier score and species total error before and after the added measures. Lake ice appears only as these summaries.
- `numbers.csv`: for each species with a number model, its group, how many counts saw it, the held-out mean squared error of log(number + 1) for the model with weather, without weather, history, and the versions the tests pick, the 10th and 90th percentile held-out errors behind its range, the range's held-out coverage, the version and measure it takes, and the same mean squared error, percentiles, and coverage for the number when found, over the held-out years that found the species.
- `number_tests.csv`: the number tests, by measure and species group, in the same columns as `measure_tests.csv`, with the change in squared error of log(number + 1).
- `group_total_tests.csv`: each group total's tests, in the same columns, without the `used` column.
- `numbers.json`: the number model's settings, mean errors, range coverage, which groups passed each measure and how many species use it, the group totals that passed, and under `when_found` the held-out counts that found a species, how many of them had a found-only number below the number over every count and were raised to it, the number when found's mean squared error over them, and its range coverage.
- `regional_freeze.json`: for each regional freeze-up measure, how many counts have a value, its chance, number, and group total tests, and for each group it's tested for, the mean fitted effect on its species' log(number + 1) and how many species rise with it; how many tests each family corrects for and how many shuffles it ran; and the stated single-species tests, each with its counts, how many found the species, the effect per standard deviation of the measure on log(number + 1) and as a share change in (number + 1), the p-value, the Holm-adjusted p-value, and whether it passes.
- `weather_detail_tests.csv` and `weather_detail_number_tests.csv`: the weather detail tests on chances and on numbers, in the same columns as `measure_tests.csv` and `number_tests.csv`.
- `weather_detail.json`: the shuffles and tests in each detail family; for each detail, its label, how many counts have a value and how many a value above 0, its mean, and the groups that passed and use it; and each tested detail's direction, the mean coefficient by group and how many species are positive and negative, for chances and numbers.

The three weather detail files come from a fit on Audubon's CBC data for Bloomington, with the 2025 count from the MOU's published CBC results. CBC data assets are provided by the National Audubon Society and through the generous efforts of Birds Canada and countless volunteers across the Western Hemisphere.

Per-species results are summaries across years. Nothing here copies a year's species list or numbers.

The forecast calls the model from Python:

```python
from pathlib import Path

from cbc_forecast.circle import load_circle_settings
from cbc_forecast.model.data import Inputs
from cbc_forecast.model.fit import build_model

model = build_model(conn, load_circle_settings(Path("circles/bloomington.toml")))
prediction = model.predict(
    Inputs(
        low_f=12,
        high_f=24,
        mean_wind_mph=9,
        precip_in=0,
        snow_depth_in=4,
        freezing_degree_days=150,
        participants=70,
        count_year=2026,
    )
)
snowy_owl = prediction.chances["Snowy Owl"]
total_range = (prediction.total_low, prediction.expected_total, prediction.total_high)
```

`build_model` fits at call time from the database, so there's no saved model file to go stale.

Bird data: the MOU's published CBC results, or for a circle loaded from Audubon data, Audubon's CBC data with its credit line and citation above, plus the MOU's published CBC results when a supplement added counts from them. Weather data courtesy of the Iowa Environmental Mesonet, Iowa State University.

## Learn weather from nearby circles

```sh
cbc-forecast pooled-fit --circle mnbl --region US-MN --region US-WI --region US-IA \
  --download audubon/20250205_FullSet_AllCountries_AllYears_CBC_Data_Request \
  --model models/mnbl.json
```

One circle's 50 or 60 counts can't tell a real weather effect from noise. This learns weather and effort effects from every circle in the regions you name, then checks whether a fit for your circle that leans on them predicts your circle's held-out counts better. It reads the Audubon download, zip or unzipped folder (`--download`, or the circle's `[audubon_download]` path): count-day weather as the counters recorded it, field counters, and party hours on foot, by car, at feeders, and owling. Regions are the download's `subnational_code` values. Your circle has to be in one of them.

To take part of a state, put `--north-of` with a latitude right after its `--region`. It keeps only the circles in that region whose center on their latest count lies north of the latitude, and leaves every other region whole. This takes Michigan and the Illinois circles north of 40.7° N along with the other three states:

```sh
cbc-forecast pooled-fit --circle mnbl --region US-MN --region US-WI --region US-IA \
  --region US-MI --region US-IL --north-of 40.7
```

The run logs how many circles each region gave and how many each cutoff left out. Your circle can't be one the cutoff leaves out.

To test more of the counters' weather fields as shared terms, add `--add-weather` once per group:

- `cloud_cover`: the morning and afternoon cloud, each 0 clear, 1 partly clear or partly cloudy, 2 cloudy or foggy, averaged.
- `wind_direction`: the wind direction as its north and east parts, each from -1 to 1, both 0 when calm or variable.
- `min_wind`: the weakest wind.

```sh
cbc-forecast pooled-fit --circle mnbl --region US-MN --region US-WI --region US-IA \
  --add-weather cloud_cover --out results/cloud
```

Each takes its stand-in from the airport over the count hours, as the other weather does: cloud cover from each report's sky cover, the direction from the speed-weighted mean of the count hours' winds, snapped to the nearest of 8 compass points, and the weakest wind from the weakest sustained wind. `pooled_fit.json` then lists the added terms under `terms` and the stand-ins' match under `forecast`. Compare the run with one without it, using `compare-pooled`, before adding it to a model file. On Bloomington, none of the three scored as well as the fit without it (see [`docs/method.md`](docs/method.md#cloud-wind-direction-and-weakest-wind-tested)), so the default fit leaves them out.

To let snow depth act differently in farm circles than in developed ones, add `--open-country-snow`:

```sh
cbc-forecast pooled-fit --circle mnbl --region US-MN --region US-WI --region US-IA \
  --open-country-snow --out results/open_country
```

Each circle gets an open-country share: the share of its 15-mile circle in cultivated crops, pasture and hay, or grassland in the latest year of MRLC's [Annual NLCD](https://www.mrlc.gov/data) land cover, around the center the Audubon download gives. Snow depth times that share, measured from the mean over circles, enters for every species, as the open-water share does for waterfowl and gulls. A circle with no center in the download, or with pixels outside the NLCD legend (such as across the Canadian border), sits at the mean. The first run fetches one raster per circle in the regions, 416 for Minnesota, Wisconsin, and Iowa, and keeps each in `.cache/mrlc/` (`--land-cover-cache-dir` to change it); it projects the centers in the database, so start it first. `pooled_fit.json` then gives the shares' year, the circle's share, and the region's mean under `open_country`, with each species' snow depth effect and its open-country effect. On Bloomington it scored worse than the fit without it (see [`docs/method.md`](docs/method.md#snow-depth-by-open-country-tested)), so the forecast doesn't use it, and the flag refuses `--model`.

A forecast can't know what the counters will record, so the fit is also scored the way a forecast would run it: each held-out count gets airport weather over the count hours, 7 a.m. to 5 p.m., in place of the recorded weather, and the effort hours of the 5 counts before it. That reads the database, so run `load-cbc` and `load-airport-weather` for your circle first.

Water ice is scored the same way. Each count's still and moving water levels (0 open to 3 frozen) are learned from every circle in the regions that recorded them, from the daily temperature at the circle's center over the 28 days before the count, from IEM's [daily reanalysis](https://mesonet.agron.iastate.edu/iemre/) (IEMRE): freezing degree-days over the last 7, 14, and 28 days, and thaw degree-days over the last 7. Count-day low, high, and snow depth, and the circle's usual level over its other counts, go in too. Your circle's held-out counts take the airport stand-ins for count day, as a forecast would. Each count year is left out of every circle in turn, and a straight line on the level and a multinomial logistic fit read as its expected level are both scored by how much they beat your circle's other counts' mean level. A circle that tracks lakes in its settings also scores each with the share of those lakes DNR reports frozen the day before as an input of its own: a slope on the circle's other years' misses. The best one is used only when it cuts that error by at least a tenth; then the held-out stand-in scores take its estimates too, and the model file keeps it. The first run makes one IEMRE request per count, about 6,350 for Minnesota, Wisconsin, and Iowa, half a second apart, and keeps each in `.cache/iemre/` (`--cache-dir` to change it), so later runs read the cache.

Each count year is held out in turn from every circle, and in a year your circle has a count, its fit predicts that count. It writes `pooled_fit.json` to `results/` (`--out` to change it): the scores of each version on your circle's held-out counts, with the strength of the pull toward the region picked for each held-out year from the other years, each version's score in each held-out year (the mean over species of that year's squared error, so two runs can be compared year by year), the regions and any cutoff with how many circles it left out, the regional effects with how clearly each is measured, and under `forecast`, the scores with forecast stand-ins, how far each stand-in was from what the counters recorded, and under `water_ice` each estimate's held-out error, the form picked, and whether it beats the mean. The file holds only summary scores and effect sizes, never a count's own values. For Bloomington it took about 25 minutes for Minnesota, Wisconsin, and Iowa, 26 with Michigan added, 26 with northern Illinois too, and 27 with all of Illinois, the four run at once.

To see whether one run beats another, compare their files year by year:

```sh
cbc-forecast compare-pooled results/pooled_fit.json results/pooled_fit_b_mi.json
```

It reads each file's version fed forecast stand-ins at its forecast strength, the one a forecast ships, and pairs the held-out years. For chances and numbers it gives both totals, the mean over years of the second file minus the first, and its 95% range from 10,000 resamplings of the years, drawn from a fixed seed so a rerun gives the same range. The second file beats the first when that range for numbers stays below zero and its mean difference for chances is at or below zero. Both files have to be for the same circle. It also lists each gull, waterfowl, or snow weather effect clear in the first file that the second loses or flips. They have to score the same years and the same number of species, and both need the per-year scores, so a file from before them has to be rerun.

To list every clear weather effect on a species from every run:

```sh
cbc-forecast species-findings
```

It reads `pooled_fit.json` and each test run in `results/` (`--results` to change it) that's there: `pooled_fit_b_mi.json` (Michigan), `pooled_fit_c_mi_north_il.json` (Michigan + north Illinois), `pooled_fit_d_mi_il.json` (Michigan + all Illinois), `pooled_fit_cloud_cover.json`, `pooled_fit_wind_direction.json`, `pooled_fit_min_wind.json` (weakest wind), and `pooled_fit_open_country.json` (snow depth by open country). It writes [`species_weather_findings.json`](results/species_weather_findings.json) (`--out` to change it): by species, each clear regional weather effect with its `term`, `direction` in words (`more found` or `fewer found` for chances, `more counted` or `fewer counted` for numbers), `effect`, `standard_error`, `adjusted_p_value`, `model` (`chances` or `numbers`), `run`, and `forecast_uses`, true only for `pooled_fit.json` when it ships. Effort effects are left out. Like the files it reads, it holds only effect sizes, never a count's own values. Rerun it after any of them changes.

With `--model`, it adds the pooled fit to the model file `fit-model` wrote, but only when, fed the stand-ins, it beats the version without weather for both chances and numbers. Otherwise it leaves the model file's pooled fit out and says so, and the forecast stays as it was. Run it after each `fit-model`, which writes the model file without it. See [`docs/method.md`](docs/method.md#weather-learned-from-nearby-circles) for the method and Bloomington's results.

## Forecast a count

```sh
cbc-forecast forecast --date 2026-12-19
```

This writes the CBC Forecast for that count date to `forecasts/2026-12-19.json`, `forecasts/2026-12-19.md`, and `forecasts/2026-12-19.html`: how this year's weather compares with past counts, this winter's finch irruption outlook, how many counters to expect and what 10 more would add, what's worth noting, the likely species (70% or more), possible species (30% to 70%), long shots (5% to 30%), each with its typical number seen and an 80% range, and the expected species total with an 80% range and the 10-count average next to it. Species under 5% are left out of the markdown but kept in the JSON. Run `load-cbc`, `load-weather` (MOU circles only), `load-airport-weather`, `load-north-snow`, `load-lake-ice`, `load-rivers`, and `load-land-cover` first; the circle's center comes from `load-land-cover`, and the command stops and says so when it's missing. Fitting and validating both model versions and testing the measures takes about an hour. The command doesn't commit anything, so `forecasts/` goes into git only when you add it.

The HTML file is a page to read in a browser, with the same sections a forecast web page would show: the expected species total and range, count-day weather, this year's weather compared with past counts, turnout, worth noting, the species tables (collapsed until you open them), how this year's weather moves each species, how it works, and the sources with each credit line. It is one self-contained file: no scripts, nothing fetched when you open it, so it works offline and needs nothing installed. It follows your system's dark mode and fits a phone screen. Pass `--open` to open it in your default browser once it's written.

### From the model file

```sh
cbc-forecast forecast --date 2026-12-19 --model models/bloomington.json
```

Only the weather changes from day to day, so the daily forecast doesn't need the counts. Run `fit-model` once per new download or supplement, and it writes the model file: each model version's fitted values, each species' recent found rate and recent number, the calibrated ranges, the latest MOU marks, and summaries of the past counts. Those summaries are each past count's weather inputs by year, from public airport weather; each gauge's discharge on past count days; the counters' low, high, and average; how many past counts found each species; the record and the last count's species totals; and the freezing-third summaries the weather discussion prints. The file holds only these derived values, never a count's species list, numbers, or counters.

With `--model`, the forecast reads that file plus fresh public data, so the database needs only what each run's refreshes load: airport weather, river readings, snow up north, and lake ice. Skip `load-cbc`, `load-weather`, and `load-land-cover`. A forecast from the model file equals the forecast fitted from the database for the same day and inputs, and skips the hour of fitting. The file names the circle it was fitted for and the date of its Audubon data, for the citation, and forecasts any count after its last fitted count. A run whose `--circle` names another circle, or whose count is not after that count, stops before any download; forecast a past count from the database. A model file from the version before the pooled fit reads as one without it, one from before the pooled fit kept its adjusted p-values reads with them unknown, and one from before the number when found was raised to the number over every count (format 11 or older) reads without the number when found and without holding added measures to their fitted range, so the forecast shows the typical number as before until `fit-model` runs again, followed by `pooled-fit --model` to put the pooled fit back in the new file; an older one stops and asks you to run `fit-model` again.

The forecast is written for any birder. Its sentences and species tables use plain words; the statistics terms (which version each chance and number came from, and which tests passed) stay in the markdown's Details section and in the JSON's keys.

The NWS forecast reaches about 7 days out. For a count past it, the run asks [Open-Meteo](https://open-meteo.com) once for its 16-day hourly forecast, plus the day before, for the circle center and uses it for the hours past the end of each NWS layer, so the command runs from about two weeks before count day. A count-day input whose NWS layer ends inside the count day takes the whole day from Open-Meteo, so one day's values never mix two forecasts. When NWS reaches every hour the inputs need, Open-Meteo isn't asked and the output is as it would be without it. Open-Meteo's 16 days start at midnight UTC today, so in Central time they reach the end of a count day about 14 days out; a date past that stops with the first day the command can run.

The command also runs on count day itself, so a forecast can go out that morning; a date before today stops. On count day, the low, high, and mean wind take the hours IEM has already reported and the forecast for the rest, and each says `observed and forecast`. Precipitation stays forecast, since the stored hourly reports carry no precipitation. When NWS misses a count-day hour the forecast must supply (the hours after the last observed one for temperature and wind, and the whole day for precipitation), that input takes its count-day forecast hours from Open-Meteo, which is asked for the day before as well as its 16 days, so it covers the whole Central-time count day at any hour of the run. The note at the top then says why, in place of the days out.

Forecasts more than a week out are much less reliable. When Open-Meteo was used, the markdown says so at the top with how many days out the count is, each weather input's source names the forecasts it came from (`NWS`, `Open-Meteo`, or both), and the output credits Open-Meteo.

> [!NOTE]
> Each run downloads the forecasts fresh, since they change with every update. It also reloads observed airport weather, river readings, and snow depth up north for the count's window (the same as `load-airport-weather --date`, `load-rivers --date`, and `load-north-snow --date`), and the lake ice dates (`load-lake-ice`), so the days already past are up to date. If USGS, IEM's snow records, or DNR can't be reached, the run logs a warning and uses what's already stored. A species whose added measure has no reading in the count's window takes its version's chance without it, and the output says so.

**Count-day inputs.** The same definitions the model was fitted on, so the forecast feeds it like any other year:

- Low, high, and mean wind: from the NWS hourly forecast grid for the circle center, converted to °F and mph, over the count day's local hours, or from Open-Meteo's hourly forecast for the center, asked in °F and mph. On count day, the hours already observed (first hourly station first, wind converted from knots) replace the forecast's. The day needs at least 20 hours, the same rule as observed days.
- Precipitation: the forecast total for the count day. NWS gives amounts over 6-hour blocks, so each block is spread evenly across its hours before summing by local day. Open-Meteo gives each hour's amount at the hour's end, so it is moved to the hour's start to line up with NWS.
- Snow depth: the forecasts give snowfall, not depth, so this is the latest observed depth before count day in the circle's daily climate record (`MNTMSP` for Bloomington) plus the snowfall forecast from that reading (12Z, 6 AM Central time) to 12Z on count day. It doesn't subtract settling or melt, and snow that fell between the last reading and the start of the forecast isn't counted, so treat it as rough.
- Freezing degree-days over the 14 days before: each day's mean from the observed hourly readings (the circle's first hourly station, then the next for an hour it missed: MSP, then FCM, for Bloomington), with forecast hours filling in where nothing was observed. The output says how many of the 14 days used a forecast hour.
- Participants: the mean of the last 5 counts, rounded. Pass `--participants 70` when you know turnout better than that.
- Effort, for a circle loaded from Audubon data: each measure's mean over the last 5 counts with a value, kept in the model file. `[expected_effort]` in the circle's settings replaces it, and `--effort party_hours=150` (repeatable) replaces both, for the measures it names.
- Count year and recent found rates: computed by the model as always. A January count belongs to the year before, like the MOU's count years.
- Added measures: the latest value on or before the day before the count, within the 14 days before it. Discharge and snow up north are usually yesterday's; Grand Rapids may have no December depth until the month ends, so the mean uses the stations that have one. A tracked lake with no ice-in reported yet this winter counts as open, so if DNR's reports lag the freeze-up, the share reads low. Past counts use the day before the count, while the forecast often runs several days ahead; these measures change slowly, but this year's value can be a few days staler than the ones the model was fitted on. Two weeks out, the window starts about today, so a measure with no reading yet, like a USGS daily mean that posts the next day, goes without one and its species take their version's chance and number.

**Which chance each species gets.** The forecast fits both versions of the model and uses, for each modeled species, the weather version where its species group passed the weather test (see Which measures beat chance under [Fit the weather model](#fit-the-weather-model)), and the version without weather for the rest. On the current data no group passes, so every modeled species gets the version without weather. Without `--model`, the tests rerun on every run, from the same data `fit-model` uses and with the same shuffles, so the choice follows the data rather than a fixed list; with it, the choice is the one `fit-model` made. Species found nearly every year or rarely keep their found rate. Each species in the JSON says which one it got: `weather`, `without_weather`, or `found_rate`. Then each species gets the candidate measure its group passed, if any, added to its version; the JSON names it in `added_input`. The markdown's Details section shows both, with the measure after a `+`.

**The pooled fit.** When the model file holds the pooled fit (see [Learn weather from nearby circles](#learn-weather-from-nearby-circles)), each species it fitted takes its chance and number from it, marked `pooled` in the JSON's `model`, and the rest keep the choice above. The species total, its range, and turnout's extra species follow. It reads the counters' weather fields from the forecast over the count hours, 7 a.m. to 5 p.m. local time:

- Low, high, and strongest wind: the lowest and highest temperature and the strongest sustained wind in those hours, from NWS or Open-Meteo as above, plus the offset `pooled-fit` measured between airport weather and what the counters recorded.
- Snow depth: the count-day estimate above.
- Snow falling, rain falling, and fog: the heaviest in those hours, from the NWS grid's weather layer (a "chance" or "slight chance" doesn't count as falling). When Open-Meteo fills in another input and the NWS layer misses a count hour, they come from Open-Meteo's weather code instead. With too few count hours from either, each takes the fitted counts' mean, as water ice does when it isn't estimated.
- Cloud cover, wind direction, and weakest wind, when the model file's pooled fit has them (see `--add-weather` above): cloud from the NWS sky cover layer or Open-Meteo's cloud cover (25% or less clear, 50% or less partly cloudy, more cloudy, a foggy hour cloudy), and direction from the NWS or Open-Meteo wind direction, each from NWS unless it misses a count hour, as the conditions above. The weakest wind is the weakest sustained wind in those hours, plus its offset only where that lowers the error.
- Water ice: when the pooled fit's estimate beat the mean (see [Learn weather from nearby circles](#learn-weather-from-nearby-circles)), still and moving water come from it: the 28 days before the count from IEMRE, with the days it hasn't analyzed yet from the airport's observed hours and the forecast, and the count-day low, high, and snow depth above. The Count-day inputs table shows each level. Otherwise, or when a day before the count has no temperature, it takes the fitted counts' mean, as a count that didn't record it does. A circle whose estimate also takes the share of its tracked lakes DNR has frozen reads that share as of the run, so a run days ahead counts lakes that freeze before the count as open.
- Effort hours: the mean of the 5 counts before, kept in the model file. `--effort` doesn't change them.

The JSON's `pooled` is null without the pooled fit; else `inputs`, the values it read, `conditions_from`, which forecast gave snow, rain, fog, cloud cover, and wind direction, `strength`, the pull toward the region for chances and numbers, and `water_ice`, the estimated levels, empty when ice takes the mean.

**How this year's weather moves each species.** For each species whose chance or number comes from the pooled fit, the forecast is run again once per weather input the fit reads, with that input at the fitted counts' mean and every other input as forecast. Setting an input to the mean also sets its open-water interaction to 0. The gap between the two is that input's push: "high 62% not 55%, about 40 not 25" reads as this year's high taking the chance from 55% to 62% and the typical number from 25 to 40. Each push says whether the input's regional effect on the species is clear (Benjamini-Hochberg adjusted p at most 0.05, the `clear_effects` rule), counting its open-water interaction too. The markdown and HTML list the species in the tables with their pushes that change the chance or number as shown, clear ones first. In the JSON, each species' `weather_pushes` is null when neither its chance nor its number is the pooled fit's, so `model` names its model; else one entry per weather input with its `input`, and `chance` and `number`, each null when that one isn't the pooled fit's, else `forecast`, `at_mean`, `adjusted_p_value`, and `clear`. `number` is for the typical number over every count. The number when found comes from the pooled fit refitted on found counts only, fed the same forecast weather (see [`docs/method.md`](docs/method.md#the-number-when-found)), but pushes aren't computed for it, so once the tables show numbers when found the markdown and HTML list only the pushes on chances. A model file from before the adjusted p-values were kept gives null for both, until `pooled-fit --model` runs again.

**How many of each species.** Each species seen on 10 or more past counts gets a typical number when found with an 80% range next to its chance (see Number seen under [Fit the weather model](#fit-the-weather-model)): how many a count that finds the species should see, so a species found on about half the counts reads as the number those counts see, not 0. The JSON keeps the typical number over every count, a miss counted as 0, which turnout's extra birds add up. The forecast picks each species' number version the way it picks chances, from the tests run on numbers: the weather version where its group's weather test passed on numbers, plus the measure its group passed on numbers. So a species can take weather for its number and not for its chance. The number's version and measure show in the JSON under `number` and in the markdown's Details section, which is how the forecast says which inputs moved each number. A species seen on fewer than 10 past counts reads "too few past counts for a number" in the markdown, and its JSON `number` is null. The range is the prediction plus the 10th and 90th percentile of the species' own held-out errors, on the log scale, turned back into birds. A species whose added measure has no reading takes its version's number without it. A reading outside the range the fitted counts had takes the nearer end of that range, for chances and numbers, so a slope is never carried past the counts it was fitted on. The JSON's `added_inputs` keeps the reading as read.

**The species total.** The expected total is the sum of the chosen chances. The 80% range comes from the same held-out years: the expected total plus the 10th and 90th percentiles of how far each held-out year's actual total landed from its prediction under the same selection rule. So it's as wide as the model's real misses, instead of the Poisson-binomial range that held up only 40% of the time. Note that the tests pick weather and the added measures on those same years, so the range is probably a little narrow. The 10-count average sits next to it, along with each one's mean error, because history predicts the total about as well as the model does.

**Recent eBird sightings (optional).** Put your own [eBird API key](https://ebird.org/api/keygen) in a `.env` file in your working folder, as `EBIRD_API_KEY=<your key>`, and the forecast flags each species reported inside the circle in the last 7 days, next to its chance. The flag doesn't change the chance. It asks eBird for recent observations within 13 km of the center (the API takes whole km, and the circle's radius is 12.07 km), then keeps only the ones inside the circle's boundary. eBird returns the most recent report of each species, so a species whose latest report was just outside the circle isn't flagged even if it was seen inside earlier in the week. Names are matched to the model's species by common name; eBird names that match none (like `gull sp.`) are listed in the JSON. The key is sent in a request header only, never passed on to a redirect, and never logged or written to a file, and eBird responses aren't cached. `.env` is gitignored, and a variable already set in the environment wins over the file, so a scheduled run can pass the key as a secret instead. A failed eBird request (a bad key, or eBird down) stops the run so you notice; remove the key to forecast without the flags. Without a key there's no flag column and no eBird credit.

**This year's weather.** Each weather input gets one sentence ranking it among every past count with complete weather, such as "No snow on the ground, as in 17 of 59 past counts" or "Mean wind 16 mph: windier than 55 of 59 past counts, the windiest since 2004". Values are compared as the JSON rounds them. Snow depth of 0.5 in or less reads "No snow on the ground", with the depth in parentheses when it's above 0 ("a trace" under 0.05 in), and counts the past counts with 0.5 in or less. The "since" year is the latest past count at least as extreme, and shows only when 5 or more counts came after it. Each river gauge then gets one sentence comparing its latest daily discharge in the count's window, usually yesterday's, with its discharge on every past count day, such as "Minnesota River near Jordan, MN: 4,510 ft³/s on December 7, higher than on 50 of 59 past count days". It's a plain comparison. Discharge feeds the model only for species whose group passed its test (none on the current data), so the sentence claims no effect from it.

What the counts show is kept to the one weather effect with a consistent sign in the fits: freezing degree-days for waterfowl and gulls. When the weather test passed for waterfowl or gulls, so the forecast uses the weather model for them, a sentence gives the mean number of the waterfowl and gull species the model fits found on the past counts in this year's third for freezing degree-days (the mildest, middle, or coldest third), compared with the other counts, and says it's not the weather's effect alone, since the species total also moved with the decades.

What the numbers show: for waterfowl and gulls, each past count's group total, all individuals of the group's species in [`species_groups.csv`](src/cbc_forecast/model/species_groups.csv), is divided by the group's mean total on the 10 counts before it (fewer for the earliest counts), the same recent history the model uses. Gull totals rose sharply from 1992 to 2012 and fell after, and half of the mildest counts fall in those years, so a plain median by third mixed the decades in. The ratio keeps slow change out, but a sudden rise or drop still shows in the 10 counts after it, so the sentence says it is not the weather's effect alone. A sentence gives the median ratio on the past counts in this year's freezing third, compared with the other counts, such as "a median of 0.83 times as many gulls as the average of the counts before each (up to 10)", with a ratio under 0.01 shown as "under 0.01", and names the measures whose group-total test passed (see Number seen), or says none did. A count with no count before it, or none of the group on the counts before, has no ratio; the sentence says how many were left out. It shows whatever the tests found.

General birding knowledge comes from a fixed table, labeled as such and not drawn from this circle's counts: snow cover (1 inch or more) concentrating ground feeders at feeders, or no cover spreading them out; a mild stretch (low third of freezing degree-days) leaving waterfowl and gulls spread across open lakes, or a cold one (high third) pushing them onto the last open water or out of the area; a cold low (low third) or strong wind (high third) cutting how many birds counters find.

**Turnout.** Expected counters, where that number came from, and the low, high, and average on the past counts with full weather. Then what 10 more counters add, with the weather and the year held the same: the forecast is run again with only the counters raised by 10, and the change in the expected species total and in the summed typical numbers is the answer. Last, the expected species total at this year's counters compared with the total at the past average, and where the per-year counter counts come from: the MOU's published CBC results, the compiler's Audubon CBC data, or for a circle with supplements, each source its counts came from.

**Worth noting.** Long shots and unlikely species eBird shows in the circle this week; species seen this week under a name not found on any past count day (spuhs, slashes, hybrids, and domestic forms left out), which may be new to the count day, a count week bird, or a name eBird spells differently; species in the forecast's tables (5% or more) that the MOU marks rare or a first county winter record on the latest past count that recorded them, with how many past counts found each; up to 5 weather-model species whose weather-model chance, before any added measure, differs by 5 points or more from the version without weather; forecast species the irruption outlook expects in or expects to be scarce; and the expected total compared with the record and the last count, from every past count, dated or not. Without an eBird key, the two eBird items are left out. A circle loaded from Audubon data has no MOU marks, so that item is left out.

**Irruption outlook.** Redpolls, siskins, crossbills, and grosbeaks swing from year to year with northern seed crops, which the weather model doesn't see. Each fall the [Finch Research Network](https://finchnetwork.org) publishes a Winter Finch Forecast. [`irruption_outlooks.json`](src/cbc_forecast/forecast/irruption_outlooks.json) holds, by count year, a link to it, a two- or three-sentence summary in our own words of what it says for Minnesota, and the species it clearly calls in or scarce for Minnesota. Species the outlook calls mixed, or that its eastern forecast and central alert call differently, get no direction. The forecast shows the summary with the links, credits the source, and marks forecast species with their direction in Worth noting. The outlook doesn't change any chance. A count year with no entry gets no note. The outlook is Minnesota's, so a circle elsewhere still sees it, labeled for Minnesota. To add a season, add an entry keyed by its count year once the new forecast is out; species names must match [`species_names.csv`](src/cbc_forecast/cbc_results/species_names.csv), which a test checks.

**JSON.** For the site that publishes the forecast: `date`, `generated_at`, `inputs` (each with its value and whether it was forecast, observed, or both, naming the forecasts when Open-Meteo was used), `long_range` (null unless Open-Meteo was used; else `lead_days`, the days from the run's local day to the count, and `note`, the reliability sentence), `added_inputs` (each candidate measure added to some species' versions, with its `name`, `label`, latest `value` before the count, or this year's expected value for an effort measure, null when there was none, how many `species` it was added to for chances, and how many `number_species` for numbers), `species` (each with `chance`, `band`, `model`, `added_input`, null when none was added, `number`, `mou_status`, the MOU's mark on the latest past count that recorded the species, null for a circle loaded from Audubon data, `weather_pushes` (see How this year's weather moves each species above), and `seen_recently` when eBird was used; `number` is null for a species seen on fewer than 10 past counts, else `typical`, the typical number seen over every count, a miss counted as 0, `range_80`, its low and high, `when_found`, the `typical` number and `range_80` on a count that finds the species, null from a model file fitted before it, `model`, `weather`, `without_weather`, or `pooled`, and `added_input`, the measure added to its number, or null), `total` (`expected`, `range_80`, `history_average`, and the held-out mean errors), `turnout` (`counters`, `past_counts`, `past_range`, `past_average`, `extra_counters`, `extra_species`, `extra_birds`, `species_against_average_turnout`, a name kept so the forecast file reads the same, and its sentence), `ebird` (null without a key), `weather_discussion` (`conditions`, each with its value, the past counts below, the same, and above, `as_extreme_since`, `counts_with_none`, the past counts that read as none (0.5 in or less for snow, 0 for the rest), its third, and its sentence; `rivers`, each gauge's latest discharge with its day, the past count days below, the same, and above, and its sentence; `what_the_counts_show`, null when no sentence applies, with `groups_using_weather`, the groups whose weather test passed; `what_the_numbers_show`, for waterfowl and gulls, each with its `group`, the past counts in this year's third and their freezing degree-day span, how many in and out of it had a ratio (`similar_compared`, `other_compared`), the median ratios in and out of it (`median_ratio_similar`, `median_ratio_other`), the `passed` measures, and its sentence; `general_context`), `irruption_outlook` (`source`, `links`, `summary`, and `species` with each direction; null when the season has no entry), `worth_noting` (`items`, the sentences in order, and the numbers behind each, with `mou_marks` null for a circle loaded from Audubon data and `irruption_outlook` null when the season has no entry), `pooled` (see The pooled fit above), `attribution`, and `method_url`, a link to [`docs/method.md`](docs/method.md) on GitHub.

Forecast data from the National Weather Service. Longer-range forecast, when used: weather data by [Open-Meteo.com](https://open-meteo.com), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Bird data: the MOU's published CBC results, or for a circle loaded from Audubon data, Audubon's CBC data with its credit line and citation above, plus the MOU's published CBC results when a supplement added counts from them. Weather data courtesy of the Iowa Environmental Mesonet, Iowa State University. River data: U.S. Geological Survey. Lake ice data, when a share of lakes frozen was used: Minnesota Department of Natural Resources, State Climatology Office. Irruption outlook summarized from the Finch Research Network's Winter Finch Forecast.

## License

- **Code:** [PolyForm Noncommercial 1.0.0](LICENSE.md). Free for noncommercial use; keep the license text or its URL, plus the `Required Notice` line, with any copy.
- **Write-up, figures, derived data, and docs (including this README):** [CC BY-NC 4.0](LICENSE-CC-BY-NC.txt). Credit Liz Stanley; no commercial use.
