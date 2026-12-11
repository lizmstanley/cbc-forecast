---
name: adapt-circle
description: Set up cbc-forecast for a new CBC circle (Audubon download, circle TOML, local data sources, species groups, pooled fit).
metadata:
  version: "1.0.0"
---

# Adapt cbc-forecast to a new circle

Configure, validate, and run `cbc-forecast` for a new Christmas Bird Count circle.

## 1. Confirm scope

Ask only for what is missing:

- CBC circle code (e.g., `WIMA`), target count date (`YYYY-MM-DD`), and state/province.
- Path to Audubon download (`.zip` or folder) or per-circle report CSVs.
- Expected counter count (`--participants`), effort estimates, or newer-count `[[supplement]]` files.

## 2. Validate the Audubon download

If missing, direct the user to `https://www.audubon.org/community-science/christmas-bird-count/explore-christmas-bird-count-data` (manual download into gitignored `audubon/`).

Run the validator instead of reading raw CSVs:

```sh
python3 .agents/skills/adapt-circle/scripts/check_setup.py \
  --data <ZIP_OR_DIR> --circle <CODE>
```

Confirm `ok: true`, `gitignored` is not `false`, all 4 CSVs present, and `target_found: true`. If `needs_accessed_on: true`, ask for the date received.

## 3. Generate and tune `circles/<code>.toml`

Run `init` first (discovers time zone, IEM airport weather and northern snow stations, USGS river gauges, and MN DNR lakes inside MN):

```sh
uv run cbc-forecast init <CODE> --data <ZIP_OR_DIR>
```

Add what `init` omits:

- `accessed_on = YYYY-MM-DD` under `[audubon_download]` if `needs_accessed_on` was true.
- `[[supplement]]` for counts newer than the download (MOU `circle_id` in MN, or `source = "file"` anywhere).
- `[rivers].ice_gauges`: upstream USGS gauges recording ice-affected days.
- `[lake_ice]`: outside MN, `mn_dnr` is the only built-in lake-ice loader. For circles with freezing lakes, search up to 3 authoritative open-licensed state DNR or climatology lake ice-in datasets before proposing a new loader; otherwise leave `[lake_ice]` omitted.
- `[expected_effort]` when expected `party_hours` or `feeder_hours` are known.

Validate the edited file:

```sh
python3 .agents/skills/adapt-circle/scripts/check_setup.py --toml circles/<code-lower>.toml
```

## 4. Regional species names and species groups

- **Western North America:** Adjust `Pacific/Winter Wren` and `Marsh Wren` in `src/cbc_forecast/cbc_results/species_names.csv` before `load-cbc`.
- **Missing species groups:** When `fit-model` stops on unmapped species, add them to `src/cbc_forecast/model/species_groups.csv` using one of the 8 valid groups (`waterfowl`, `gulls`, `raptors`, `owls`, `woodpeckers`, `ground feeders`, `finches and irruptives`, `other`), then run:
  ```sh
  python3 .agents/skills/adapt-circle/scripts/check_setup.py --check-species-groups
  ```

## 5. Run pipeline and optional pooled fit

```sh
uv run cbc-forecast db up
uv run cbc-forecast run <CODE> --data <ZIP_OR_DIR> --date <YYYY-MM-DD>
```

For multi-circle weather effects (recommended over a single circle alone), pick 2 to 4 neighboring subnational codes in the same ecoregion (use `--north-of <LAT>` for long north-south states):

```sh
uv run cbc-forecast pooled-fit --circle <code-lower> \
  --region <CODE1> --region <CODE2> --model models/<code-lower>.json
```

If code or CSV mappings changed, run the repo checks in `AGENTS.md`.
