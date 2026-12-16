# cbc-forecast

Python + PostGIS pipeline that models how weather, effort, ice, rivers, and land cover shape Christmas Bird Count results and produces count-day forecasts. See `README.md` for user setup/commands and `docs/method.md` for statistical methods and limits.

## Commands

| Command | Purpose / notes |
| --- | --- |
| `uv run ruff format --check` | Check formatting across repo Python files |
| `uv run ruff check` | Lint repo Python files |
| `uv run mypy` | Strict typecheck on `src/` and `tests/` |
| `uv run pytest` | Test suite, in parallel (`-n auto`); requires local PostGIS on `127.0.0.1:5433` (`uv run cbc-forecast db up`); each worker creates, migrates, and drops its own database there |
| `uv run cbc-forecast db up` / `db down` | Start or stop Docker PostGIS (`127.0.0.1:5433`, db/user `cbc_forecast`) |
| `uv run cbc-forecast init <CODE> --data <ZIP_OR_DIR>` | Generate `circles/<code-lower>.toml` from Audubon download + public station lists |
| `uv run cbc-forecast run <CODE> --data <ZIP_OR_DIR> --date <YYYY-MM-DD>` | End-to-end load, fit, and forecast (network + Docker PostGIS) |
| `uv run cbc-forecast pooled-fit --circle <name> --region <SUBNATIONAL> --model models/<name>.json` | Learn regional weather/effort effects from Audubon download across neighboring regions |
| `python3 .agents/skills/adapt-circle/scripts/check_setup.py ...` | Validate Audubon zip/folder, circle TOML, or `species_groups.csv` |

## Layout

- `src/cbc_forecast/`: package source (`cli.py`, `cbc_results/`, `count_weather/`, `model/`, `forecast/`, `migrations/`).
- `circles/`: per-circle TOML settings (`bloomington.toml` is the default in a clone).
- `.agents/skills/adapt-circle/`: cross-agent skill (`SKILL.md` and `scripts/check_setup.py`) for onboarding a new CBC circle and Audubon download.
- `docs/method.md`: full statistical method and validation rules; `results/`: published Bloomington artifacts.
- `tests/`: pytest suite (`test_*.py`).
- Gitignored local data and outputs: `audubon/`, `.cache/`, `models/`, `output/`, `.env`.

## Rules and invariants

- Follow Audubon's CBC Data Terms of Use: never automate downloads from Audubon's portal, keep raw downloads local and gitignored (`audubon/`), never redistribute raw tables, keep Audubon's credit line and `accessed_on` citation on derived forecasts, and remind users to submit Audubon's data use form before publishing.
- Circle filenames in `circles/<name>.toml` must use lowercase letters, digits, `-`, or `_`; unzipped `[audubon_download]` folders require `accessed_on`.
- Every modeled species must exist in `src/cbc_forecast/model/species_groups.csv`; `fit-model` stops on any missing species.
- Keep `EBIRD_API_KEY` in gitignored `.env` or environment variables only; never log, cache, or commit it.
- When onboarding a new CBC circle, Audubon download, local data sources, or pooled fit, read `.agents/skills/adapt-circle/SKILL.md`.

## CI

`.github/workflows/ci.yml`: on pull requests, `ruff format --check`, `ruff check`, `mypy`, `pytest` against PostGIS 18 on port `5433`, and the wheel installed outside `src/` running `cbc-forecast --help` and `tests/test_package_data.py`. On push to main, only the full suite against the installed wheel. A new file under `src/cbc_forecast/` that is not Python must be listed in `tests/test_package_data.py`.
