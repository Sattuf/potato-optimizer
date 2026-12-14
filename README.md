# potato-optimizer

Recommends a potato planting plan (planting date, seed density, irrigation thresholds,
nitrogen splits, harvest date) that maximizes expected profit for a farmer's conditions,
by running optimization algorithms over a calibrated AquaCrop simulator (or a fast
surrogate model) across decades of historical weather.

See `PROGRESS.md` for the task-by-task status, decisions and explanations.

## Quick start (local)

```powershell
uv sync --python 3.11 --all-extras
uv run pytest
uv run ruff check .
uv run mypy
```

Copy `.env.example` to `.env` for local settings. Never commit `.env`.

## Run the application

With Docker (nothing else needed):

```powershell
docker compose up --build
```

UI: http://localhost:8501 - API docs: http://localhost:8000/docs

Without Docker (two terminals):

```powershell
uv run uvicorn potato_opt.api.main:create_app --factory --port 8000
uv run --extra ui streamlit run app/streamlit_app.py
```

### Goals

In the UI each goal opens its own dialog; the API takes the same goal as `objective`.

| Goal | `objective` | What is optimized | Extra inputs |
|---|---|---|---|
| Highest profit | `mean_profit` / `p10_profit` | average or bad-year (P10) profit | potato price |
| Lowest cost | `min_cost` | cost per ha, with the season counted a success only above yield floors | `targets` (average and bad-year yield) |
| Highest yield | `max_yield` | average yield; then the cheapest plan within 1 % of the best yield | - |

All goals respect the water quota, nitrogen cap and budget, and use PSO, the best of five
algorithms in the task-7 comparison.

## Reproduce the experiments

Every script takes `--quick` (small, for a laptop) or `--full` (GitHub Actions).
Results are written to `experiments/results/<experiment>/<quick|full>/` with their config.

| Task | Command |
|---|---|
| 2 data | `uv run python -m potato_opt.data.fetch --site configs/sites/al_ghab.yaml --quick` |
| 4 twin | `uv run python -m potato_opt.calibrate.twin --quick` |
| 5 calibration | `uv run python -m potato_opt.calibrate.de --quick` |
| 6 DE vs random | `uv run python -m potato_opt.optimize.single --quick` |
| 7 comparison | `uv run python -m potato_opt.optimize.compare --quick` then `uv run python -m potato_opt.optimize.analyze --traces experiments/results/compare/quick/traces` |
| 8 Pareto | `uv run python -m potato_opt.optimize.pareto --quick` |
| 9 surrogate | `uv run python -m potato_opt.surrogate.dataset --quick` then `uv run python -m potato_opt.surrogate.model --quick` |

Full runs in the cloud (repository Actions tab, or):

```powershell
gh workflow run heavy.yml -f experiment=calibration
```

`experiment` is one of `fetch-data`, `calibration`, `optimize-de`, `compare`, `pareto`, `surrogate`.

## Layout

| Path | Purpose |
|---|---|
| `src/potato_opt/data` | weather/soil retrieval, cleaning, pandera schemas |
| `src/potato_opt/sim` | `simulate()` wrapper around AquaCrop |
| `src/potato_opt/calibrate` | calibration and twin experiment |
| `src/potato_opt/optimize` | problem formulation, algorithms, benchmarks |
| `src/potato_opt/surrogate` | surrogate data generation and training |
| `src/potato_opt/api` | FastAPI server |
| `app/` | Streamlit UI |
| `configs/` | sites, cultivars, prices, experiments (YAML, read via pydantic) |
| `experiments/` | notebooks and saved results with their configs |
| `data/` | raw / processed / simulations (not in git) |

## CI

- `CI` (every push): ruff, mypy --strict, pytest, gitleaks, pip-audit.
- `Docker` (every push): builds the image, starts `docker compose`, runs one optimization through it.
- `Heavy experiments` (manual `workflow_dispatch`): long runs, results uploaded as artifacts.
