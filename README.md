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
- `Heavy experiments` (manual `workflow_dispatch`): long runs, results uploaded as artifacts.
