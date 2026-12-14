"""Train the XGBoost surrogate and use it as an ``Evaluator`` (drop-in for AquaCrop).

Usage::

    python -m potato_opt.surrogate.model --quick   # train on the quick samples
    python -m potato_opt.surrogate.model --full
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from potato_opt import __version__
from potato_opt.config import CultivarConfig, PricesConfig, SurrogateConfig, load_yaml_model
from potato_opt.data.schemas import SurrogateSampleSchema
from potato_opt.optimize.evaluate import Evaluation, summarize
from potato_opt.sim.aquacrop_sim import planting_date
from potato_opt.sim.models import Plan, SimResult
from potato_opt.sim.nitrogen import effective_nitrogen, n_yield_factor
from potato_opt.surrogate.features import FEATURES, TARGETS, as_matrix, feature_row


def train_models(
    samples: pd.DataFrame, cfg: SurrogateConfig
) -> tuple[dict[str, XGBRegressor], dict[str, dict[str, float]]]:
    """Fit one XGBoost regressor per target; report R2/RMSE/MAE on a held-out test split."""
    train, test = train_test_split(samples, test_size=cfg.test_fraction, random_state=cfg.seed)
    models: dict[str, XGBRegressor] = {}
    metrics: dict[str, dict[str, float]] = {}
    params = {
        k: (int(v) if k in {"n_estimators", "max_depth"} else v) for k, v in cfg.xgboost.items()
    }
    for target in TARGETS:
        model = XGBRegressor(**params, random_state=cfg.seed, n_jobs=1)
        model.fit(as_matrix(train), train[target].to_numpy())
        pred = model.predict(as_matrix(test))
        truth = test[target].to_numpy()
        metrics[target] = {
            "r2": float(r2_score(truth, pred)),
            "rmse": float(np.sqrt(mean_squared_error(truth, pred))),
            "mae": float(mean_absolute_error(truth, pred)),
            "n_train": len(train),
            "n_test": len(test),
        }
        models[target] = model
    return models, metrics


@dataclass
class SurrogateEvaluator:
    """``Evaluator`` that predicts AquaCrop outputs with XGBoost instead of simulating.

    The nitrogen factor and profit use exactly the same code as the AquaCrop path.
    """

    models: dict[str, XGBRegressor]
    weather: pd.DataFrame
    cultivar: CultivarConfig
    years: list[int]
    prices: PricesConfig
    window_days: int
    _cache: dict[int, dict[str, float]] = field(default_factory=dict, repr=False)

    def predict_seasons(self, plan: Plan) -> list[SimResult]:
        """Predicted season results for ``plan`` in every year."""
        x = as_matrix([feature_row(plan, self.weather, y, self.window_days) for y in self.years])
        pred = {t: self.models[t].predict(x) for t in TARGETS}
        results = []
        for i, year in enumerate(self.years):
            wl_yield = max(float(pred["yield_water_limited_t_ha"][i]), 0.0)
            season_days = max(round(float(pred["season_days"][i])), 1)
            n_eff = effective_nitrogen(plan.n_doses, self.cultivar.nitrogen, season_days)
            factor = n_yield_factor(n_eff, self.cultivar.nitrogen)
            planted: date = planting_date(plan.planting_doy, year)
            results.append(
                SimResult(
                    year=year,
                    date_planting=planted,
                    date_emergence=None,
                    date_tuber_init=None,
                    date_harvest=planted + timedelta(days=season_days),
                    yield_t_ha=wl_yield * factor,
                    yield_water_limited_t_ha=wl_yield,
                    biomass_t_ha=float("nan"),
                    n_yield_factor=factor,
                    irrigation_mm=max(float(pred["irrigation_mm"][i]), 0.0),
                    n_kg_ha=plan.n_total_kg_ha,
                    n_effective_kg_ha=n_eff,
                )
            )
        return results

    def __call__(self, plan: Plan) -> Evaluation:
        """Evaluate ``plan`` over ``years`` using predictions."""
        return summarize(plan, self.predict_seasons(plan), self.prices)


def save_models(models: dict[str, XGBRegressor], folder: Path) -> None:
    """Save each model in XGBoost's portable JSON format."""
    folder.mkdir(parents=True, exist_ok=True)
    for target, model in models.items():
        model.save_model(folder / f"{target}.json")


def load_models(folder: Path) -> dict[str, XGBRegressor]:
    """Load models saved by ``save_models``."""
    models = {}
    for target in TARGETS:
        model = XGBRegressor()
        model.load_model(folder / f"{target}.json")
        models[target] = model
    return models


def run(config_path: Path, *, quick: bool) -> dict[str, Any]:
    """Train on the generated samples and save models, metrics and importances."""
    cfg = load_yaml_model(config_path, SurrogateConfig)
    out_dir = cfg.output_dir / ("quick" if quick else "full")
    samples = SurrogateSampleSchema.validate(pd.read_parquet(out_dir / "samples.parquet"))
    models, metrics = train_models(samples, cfg)
    save_models(models, out_dir / "models")
    importance = pd.DataFrame(
        {t: m.feature_importances_ for t, m in models.items()}, index=FEATURES
    )
    importance.to_csv(out_dir / "feature_importance.csv")
    report = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "potato_opt_version": __version__,
        "mode": "quick" if quick else "full",
        "config": json.loads(cfg.model_dump_json()),
        "n_samples": len(samples),
        "metrics": metrics,
        "success": metrics["yield_water_limited_t_ha"]["r2"] > cfg.min_r2,
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m potato_opt.surrogate.model``."""
    parser = argparse.ArgumentParser(description="Train the XGBoost surrogate.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/surrogate.yaml"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--full", action="store_true")
    args = parser.parse_args(argv)
    r = run(args.config, quick=not args.full)
    print(json.dumps({"metrics": r["metrics"], "success": r["success"]}, indent=2))
    return 0 if r["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
