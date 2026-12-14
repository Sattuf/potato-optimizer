"""Train the XGBoost surrogate and use it as an ``Evaluator`` (drop-in for AquaCrop).

The surrogate has two parts (a "hurdle" model):

1. a classifier: will the crop fail right after emergence in this season?
2. regressors for water-limited yield, irrigation and season length of normal seasons.

A predicted failure gets the average outcome of failed training seasons (no yield).
Splitting the two avoids asking one smooth model to jump from ~50 t/ha to 0.

Usage::

    python -m potato_opt.surrogate.model --quick   # train on the quick samples
    python -m potato_opt.surrogate.model --full
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier, XGBRegressor

from potato_opt import __version__
from potato_opt.config import (
    CultivarConfig,
    OptimizeConfig,
    PricesConfig,
    SurrogateConfig,
    load_cultivar,
    load_yaml_model,
)
from potato_opt.data.schemas import SurrogateSampleSchema
from potato_opt.optimize.evaluate import Evaluation, summarize
from potato_opt.sim.aquacrop_sim import crop_temperature_limits, planting_date
from potato_opt.sim.models import Plan, SimResult
from potato_opt.sim.nitrogen import effective_nitrogen, n_yield_factor
from potato_opt.surrogate.features import TARGETS, SeasonFeatures, feature_names

META_FILE = "surrogate.json"
CLASSIFIER_FILE = "failure.json"
INT_PARAMS = {"n_estimators", "max_depth"}


def _params(raw: dict[str, float]) -> dict[str, float | int]:
    return {k: (int(v) if k in INT_PARAMS else v) for k, v in raw.items()}


@dataclass
class Surrogate:
    """Trained models plus everything needed to build their inputs."""

    classifier: XGBClassifier | None
    regressors: dict[str, XGBRegressor]
    names: list[str]
    window_days: int
    n_blocks: int
    tbase: float
    tupp: float
    threshold: float
    failed_values: dict[str, float]

    def predict(self, x: np.ndarray) -> dict[str, np.ndarray]:
        """Predicted targets for each row of ``x`` (columns in ``names`` order)."""
        out = {t: self.regressors[t].predict(x).astype(float) for t in TARGETS}
        if self.classifier is not None:
            failed = self.classifier.predict_proba(x)[:, 1] > self.threshold
            for t in TARGETS:
                out[t] = np.where(failed, self.failed_values[t], out[t])
        return out

    def features(self, weather: pd.DataFrame) -> SeasonFeatures:
        """Feature builder matching this model."""
        return SeasonFeatures(weather, self.window_days, self.n_blocks, self.tbase, self.tupp)

    def save(self, folder: Path) -> None:
        """Save models (XGBoost JSON) and metadata."""
        folder.mkdir(parents=True, exist_ok=True)
        for target, model in self.regressors.items():
            model.save_model(folder / f"{target}.json")
        if self.classifier is not None:
            self.classifier.save_model(folder / CLASSIFIER_FILE)
        meta = {
            "names": self.names,
            "window_days": self.window_days,
            "n_blocks": self.n_blocks,
            "tbase": self.tbase,
            "tupp": self.tupp,
            "threshold": self.threshold,
            "failed_values": self.failed_values,
            "has_classifier": self.classifier is not None,
        }
        (folder / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> Surrogate:
        """Load a surrogate saved by ``save``."""
        meta = json.loads((folder / META_FILE).read_text(encoding="utf-8"))
        regressors = {}
        for target in TARGETS:
            model = XGBRegressor()
            model.load_model(folder / f"{target}.json")
            regressors[target] = model
        classifier = None
        if meta["has_classifier"]:
            classifier = XGBClassifier()
            classifier.load_model(folder / CLASSIFIER_FILE)
        return cls(
            classifier=classifier,
            regressors=regressors,
            names=list(meta["names"]),
            window_days=int(meta["window_days"]),
            n_blocks=int(meta["n_blocks"]),
            tbase=float(meta["tbase"]),
            tupp=float(meta["tupp"]),
            threshold=float(meta["threshold"]),
            failed_values={k: float(v) for k, v in meta["failed_values"].items()},
        )


def split(samples: pd.DataFrame, cfg: SurrogateConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test = a share of the uniform samples only; train = the rest (failure-region included)."""
    uniform = samples[samples["source"] == "uniform"]
    train_u, test = train_test_split(uniform, test_size=cfg.test_fraction, random_state=cfg.seed)
    train = pd.concat([train_u, samples[samples["source"] != "uniform"]])
    return train, test


def fit(train: pd.DataFrame, cfg: SurrogateConfig, tbase: float, tupp: float) -> Surrogate:
    """Fit the failure classifier and the normal-season regressors."""
    names = feature_names(cfg.n_blocks)
    failed = (train["yield_water_limited_t_ha"] < cfg.failure_yield_t_ha).to_numpy()
    x = train[names].to_numpy(dtype=float)
    classifier = None
    if failed.any() and not failed.all():
        classifier = XGBClassifier(**_params(cfg.classifier), random_state=cfg.seed, n_jobs=1)
        classifier.fit(x, failed.astype(int))
    regressors = {}
    for target in TARGETS:
        model = XGBRegressor(**_params(cfg.xgboost), random_state=cfg.seed, n_jobs=1)
        model.fit(x[~failed], train.loc[~failed, target].to_numpy())
        regressors[target] = model
    failed_values = {
        t: float(train.loc[failed, t].mean()) if failed.any() else 0.0 for t in TARGETS
    }
    return Surrogate(
        classifier=classifier,
        regressors=regressors,
        names=names,
        window_days=cfg.weather_window_days,
        n_blocks=cfg.n_blocks,
        tbase=tbase,
        tupp=tupp,
        threshold=cfg.threshold,
        failed_values=failed_values,
    )


def score(model: Surrogate, test: pd.DataFrame, failure_yield: float) -> dict[str, Any]:
    """R2/RMSE/MAE per target on all test seasons and on normal seasons; failure detection."""
    x = test[model.names].to_numpy(dtype=float)
    pred = model.predict(x)
    failed = (test["yield_water_limited_t_ha"] < failure_yield).to_numpy()
    predicted_failed = pred["yield_water_limited_t_ha"] < failure_yield
    metrics: dict[str, Any] = {}
    for t in TARGETS:
        truth = test[t].to_numpy()
        metrics[t] = {
            "r2": float(r2_score(truth, pred[t])),
            "rmse": float(np.sqrt(mean_squared_error(truth, pred[t]))),
            "mae": float(mean_absolute_error(truth, pred[t])),
            "r2_normal_seasons": float(r2_score(truth[~failed], pred[t][~failed])),
        }
    metrics["failures"] = {
        "in_test": int(failed.sum()),
        "detected": int((predicted_failed & failed).sum()),
        "false_alarms": int((predicted_failed & ~failed).sum()),
        "n_test": len(test),
    }
    return metrics


@dataclass
class SurrogateEvaluator:
    """``Evaluator`` that predicts AquaCrop outputs instead of simulating.

    The nitrogen factor and profit use exactly the same code as the AquaCrop path.
    """

    surrogate: Surrogate
    weather: pd.DataFrame
    cultivar: CultivarConfig
    years: list[int]
    prices: PricesConfig

    def __post_init__(self) -> None:
        """Index the weather once."""
        self._features = self.surrogate.features(self.weather)

    def predict_seasons(self, plan: Plan) -> list[SimResult]:
        """Predicted season results for ``plan`` in every year."""
        x = self._features.matrix([self._features.row(plan, y) for y in self.years])
        pred = self.surrogate.predict(x)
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


def run(config_path: Path, *, quick: bool) -> dict[str, Any]:
    """Train on the generated samples; save models, metrics and feature importances."""
    cfg = load_yaml_model(config_path, SurrogateConfig)
    base = load_yaml_model(cfg.base_config, OptimizeConfig)
    tbase, tupp = crop_temperature_limits(load_cultivar(base.cultivar))
    out_dir = cfg.output_dir / ("quick" if quick else "full")
    samples = SurrogateSampleSchema.validate(pd.read_parquet(out_dir / "samples.parquet"))
    train, test = split(samples, cfg)
    model = fit(train, cfg, tbase, tupp)
    model.save(out_dir / "models")
    metrics = score(model, test, cfg.failure_yield_t_ha)
    importance = pd.DataFrame(
        {t: m.feature_importances_ for t, m in model.regressors.items()}, index=model.names
    )
    importance.to_csv(out_dir / "feature_importance.csv")
    report = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "potato_opt_version": __version__,
        "mode": "quick" if quick else "full",
        "config": json.loads(cfg.model_dump_json()),
        "n_samples": len(samples),
        "n_train": len(train),
        "n_test": len(test),
        "failures_in_training": int(
            (train["yield_water_limited_t_ha"] < cfg.failure_yield_t_ha).sum()
        ),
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
