"""Helpers shared by API and UI tests (imported, not collected)."""

from pathlib import Path

import numpy as np
import pandas as pd

from potato_opt.config import ApiConfig, SurrogateConfig, load_yaml_model
from potato_opt.surrogate.features import TARGETS, feature_names
from potato_opt.surrogate.model import fit

ROOT = Path(__file__).resolve().parents[1]


def api_config(tmp_path: Path, **limits: int) -> ApiConfig:
    cfg = load_yaml_model(ROOT / "configs/api.yaml", ApiConfig)
    surrogate = cfg.surrogate.model_copy(
        update={"site": ROOT / cfg.surrogate.site, "models_dir": tmp_path / "no_models"}
    )
    return cfg.model_copy(
        update={
            "cultivar": ROOT / cfg.cultivar,
            "prices": ROOT / cfg.prices,
            "optimize_base": ROOT / cfg.optimize_base,
            "surrogate": surrogate,
            "limits": cfg.limits.model_copy(update=limits),
        }
    )


def tiny_surrogate(models_dir: Path) -> None:
    """A real (tiny) surrogate with near-constant answers, saved where the API looks."""
    cfg = load_yaml_model(ROOT / "configs/experiments/surrogate.yaml", SurrogateConfig)
    cfg = cfg.model_copy(update={"xgboost": {**cfg.xgboost, "n_estimators": 3}})
    rng = np.random.default_rng(0)
    data = pd.DataFrame({f: rng.uniform(0, 100, 60) for f in feature_names(cfg.n_blocks)})
    answers = {"yield_water_limited_t_ha": 45.0, "irrigation_mm": 400.0, "season_days": 110.0}
    for target in TARGETS:
        data[target] = answers[target] + rng.normal(0, 1, len(data))
    fit(data, cfg, tbase=2.0, tupp=26.0).save(models_dir)
