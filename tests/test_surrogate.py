"""Task 9: sampling, features, training and the surrogate evaluator (fast, no AquaCrop)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from potato_opt.config import (
    OptimizeConfig,
    SurrogateConfig,
    load_cultivar,
    load_prices,
    load_yaml_model,
)
from potato_opt.sim.models import NDose, Plan
from potato_opt.sim.nitrogen import effective_nitrogen, n_yield_factor
from potato_opt.surrogate.dataset import sample_inputs
from potato_opt.surrogate.features import FEATURES, TARGETS, feature_row, weather_features
from potato_opt.surrogate.model import SurrogateEvaluator, load_models, save_models, train_models

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cfgs() -> tuple[SurrogateConfig, OptimizeConfig]:
    cfg = load_yaml_model(ROOT / "configs/experiments/surrogate.yaml", SurrogateConfig)
    return cfg, load_yaml_model(ROOT / cfg.base_config, OptimizeConfig)


def test_lhs_sample_within_bounds_and_stratified(cfgs) -> None:
    cfg, base = cfgs
    n = 50
    df = sample_inputs(cfg, base, n)
    assert len(df) == n
    b = base.bounds
    assert df["planting_doy"].between(b.planting_doy.low, b.planting_doy.high).all()
    assert df["smt1_pct"].between(b.smt_pct.low, b.smt_pct.high).all()
    assert df["year"].between(cfg.years.first, cfg.years.last).all()
    # Latin hypercube: each of the n equal slices of a variable holds exactly one sample.
    unit = (df["smt2_pct"] - b.smt_pct.low) / (b.smt_pct.high - b.smt_pct.low)
    assert sorted(np.floor(unit * n).clip(0, n - 1).astype(int)) == list(range(n))
    pd.testing.assert_frame_equal(df, sample_inputs(cfg, base, n))


def test_weather_features(site_and_weather) -> None:
    _, weather = site_and_weather
    f = weather_features(weather, planting_doy=60, year=2015, window_days=120)
    window = weather[(weather["date"] >= "2015-03-01") & (weather["date"] <= "2015-06-28")]
    assert f["w_precip_mm"] == pytest.approx(window["precip_mm"].sum())
    assert f["w_tmax_mean_c"] == pytest.approx(window["tmax_c"].mean())
    with pytest.raises(ValueError, match="covers"):
        weather_features(weather, planting_doy=300, year=2016, window_days=120)


def _synthetic_samples(n: int = 1500) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame({f: rng.uniform(0, 1, n) for f in FEATURES})
    df["yield_water_limited_t_ha"] = 30 + 20 * df["smt1_pct"] - 10 * (df["planting_doy"] - 0.5) ** 2
    df["irrigation_mm"] = 300 + 200 * df["smt2_pct"] - 100 * df["w_precip_mm"]
    df["season_days"] = 100 + 20 * df["w_tmax_mean_c"]
    return df


def test_train_models_fits_smooth_function(cfgs, tmp_path) -> None:
    cfg, _ = cfgs
    small = cfg.model_copy(update={"xgboost": {**cfg.xgboost, "n_estimators": 200}})
    models, metrics = train_models(_synthetic_samples(), small)
    assert set(metrics) == set(TARGETS)
    assert all(m["r2"] > 0.95 for m in metrics.values())
    save_models(models, tmp_path)
    again = load_models(tmp_path)
    x = _synthetic_samples(5)[FEATURES].to_numpy()
    np.testing.assert_allclose(
        again["irrigation_mm"].predict(x), models["irrigation_mm"].predict(x), rtol=1e-6
    )


class Constant:
    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.full(len(x), self.value)


def test_surrogate_evaluator_uses_same_nitrogen_and_profit(site_and_weather, cfgs) -> None:
    cfg, base = cfgs
    _, weather = site_and_weather
    cultivar = load_cultivar(ROOT / base.cultivar)
    prices = load_prices(ROOT / base.prices)
    models = {
        "yield_water_limited_t_ha": Constant(50.0),
        "irrigation_mm": Constant(400.0),
        "season_days": Constant(110.0),
    }
    ev_fn = SurrogateEvaluator(models, weather, cultivar, [2015], prices, cfg.weather_window_days)
    plan = Plan(
        planting_doy=60,
        plant_density_per_ha=40_000,
        smt_pct=(50, 50, 50, 50),
        n_doses=(NDose(amount_kg_ha=100, dap=40),),
    )
    ev = ev_fn(plan)
    factor = n_yield_factor(
        effective_nitrogen(plan.n_doses, cultivar.nitrogen, 110), cultivar.nitrogen
    )
    assert ev.mean_yield == pytest.approx(50.0 * factor)
    assert ev.mean_water == pytest.approx(400.0)
    assert set(feature_row(plan, weather, 2015, cfg.weather_window_days)) == set(FEATURES)
