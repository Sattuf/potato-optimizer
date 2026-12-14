"""Task 9: sampling, features, the two-part surrogate and its evaluator (fast, no AquaCrop)."""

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
from potato_opt.sim.aquacrop_sim import crop_temperature_limits
from potato_opt.sim.models import NDose, Plan
from potato_opt.sim.nitrogen import effective_nitrogen, n_yield_factor
from potato_opt.surrogate.dataset import sample_inputs
from potato_opt.surrogate.features import (
    TARGETS,
    SeasonFeatures,
    feature_names,
    growing_degree_days,
)
from potato_opt.surrogate.model import Surrogate, SurrogateEvaluator, fit, score, split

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
    assert (df["source"] == "uniform").all()
    b = base.bounds
    assert df["planting_doy"].between(b.planting_doy.low, b.planting_doy.high).all()
    assert df["year"].between(cfg.years.first, cfg.years.last).all()
    # Latin hypercube: each of the n equal slices of a variable holds exactly one sample.
    unit = (df["smt2_pct"] - b.smt_pct.low) / (b.smt_pct.high - b.smt_pct.low)
    assert sorted(np.floor(unit * n).clip(0, n - 1).astype(int)) == list(range(n))
    pd.testing.assert_frame_equal(df, sample_inputs(cfg, base, n))


def test_failure_region_sample_only_low_smt1(cfgs) -> None:
    cfg, base = cfgs
    df = sample_inputs(cfg, base, 40, source="failure_region")
    assert (df["source"] == "failure_region").all()
    assert df["smt1_pct"].max() <= cfg.failure_region.smt1_max_pct
    assert df["smt2_pct"].max() > cfg.failure_region.smt1_max_pct  # other stages unrestricted


def test_gdd_matches_aquacrop_method_3() -> None:
    tmax = pd.Series([30.0, 10.0, 1.0])
    tmin = pd.Series([20.0, 4.0, -5.0])
    gdd = growing_degree_days(tmax, tmin, tbase=2.0, tupp=26.0)
    # (26 + 20)/2 - 2 = 21 ; (10 + 4)/2 - 2 = 5 ; both below base -> 0
    assert list(gdd) == [21.0, 5.0, 0.0]


def test_season_features_match_direct_sums(site_and_weather, cultivar) -> None:
    _, weather = site_and_weather
    tbase, tupp = crop_temperature_limits(cultivar)
    sf = SeasonFeatures(weather, window_days=120, n_blocks=4, tbase=tbase, tupp=tupp)
    plan = Plan(planting_doy=60, plant_density_per_ha=40_000, smt_pct=(50, 50, 50, 50))
    row = sf.row(plan, 2015)
    assert list(row) == sf.names
    window = weather[(weather["date"] >= "2015-03-01") & (weather["date"] <= "2015-06-28")]
    assert row["w_precip_mm"] == pytest.approx(window["precip_mm"].sum())
    assert row["w_tmax_mean_c"] == pytest.approx(window["tmax_c"].mean())
    block1 = window.iloc[30:60]
    assert row["b1_p"] == pytest.approx(block1["precip_mm"].sum())
    assert row["b1_tn"] == pytest.approx(block1["tmin_c"].mean())
    with pytest.raises(ValueError, match="does not cover"):
        sf.row(plan.model_copy(update={"planting_doy": 300}), 2016)
    with pytest.raises(ValueError, match="multiple"):
        SeasonFeatures(weather, window_days=100, n_blocks=3, tbase=tbase, tupp=tupp)


def _synthetic(
    cfg: SurrogateConfig, n: int = 1500, seed: int = 0, smt1_max: float = 1.0
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = feature_names(cfg.n_blocks)
    df = pd.DataFrame({f: rng.uniform(0, 1, n) for f in names})
    df["smt1_pct"] *= smt1_max
    df["source"] = "uniform" if smt1_max == 1.0 else "failure_region"
    df["yield_water_limited_t_ha"] = 30 + 20 * df["smt1_pct"] - 10 * (df["planting_doy"] - 0.5) ** 2
    df["irrigation_mm"] = 300 + 200 * df["smt2_pct"] - 100 * df["w_precip_mm"]
    df["season_days"] = 100 + 20 * df["w_tmax_mean_c"]
    # crop failures in a clear corner: very low smt1 and very dry first block
    dead = (df["smt1_pct"] < 0.1) & (df["b0_p"] < 0.3)
    df.loc[dead, TARGETS] = [0.0, 75.0, 14.0]
    return df


def test_two_part_model_learns_failures(cfgs, tmp_path) -> None:
    cfg, _ = cfgs
    small = cfg.model_copy(update={"xgboost": {**cfg.xgboost, "n_estimators": 200}})
    data = _synthetic(cfg)
    extra = _synthetic(cfg, n=400, seed=1, smt1_max=0.15)  # concentrated where failures happen
    train, test = split(pd.concat([data, extra], ignore_index=True), small)
    assert (test["source"] == "uniform").all()  # test never contains the targeted samples
    model = fit(train, small, tbase=2.0, tupp=26.0)
    m = score(model, test, small.failure_yield_t_ha)
    assert m["yield_water_limited_t_ha"]["r2"] > 0.95
    assert m["failures"]["in_test"] > 0
    assert m["failures"]["detected"] >= 0.8 * m["failures"]["in_test"]
    model.save(tmp_path)
    again = Surrogate.load(tmp_path)
    x = test[model.names].to_numpy()
    np.testing.assert_allclose(
        again.predict(x)["irrigation_mm"], model.predict(x)["irrigation_mm"], rtol=1e-6
    )


class _Constant:
    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.full(len(x), self.value)


def test_surrogate_evaluator_uses_same_nitrogen_and_profit(site_and_weather, cfgs) -> None:
    cfg, base = cfgs
    _, weather = site_and_weather
    cultivar = load_cultivar(ROOT / base.cultivar)
    prices = load_prices(ROOT / base.prices)
    surrogate = Surrogate(
        classifier=None,
        regressors={
            "yield_water_limited_t_ha": _Constant(50.0),
            "irrigation_mm": _Constant(400.0),
            "season_days": _Constant(110.0),
        },
        names=feature_names(cfg.n_blocks),
        window_days=cfg.weather_window_days,
        n_blocks=cfg.n_blocks,
        tbase=2.0,
        tupp=26.0,
        threshold=0.5,
        failed_values={},
    )
    ev_fn = SurrogateEvaluator(surrogate, weather, cultivar, [2015], prices)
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


def test_samples_respect_first_stage_bound(cfgs) -> None:
    cfg, base = cfgs
    df = sample_inputs(cfg, base, 200)
    assert df["smt1_pct"].min() >= base.bounds.smt1_pct.low
    assert df["smt2_pct"].min() < base.bounds.smt1_pct.low  # other stages keep their range
    assert sample_inputs(cfg, base, 0, source="failure_region").empty
