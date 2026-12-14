"""Task 4 acceptance (scaled down for CI): schema-valid and reproducible twin data."""

from pathlib import Path

import numpy as np
import pandas as pd
import pandera.errors
import pytest

from potato_opt.calibrate.twin import add_noise, generate_twin, sample_plan
from potato_opt.config import TwinConfig, load_cultivar, load_yaml_model
from potato_opt.data.schemas import FieldObservationSchema
from potato_opt.sim.models import NDose, Plan, plan_from_columns, plan_to_columns

N_TEST_FIELDS = 6


@pytest.fixture(scope="module")
def twin_cfg() -> TwinConfig:
    root = Path(__file__).resolve().parents[1]
    cfg = load_yaml_model(root / "configs/experiments/twin.yaml", TwinConfig)
    # The committed weather fixture covers 2015-2016 only.
    return cfg.model_copy(
        update={"years": cfg.years.model_copy(update={"first": 2015, "last": 2015})}
    )


@pytest.fixture(scope="module")
def truth():
    return load_cultivar(Path(__file__).resolve().parents[1] / "configs/cultivars/twin_truth.yaml")


@pytest.fixture(scope="module")
def twin_data(twin_cfg, truth, site_and_weather):
    site, weather = site_and_weather
    return generate_twin(twin_cfg, site, weather, truth, N_TEST_FIELDS)


def test_observations_pass_schema(twin_data) -> None:
    _, observed = twin_data
    assert len(observed) == N_TEST_FIELDS
    FieldObservationSchema.validate(observed)


def test_same_seed_same_data(twin_cfg, truth, site_and_weather, twin_data) -> None:
    site, weather = site_and_weather
    _, again = generate_twin(twin_cfg, site, weather, truth, N_TEST_FIELDS)
    pd.testing.assert_frame_equal(twin_data[1], again)


def test_other_seed_other_data(twin_cfg, truth, site_and_weather, twin_data) -> None:
    site, weather = site_and_weather
    other = twin_cfg.model_copy(update={"seed": twin_cfg.seed + 1})
    _, obs = generate_twin(other, site, weather, truth, N_TEST_FIELDS)
    assert not obs["yield_t_ha"].equals(twin_data[1]["yield_t_ha"])


def test_noise_is_bounded(twin_cfg, twin_data) -> None:
    clean, observed = twin_data
    rel = (observed["yield_t_ha"] / clean["yield_t_ha"] - 1).abs()
    assert (rel <= twin_cfg.noise.yield_rel + 1e-12).all()
    assert (rel > 0).any()
    for col in ["date_emergence", "date_tuber_init", "date_maturity"]:
        shift = (observed[col] - clean[col]).dt.days.abs()
        assert (shift <= twin_cfg.noise.date_days).all()


def test_noise_stream_independent_of_plans(twin_cfg, twin_data) -> None:
    clean, _ = twin_data
    noisy_a = add_noise(clean, twin_cfg.noise, np.random.default_rng(1))
    noisy_b = add_noise(clean, twin_cfg.noise, np.random.default_rng(2))
    plan_cols = ["planting_doy", "plant_density_per_ha", "smt1_pct"]
    pd.testing.assert_frame_equal(noisy_a[plan_cols], noisy_b[plan_cols])


def test_sampled_plans_within_ranges(twin_cfg) -> None:
    rng = np.random.default_rng(0)
    s = twin_cfg.plan_sampling
    for _ in range(200):
        p = sample_plan(s, rng)
        assert s.planting_doy.low <= p.planting_doy <= s.planting_doy.high
        assert s.plant_density_per_ha.low <= p.plant_density_per_ha <= s.plant_density_per_ha.high
        assert all(s.smt_pct.low <= v <= s.smt_pct.high for v in p.smt_pct)
        assert len(p.n_doses) <= s.max_n_doses
        assert [d.dap for d in p.n_doses] == sorted(d.dap for d in p.n_doses)


def test_plan_columns_round_trip() -> None:
    plan = Plan(
        planting_doy=70,
        plant_density_per_ha=45_000,
        smt_pct=(30, 40, 50, 60),
        n_doses=(NDose(amount_kg_ha=50, dap=10), NDose(amount_kg_ha=70, dap=45)),
    )
    assert plan_from_columns(plan_to_columns(plan, max_n_doses=3)) == plan
    with pytest.raises(ValueError, match="doses"):
        plan_to_columns(plan, max_n_doses=1)


def test_schema_rejects_bad_stage_order(twin_data) -> None:
    _, observed = twin_data
    bad = observed.copy()
    bad.loc[0, "date_emergence"] = bad.loc[0, "date_planting"] - pd.Timedelta(days=1)
    with pytest.raises(pandera.errors.SchemaError):
        FieldObservationSchema.validate(bad)


def test_schema_rejects_missing(twin_data) -> None:
    _, observed = twin_data
    bad = observed.copy()
    bad.loc[0, "date_tuber_init"] = pd.NaT
    with pytest.raises(pandera.errors.SchemaError):
        FieldObservationSchema.validate(bad)
