"""Task 5: calibration objective and DE runner (fast checks; the full run is on Actions)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from potato_opt.calibrate.de import recovery_errors, run_de
from potato_opt.calibrate.objective import CalibrationObjective, observed_targets, with_params
from potato_opt.calibrate.twin import generate_twin
from potato_opt.config import CalibrationConfig, TwinConfig, load_cultivar, load_yaml_model

ROOT = Path(__file__).resolve().parents[1]
N_FIELDS = 4


@pytest.fixture(scope="module")
def cal_cfg() -> CalibrationConfig:
    return load_yaml_model(ROOT / "configs/experiments/calibration.yaml", CalibrationConfig)


@pytest.fixture(scope="module")
def objective(site_and_weather, cal_cfg) -> CalibrationObjective:
    site, weather = site_and_weather
    twin = load_yaml_model(ROOT / "configs/experiments/twin.yaml", TwinConfig)
    twin = twin.model_copy(
        update={"years": twin.years.model_copy(update={"first": 2015, "last": 2015})}
    )
    truth = load_cultivar(ROOT / twin.truth_cultivar)
    _, observed = generate_twin(twin, site, weather, truth, N_FIELDS)
    return CalibrationObjective(
        site=site,
        weather=weather,
        cultivar=load_cultivar(ROOT / cal_cfg.start_cultivar),
        param_names=list(cal_cfg.params),
        observations=observed,
        weights=cal_cfg.weights,
        failure_cost=cal_cfg.failure_cost,
    )


def _truth_vector(cal_cfg: CalibrationConfig) -> np.ndarray:
    truth = load_cultivar(ROOT / "configs/cultivars/twin_truth.yaml").params
    return np.array([truth[k] for k in cal_cfg.params])


def test_truth_inside_search_bounds(cal_cfg) -> None:
    for name, value in zip(cal_cfg.params, _truth_vector(cal_cfg), strict=True):
        assert cal_cfg.params[name].low < value < cal_cfg.params[name].high


def test_cost_lower_at_truth_than_at_default(objective, cal_cfg) -> None:
    default = load_cultivar(ROOT / cal_cfg.start_cultivar)
    from aquacrop.entities.crop import crop_params

    base = crop_params[default.aquacrop_base]
    x_default = np.array([base[k] for k in cal_cfg.params])
    assert objective(_truth_vector(cal_cfg)) < objective(x_default)


def test_failure_cost_when_simulation_impossible(objective, cal_cfg) -> None:
    broken = CalibrationObjective(
        site=objective.site,
        weather=objective.weather,
        cultivar=objective.cultivar,
        param_names=objective.param_names,
        observations=objective.observations.assign(year=1990),  # no weather that year
        weights=objective.weights,
        failure_cost=cal_cfg.failure_cost,
    )
    assert broken(_truth_vector(cal_cfg)) == cal_cfg.failure_cost


def test_observed_targets_days_after_planting() -> None:
    obs = pd.DataFrame(
        {
            "date_planting": pd.to_datetime(["2020-03-01"]),
            "date_tuber_init": pd.to_datetime(["2020-04-10"]),
            "date_maturity": pd.to_datetime(["2020-06-19"]),
            "yield_t_ha": [40.0],
            "biomass_t_ha": [10.0],
        }
    )
    t = observed_targets(obs)
    assert t.loc[0, "tuber_init_dap"] == 40
    assert t.loc[0, "maturity_dap"] == 110


def test_with_params_changes_only_named(cal_cfg) -> None:
    base = load_cultivar(ROOT / cal_cfg.start_cultivar)
    new = with_params(base, ["WP"], np.array([20.0]))
    assert new.params["WP"] == 20.0
    assert new.params["YldWC"] == base.params["YldWC"]
    assert "WP" not in base.params


def _sphere(x: np.ndarray) -> float:
    return float(np.sum((x - np.array([1.0, -2.0])) ** 2))


def test_run_de_finds_minimum_and_is_reproducible(cal_cfg) -> None:
    settings = cal_cfg.de.quick.model_copy(update={"popsize": 10, "maxiter": 60, "workers": 1})
    bounds = [(-5.0, 5.0), (-5.0, 5.0)]
    seen: list[int] = []
    a = run_de(
        _sphere, bounds, cal_cfg.de, settings, seed=1, on_generation=lambda g, x, c: seen.append(g)
    )
    b = run_de(_sphere, bounds, cal_cfg.de, settings, seed=1)
    np.testing.assert_allclose(a.x, [1.0, -2.0], atol=1e-2)
    np.testing.assert_array_equal(a.x, b.x)
    assert seen and seen == list(range(1, len(seen) + 1))


def test_recovery_errors() -> None:
    errs = recovery_errors({"a": 110.0, "b": 0.9}, {"a": 100.0, "b": 1.0})
    assert errs == pytest.approx({"a": 0.10, "b": 0.10})
