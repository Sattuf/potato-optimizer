import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from potato_opt.config import NitrogenConfig, load_cultivar
from potato_opt.sim.models import NDose, Plan
from potato_opt.sim.nitrogen import effective_nitrogen, n_yield_factor, timing_efficiency


@pytest.fixture
def ncfg(root: Path) -> NitrogenConfig:
    return load_cultivar(root / "configs/cultivars/potato_local.yaml").nitrogen


def test_factor_without_fertiliser_uses_soil_supply(ncfg: NitrogenConfig) -> None:
    n_eff = effective_nitrogen([], ncfg, season_days=120)
    assert n_eff == ncfg.soil_supply_kg_ha
    expected = 1 - math.exp(-ncfg.response_rate_per_kg * ncfg.soil_supply_kg_ha)
    assert n_yield_factor(n_eff, ncfg) == pytest.approx(expected)


def test_factor_increasing_and_bounded(ncfg: NitrogenConfig) -> None:
    values = [n_yield_factor(n, ncfg) for n in (0, 50, 100, 200, 400, 1000)]
    assert values == sorted(values)
    assert all(0 <= v <= 1 for v in values)


def test_timing_matters(ncfg: NitrogenConfig) -> None:
    best_dap = max(ncfg.timing_efficiency, key=lambda t: t.efficiency).until_dap
    worst_dap = min(ncfg.timing_efficiency, key=lambda t: t.efficiency).until_dap
    good = effective_nitrogen([NDose(amount_kg_ha=100, dap=best_dap)], ncfg, 200)
    bad = effective_nitrogen([NDose(amount_kg_ha=100, dap=worst_dap)], ncfg, 200)
    assert good > bad
    assert timing_efficiency(10_000, ncfg) == 0.0


def test_dose_after_harvest_ignored(ncfg: NitrogenConfig) -> None:
    n_eff = effective_nitrogen([NDose(amount_kg_ha=100, dap=150)], ncfg, season_days=100)
    assert n_eff == ncfg.soil_supply_kg_ha


def test_unsorted_timing_rejected() -> None:
    with pytest.raises(ValidationError):
        NitrogenConfig(
            placeholder=True,
            soil_supply_kg_ha=1,
            response_rate_per_kg=0.1,
            timing_efficiency=[
                {"until_dap": 50, "efficiency": 1},
                {"until_dap": 10, "efficiency": 1},
            ],
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"planting_doy": 0},
        {"planting_doy": 366},
        {"smt_pct": (50, 50, 50, 101)},
        {"plant_density_per_ha": 0},
    ],
)
def test_plan_validation(kwargs: dict) -> None:
    base = {"planting_doy": 60, "plant_density_per_ha": 40_000, "smt_pct": (50, 50, 50, 50)}
    base.update(kwargs)
    with pytest.raises(ValidationError):
        Plan(**base)


def test_negative_dose_rejected() -> None:
    with pytest.raises(ValidationError):
        NDose(amount_kg_ha=-1, dap=10)
