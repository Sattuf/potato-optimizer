"""Task 8: NSGA-II front extraction and knee point (analytic evaluator, no AquaCrop)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from potato_opt.config import OptimizeConfig, ParetoConfig, load_yaml_model
from potato_opt.optimize.evaluate import Evaluation
from potato_opt.optimize.pareto import (
    ProfitWaterProblem,
    feasible_front,
    front_table,
    knee_point,
    plot_front,
    run_nsga2,
)
from potato_opt.sim.models import Plan

ROOT = Path(__file__).resolve().parents[1]


class WaterProfit:
    """More water -> more profit with diminishing returns: a genuine trade-off."""

    def __call__(self, plan: Plan) -> Evaluation:
        water = 4.0 * float(np.mean(plan.smt_pct)) + 100.0
        profit = 12000.0 * (1 - np.exp(-water / 200.0)) - 0.01 * (plan.planting_doy - 60) ** 2
        return Evaluation(profit, profit, 40.0, water, 1000.0, plan.n_total_kg_ha, (profit,))


def test_nsga2_finds_wide_front(tmp_path) -> None:
    cfg = load_yaml_model(ROOT / "configs/experiments/pareto.yaml", ParetoConfig)
    base = load_yaml_model(ROOT / cfg.base_config, OptimizeConfig)
    problem = ProfitWaterProblem(
        WaterProfit(), base.bounds, base.constraints, list(cfg.keep_constraints)
    )
    res, archive = run_nsga2(problem, pop_size=40, n_evals=1200, seed=1)
    x_all, f_all, g_all = archive.arrays()
    assert len(x_all) == res.algorithm.evaluator.n_eval  # every evaluation archived
    table = feasible_front(problem, x_all, f_all, g_all)
    assert len(table) >= len(front_table(problem, res.X, res.F))
    assert len(table) >= cfg.min_front_size
    # Along the front, more water must buy more profit (otherwise a point is dominated).
    assert table["mean_water_mm"].is_monotonic_increasing
    assert table["mean_profit"].is_monotonic_increasing
    plot_front(table, tmp_path / "front.png", "USD")
    assert (tmp_path / "front.png").stat().st_size > 0


def test_knee_point_on_known_curve() -> None:
    w = np.linspace(0, 1, 11)
    p = np.where(w <= 0.3, w / 0.3, 1.0)  # sharp bend at w = 0.3
    table = pd.DataFrame({"mean_water_mm": w, "mean_profit": p})
    assert table.loc[knee_point(table), "mean_water_mm"] == pytest.approx(0.3)
