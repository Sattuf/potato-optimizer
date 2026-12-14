"""Task 7: fairness of the comparison harness and correctness of the statistics."""

from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from potato_opt.config import CompareConfig, OptimizeConfig, load_yaml_model
from potato_opt.optimize.analyze import (
    convergence_curves,
    final_values,
    holm,
    markdown_table,
    plot_convergence,
    summarize,
)
from potato_opt.optimize.compare import BudgetedObjective, one_run, parse_runs
from potato_opt.optimize.evaluate import Evaluation
from potato_opt.sim.models import Plan

ROOT = Path(__file__).resolve().parents[1]
BUDGET = 45


class Analytic:
    """Cheap evaluator: smooth profit landscape with a known optimum."""

    def __call__(self, plan: Plan) -> Evaluation:
        v = np.array([plan.planting_doy, plan.plant_density_per_ha / 1000, *plan.smt_pct])
        target = np.array([65, 45, 55, 55, 55, 55])
        profit = 5000.0 - float(np.sum((v - target) ** 2))
        return Evaluation(profit, profit, 40.0, 300.0, 1000.0, plan.n_total_kg_ha, (profit,))


@pytest.fixture(scope="module")
def cfgs() -> tuple[CompareConfig, OptimizeConfig]:
    cfg = load_yaml_model(ROOT / "configs/experiments/compare.yaml", CompareConfig)
    base = load_yaml_model(ROOT / cfg.base_config, OptimizeConfig)
    return cfg, base


@pytest.mark.parametrize("algorithm", ["GA", "DE", "PSO", "CMAES", "BO"])
def test_every_algorithm_uses_exactly_the_budget(cfgs, algorithm) -> None:
    cfg, base = cfgs
    df = one_run(cfg, base, Analytic(), BUDGET, algorithm, run=0)
    assert len(df) == BUDGET
    assert list(df["n_eval"]) == list(range(1, BUDGET + 1))
    assert df["best_f"].is_monotonic_decreasing


@pytest.mark.parametrize("algorithm", ["DE", "BO"])
def test_same_seed_same_trace(cfgs, algorithm) -> None:
    cfg, base = cfgs
    a = one_run(cfg, base, Analytic(), BUDGET, algorithm, run=3)
    b = one_run(cfg, base, Analytic(), BUDGET, algorithm, run=3)
    pd.testing.assert_series_equal(a["f"], b["f"])


def test_penalty_applied_when_infeasible(cfgs) -> None:
    cfg, base = cfgs
    tight = base.constraints.model_copy(update={"max_total_n_kg_ha": 0.0})
    fn = BudgetedObjective(
        Analytic(), base.bounds, tight, base.objective, cfg.penalty_per_unit, budget=5
    )
    from potato_opt.optimize.problem import variable_bounds

    _, xu = variable_bounds(base.bounds)
    f = fn(xu)  # maximum N -> violates the cap
    assert fn.trace[0]["feasible"] == 0.0
    assert f > -fn.trace[0]["profit"]


def test_parse_runs() -> None:
    assert parse_runs("0-2", 30) == [0, 1, 2]
    assert parse_runs("7", 30) == [7]
    assert parse_runs(None, 3) == [0, 1, 2]


def test_holm_matches_hand_computation() -> None:
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03)  # 3 * 0.01
    assert adj["c"] == pytest.approx(0.06)  # 2 * 0.03
    assert adj["b"] == pytest.approx(0.06)  # max(0.06, 1 * 0.04)


def _synthetic_traces() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for algo, level in [("GA", 100.0), ("DE", 200.0), ("PSO", 150.0)]:
        for run in range(10):
            best = -(level + rng.normal(0, 5))
            for n in range(1, 4):
                f = best + (3 - n) * 10
                rows.append(
                    {
                        "algorithm": algo,
                        "run": run,
                        "n_eval": n,
                        "f": f,
                        "best_f": f,
                        "profit": -f,
                        "feasible": 1.0,
                        "best_feasible_profit": -f,
                    }
                )
    return pd.DataFrame(rows)


def test_summary_detects_clear_winner(tmp_path) -> None:
    traces = _synthetic_traces()
    assert final_values(traces).shape == (10, 3)
    result = summarize(traces)
    assert result["posthoc"]["best_algorithm"] == "DE"
    assert result["friedman"]["significant"]
    assert list(result["table"]) == ["DE", "PSO", "GA"]
    assert "| DE |" in markdown_table(result)
    curves = convergence_curves(traces)
    for _, c in curves.groupby("algorithm"):
        assert c.sort_values("n_eval")["median"].is_monotonic_increasing
    out = tmp_path / "conv.png"
    plot_convergence(convergence_curves(traces), out)
    assert out.stat().st_size > 0


def test_best_feasible_profit_carries_forward(cfgs) -> None:
    from potato_opt.optimize.compare import trace_frame

    class Fake:
        trace: ClassVar[list[dict[str, float]]] = [
            {"n_eval": 1, "f": -5.0, "profit": 5.0, "feasible": 1.0},
            {"n_eval": 2, "f": 100.0, "profit": 9.0, "feasible": 0.0},  # infeasible
            {"n_eval": 3, "f": -7.0, "profit": 7.0, "feasible": 1.0},
            {"n_eval": 4, "f": 100.0, "profit": 9.0, "feasible": 0.0},  # infeasible
        ]

    df = trace_frame(Fake(), "DE", 0)
    assert list(df["best_feasible_profit"]) == [5.0, 5.0, 7.0, 7.0]
    summary = summarize(df)
    assert summary["table"]["DE"]["runs_with_feasible"] == 1.0
    assert summary["table"]["DE"]["best_feasible_profit_mean"] == 7.0
