"""Task 6: evaluation, problem encoding, and DE vs random search."""

from datetime import date
from pathlib import Path

import numpy as np
import pytest

from potato_opt.config import OptimizeConfig, load_cultivar, load_prices, load_yaml_model
from potato_opt.optimize.evaluate import (
    AquaCropEvaluator,
    Evaluation,
    season_cost,
    season_profit,
    summarize,
)
from potato_opt.optimize.problem import (
    FAILED_OBJECTIVE,
    PlanProblem,
    constraint_values,
    decode,
    variable_bounds,
)
from potato_opt.optimize.single import best_feasible, random_search, run_pymoo_de
from potato_opt.sim.aquacrop_sim import SimulationError
from potato_opt.sim.models import NDose, Plan, SimResult

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cfg() -> OptimizeConfig:
    return load_yaml_model(ROOT / "configs/experiments/optimize.yaml", OptimizeConfig)


@pytest.fixture(scope="module")
def prices(cfg):
    return load_prices(ROOT / cfg.prices)


def _result(yield_t_ha: float, irrigation_mm: float) -> SimResult:
    d = date(2020, 3, 1)
    return SimResult(
        year=2020,
        date_planting=d,
        date_emergence=d,
        date_tuber_init=d,
        date_harvest=d,
        yield_t_ha=yield_t_ha,
        yield_water_limited_t_ha=yield_t_ha,
        biomass_t_ha=1.0,
        n_yield_factor=1.0,
        irrigation_mm=irrigation_mm,
        n_kg_ha=0.0,
        n_effective_kg_ha=0.0,
    )


PLAN = Plan(
    planting_doy=60,
    plant_density_per_ha=40_000,
    smt_pct=(50, 50, 50, 50),
    n_doses=(NDose(amount_kg_ha=100, dap=30),),
)


def test_profit_arithmetic(prices) -> None:
    res = _result(yield_t_ha=40.0, irrigation_mm=400.0)
    water = 400 * 10 * prices.water_price_per_m3
    nitrogen = 100 * prices.n_price_per_kg
    seed = 40_000 * prices.seed_tuber_mass_g / 1e6 * prices.seed_price_per_t
    assert season_cost(PLAN, 400.0, prices) == pytest.approx(water + nitrogen + seed)
    assert season_profit(PLAN, res, prices) == pytest.approx(
        40 * prices.potato_price_per_t - (water + nitrogen + seed)
    )


def test_other_costs_are_added_once(prices) -> None:
    with_other = prices.model_copy(update={"other_costs_per_ha": 1234.0})
    res = _result(yield_t_ha=40.0, irrigation_mm=400.0)
    assert season_cost(PLAN, 400.0, with_other) == pytest.approx(
        season_cost(PLAN, 400.0, prices) + 1234.0
    )
    assert season_profit(PLAN, res, with_other) == pytest.approx(
        season_profit(PLAN, res, prices) - 1234.0
    )


def test_cost_is_minimized_yield_maximized(prices) -> None:
    from potato_opt.optimize.problem import objective_value

    ev = summarize(PLAN, [_result(40.0, 400.0), _result(50.0, 400.0)], prices)
    assert objective_value(ev, "mean_cost") == pytest.approx(-ev.mean_cost)
    assert objective_value(ev, "mean_yield") == pytest.approx(45.0)
    assert ev.yields == (40.0, 50.0)
    assert ev.p10_yield == pytest.approx(41.0)


def test_yield_targets_add_two_constraints(cfg, prices) -> None:
    from potato_opt.config import YieldTargets
    from potato_opt.optimize.problem import target_values

    targets = YieldTargets(placeholder=True, min_mean_yield_t_ha=42.0, min_p10_yield_t_ha=45.0)
    ev = summarize(PLAN, [_result(40.0, 400.0), _result(50.0, 400.0)], prices)
    g = target_values(ev, targets)
    assert g[0] < 0  # mean 45 >= 42: met
    assert g[1] > 0  # P10 41 < 45: missed

    def fake(plan: Plan) -> Evaluation:
        return ev

    problem = PlanProblem(fake, cfg.bounds, cfg.constraints, "mean_cost", targets)
    assert problem.n_ieq_constr == 5
    out: dict = {}
    problem._evaluate(np.mean(variable_bounds(cfg.bounds), axis=0), out)
    assert out["F"][0] == pytest.approx(ev.mean_cost)
    assert len(out["G"]) == 5


def test_summarize_mean_and_p10(prices) -> None:
    results = [_result(y, 400.0) for y in (20, 30, 40, 50, 60)]
    ev = summarize(PLAN, results, prices)
    assert ev.mean_yield == pytest.approx(40.0)
    assert ev.p10_profit < ev.mean_profit
    assert len(ev.profits) == 5


def test_variable_bounds_and_decode(cfg) -> None:
    xl, xu = variable_bounds(cfg.bounds)
    assert len(xl) == 2 + 4 + 2 * cfg.bounds.n_splits
    assert np.all(xl < xu)
    x = (xl + xu) / 2
    x[-cfg.bounds.n_splits :] = [50.4, 10.6]  # daps out of order on purpose
    plan = decode(x, cfg.bounds)
    assert cfg.bounds.planting_doy.low <= plan.planting_doy <= cfg.bounds.planting_doy.high
    assert [d.dap for d in plan.n_doses] == [11, 50]


def test_decode_drops_zero_doses(cfg) -> None:
    xl, _ = variable_bounds(cfg.bounds)
    assert decode(xl, cfg.bounds).n_doses == ()


def test_constraints_sign(cfg) -> None:
    ev = Evaluation(
        mean_profit=1.0,
        p10_profit=0.0,
        mean_yield=1.0,
        mean_water=cfg.constraints.max_mean_irrigation_mm + 10,
        mean_cost=cfg.constraints.max_mean_cost_per_ha - 10,
        n_kg_ha=cfg.constraints.max_total_n_kg_ha,
        profits=(1.0,),
    )
    g = constraint_values(ev, cfg.constraints)
    assert g[0] > 0  # water quota violated
    assert g[1] < 0  # budget respected
    assert g[2] == 0  # N exactly at the cap is allowed


def test_aquacrop_evaluator_one_year(site_and_weather, cfg, prices) -> None:
    site, weather = site_and_weather
    ev = AquaCropEvaluator(site, weather, load_cultivar(ROOT / cfg.cultivar), [2015], prices)(PLAN)
    assert ev.mean_profit == ev.p10_profit == ev.profits[0]
    assert ev.mean_yield > 0


class AnalyticEvaluator:
    """Cheap stand-in for AquaCrop: profit peaks at known plan values."""

    def __call__(self, plan: Plan) -> Evaluation:
        target = np.array([65.0, 45_000.0, 55.0, 55.0, 55.0, 55.0])
        scale = np.array([25.0, 15_000.0, 40.0, 40.0, 40.0, 40.0])
        v = np.array([plan.planting_doy, plan.plant_density_per_ha, *plan.smt_pct])
        profit = (
            5000.0 - 1000.0 * float(np.sum(((v - target) / scale) ** 2)) + 3.0 * plan.n_total_kg_ha
        )
        return Evaluation(profit, profit, 40.0, 300.0, 1000.0, plan.n_total_kg_ha, (profit,))


class FailingEvaluator:
    def __call__(self, plan: Plan) -> Evaluation:
        raise SimulationError("boom")


def test_problem_handles_simulation_failure(cfg) -> None:
    problem = PlanProblem(FailingEvaluator(), cfg.bounds, cfg.constraints, cfg.objective)
    out = problem.evaluate(np.atleast_2d(problem.xl), return_as_dictionary=True)
    assert out["F"][0, 0] == FAILED_OBJECTIVE
    assert np.all(out["G"] > 0)


def test_de_beats_random_on_analytic_problem(cfg) -> None:
    problem = PlanProblem(AnalyticEvaluator(), cfg.bounds, cfg.constraints, cfg.objective)
    n = 300
    _, f_r, g_r = random_search(problem, n, seed=1)
    res, history = run_pymoo_de(problem, cfg.de, pop_size=20, n_evals=n, seed=1)
    random_best = -f_r[best_feasible(f_r, g_r), 0]
    assert -res.F[0] > random_best
    assert history[-1]["best_F"] <= history[0]["best_F"]


def test_n_cap_constraint_binds(cfg) -> None:
    limits = cfg.constraints.model_copy(update={"max_total_n_kg_ha": 50.0})
    problem = PlanProblem(AnalyticEvaluator(), cfg.bounds, limits, cfg.objective)
    res, _ = run_pymoo_de(problem, cfg.de, pop_size=20, n_evals=300, seed=2)
    plan = decode(res.X, cfg.bounds)
    assert plan.n_total_kg_ha <= 50.0 + 1e-6


def test_random_search_reproducible(cfg) -> None:
    problem = PlanProblem(AnalyticEvaluator(), cfg.bounds, cfg.constraints, cfg.objective)
    a = random_search(problem, 20, seed=5)[0]
    b = random_search(problem, 20, seed=5)[0]
    np.testing.assert_array_equal(a, b)


def test_first_stage_threshold_has_its_own_lower_bound(cfg) -> None:
    xl, xu = variable_bounds(cfg.bounds)
    smt_low = xl[2:6]
    assert smt_low[0] == cfg.bounds.smt1_pct.low == 20  # establishment: no dry-out kill zone
    assert (smt_low[1:] == cfg.bounds.smt_pct.low).all()
    plans = [decode(x, cfg.bounds) for x in np.random.default_rng(0).uniform(xl, xu, (50, len(xl)))]
    assert min(p.smt_pct[0] for p in plans) >= 20
