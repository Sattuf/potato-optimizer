"""Task 7: GA vs DE vs PSO vs CMA-ES vs Bayesian optimization, equal budget, paired seeds.

Fairness rules:
* Every algorithm minimizes the same penalized objective in the same box.
* Every algorithm gets exactly ``budget`` plan evaluations (extra calls are refused).
* Run ``r`` of every algorithm uses seed ``base_seed + r`` (paired design for Friedman).

Usage::

    python -m potato_opt.optimize.compare --quick
    python -m potato_opt.optimize.compare --full --algorithms DE --runs 0-9   # one CI matrix cell
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from pymoo.algorithms.soo.nonconvex.cmaes import CMAES
from pymoo.algorithms.soo.nonconvex.de import DE
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.algorithms.soo.nonconvex.pso import PSO
from pymoo.core.problem import ElementwiseProblem
from pymoo.operators.sampling.lhs import LHS
from pymoo.optimize import minimize

from potato_opt.config import (
    CompareConfig,
    CompareRunSettings,
    FarmConstraints,
    OptimizeConfig,
    PlanBounds,
    load_cultivar,
    load_prices,
    load_yaml_model,
)
from potato_opt.data.site import load_site_data
from potato_opt.optimize.evaluate import AquaCropEvaluator, Evaluator
from potato_opt.optimize.problem import constraint_values, decode, objective_value, variable_bounds
from potato_opt.sim.aquacrop_sim import SimulationError

FAILED_PENALIZED = 1e12


class BudgetExhaustedError(RuntimeError):
    """Raised when an algorithm asks for more evaluations than its budget."""


@dataclass
class BudgetedObjective:
    """Penalized objective with a hard evaluation budget.

    It counts evaluations, refuses calls past the budget and records every evaluation
    (the trace becomes the convergence curve).
    """

    evaluator: Evaluator
    bounds: PlanBounds
    limits: FarmConstraints
    objective: str
    penalty_per_unit: float
    budget: int
    trace: list[dict[str, float]] = field(default_factory=list)

    def __call__(self, x: np.ndarray) -> float:
        """Penalized value of decision vector ``x`` (lower is better)."""
        if len(self.trace) >= self.budget:
            raise BudgetExhaustedError
        try:
            ev = self.evaluator(decode(np.asarray(x, dtype=float), self.bounds))
        except SimulationError:
            self.trace.append(
                {
                    "n_eval": len(self.trace) + 1,
                    "f": FAILED_PENALIZED,
                    "profit": np.nan,
                    "feasible": 0.0,
                }
            )
            return FAILED_PENALIZED
        g = constraint_values(ev, self.limits)
        scale = np.array(
            [
                self.limits.max_mean_irrigation_mm,
                self.limits.max_mean_cost_per_ha,
                max(self.limits.max_total_n_kg_ha, 1.0),
            ]
        )
        violation = float(np.sum(np.maximum(g, 0.0) / scale))
        profit = objective_value(ev, self.objective)
        f = -profit + self.penalty_per_unit * violation
        self.trace.append(
            {
                "n_eval": len(self.trace) + 1,
                "f": f,
                "profit": profit,
                "feasible": float(violation == 0.0),
            }
        )
        return f


class _PenalizedProblem(ElementwiseProblem):  # type: ignore[misc]
    def __init__(self, fn: BudgetedObjective, xl: np.ndarray, xu: np.ndarray) -> None:
        super().__init__(n_var=len(xl), n_obj=1, xl=xl, xu=xu)
        self.fn = fn

    def _evaluate(self, x: np.ndarray, out: dict[str, Any], *args: Any, **kwargs: Any) -> None:
        out["F"] = [self.fn(x)]


def _run_pymoo(
    algorithm: Any, fn: BudgetedObjective, xl: np.ndarray, xu: np.ndarray, seed: int
) -> None:
    try:
        minimize(
            _PenalizedProblem(fn, xl, xu),
            algorithm,
            ("n_eval", fn.budget * 10),
            seed=seed,
            verbose=False,
        )
    except BudgetExhaustedError:
        return


def _run_bo(
    fn: BudgetedObjective, xl: np.ndarray, xu: np.ndarray, seed: int, n_startup: int
) -> None:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=n_startup, multivariate=True)
    study = optuna.create_study(direction="minimize", sampler=sampler)

    def objective(trial: optuna.Trial) -> float:
        x = np.array(
            [
                trial.suggest_float(f"x{i}", lo, hi)
                for i, (lo, hi) in enumerate(zip(xl, xu, strict=True))
            ]
        )
        return fn(x)

    study.optimize(objective, n_trials=fn.budget)


def run_algorithm(name: str, fn: BudgetedObjective, cfg: CompareConfig, seed: int) -> None:
    """Run one algorithm until its budget is spent."""
    xl, xu = variable_bounds(fn.bounds)
    if name == "GA":
        _run_pymoo(
            GA(pop_size=cfg.pop_size, sampling=LHS(), eliminate_duplicates=True), fn, xl, xu, seed
        )
    elif name == "DE":
        algo = DE(
            pop_size=cfg.pop_size, sampling=LHS(), variant=cfg.de.variant, CR=cfg.de.CR, F=cfg.de.F
        )
        _run_pymoo(algo, fn, xl, xu, seed)
    elif name == "PSO":
        _run_pymoo(PSO(pop_size=cfg.pop_size, sampling=LHS()), fn, xl, xu, seed)
    elif name == "CMAES":
        x0 = xl + np.random.default_rng(seed).random(len(xl)) * (xu - xl)
        algo = CMAES(x0=x0, sigma=cfg.cmaes["sigma"], normalize=True, restarts=0)
        _run_pymoo(algo, fn, xl, xu, seed)
    elif name == "BO":
        _run_bo(fn, xl, xu, seed, cfg.bo["n_startup_trials"])
    else:  # pragma: no cover - guarded by the config Literal
        msg = f"unknown algorithm {name}"
        raise ValueError(msg)


def trace_frame(fn: BudgetedObjective, algorithm: str, run: int) -> pd.DataFrame:
    """Trace with best-so-far columns (penalized value and best feasible profit)."""
    df = pd.DataFrame(fn.trace)
    df["best_f"] = df["f"].cummin()
    feasible_profit = df["profit"].where(df["feasible"] > 0)
    # cummax keeps NaN on rows whose own value is NaN; carry the best value forward.
    df["best_feasible_profit"] = feasible_profit.cummax().ffill()
    df.insert(0, "run", run)
    df.insert(0, "algorithm", algorithm)
    return df


def make_aquacrop_evaluator(base: OptimizeConfig, settings: CompareRunSettings) -> Evaluator:
    """AquaCrop evaluator over the comparison's weather years."""
    site, weather = load_site_data(base.site, base.processed_dir)
    return AquaCropEvaluator(
        site=site,
        weather=weather,
        cultivar=load_cultivar(base.cultivar),
        years=settings.years.years(),
        prices=load_prices(base.prices),
    )


def one_run(
    cfg: CompareConfig,
    base: OptimizeConfig,
    evaluator: Evaluator,
    budget: int,
    algorithm: str,
    run: int,
) -> pd.DataFrame:
    """One (algorithm, run) pair -> its full evaluation trace."""
    fn = BudgetedObjective(
        evaluator=evaluator,
        bounds=base.bounds,
        limits=base.constraints,
        objective=base.objective,
        penalty_per_unit=cfg.penalty_per_unit,
        budget=budget,
    )
    start = time.perf_counter()
    run_algorithm(algorithm, fn, cfg, cfg.base_seed + run)
    df = trace_frame(fn, algorithm, run)
    df["elapsed_s"] = time.perf_counter() - start
    return df


def _worker(args: tuple[Path, bool, str, int]) -> pd.DataFrame:
    config_path, quick, algorithm, run = args
    cfg = load_yaml_model(config_path, CompareConfig)
    base = load_yaml_model(cfg.base_config, OptimizeConfig)
    settings = cfg.quick if quick else cfg.full
    evaluator = make_aquacrop_evaluator(base, settings)
    return one_run(cfg, base, evaluator, settings.budget, algorithm, run)


def parse_runs(spec: str | None, total: int) -> list[int]:
    """``"0-9"`` -> [0..9]; ``"3"`` -> [3]; ``None`` -> all runs."""
    if spec is None:
        return list(range(total))
    if "-" in spec:
        lo, hi = (int(v) for v in spec.split("-"))
        return list(range(lo, hi + 1))
    return [int(spec)]


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m potato_opt.optimize.compare``."""
    parser = argparse.ArgumentParser(description="Compare optimization algorithms.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/compare.yaml"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--algorithms", help="comma-separated subset, default: all in config")
    parser.add_argument("--runs", help="run indices, e.g. 0-9")
    args = parser.parse_args(argv)
    quick = not args.full
    cfg = load_yaml_model(args.config, CompareConfig)
    settings = cfg.quick if quick else cfg.full
    algorithms = args.algorithms.split(",") if args.algorithms else list(cfg.algorithms)
    runs = parse_runs(args.runs, settings.runs)
    out_dir = cfg.output_dir / ("quick" if quick else "full") / "traces"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(args.config, quick, a, r) for a in algorithms for r in runs]
    todo = [j for j in jobs if not (out_dir / f"{j[2]}_run{j[3]:02d}.parquet").exists()]  # resume
    print(f"{len(jobs) - len(todo)} cached, {len(todo)} to run", flush=True)
    with Pool(settings.n_jobs) as pool:
        for df in pool.imap_unordered(_worker, todo):
            algo, run = str(df["algorithm"].iloc[0]), int(df["run"].iloc[0])
            df.to_parquet(out_dir / f"{algo}_run{run:02d}.parquet", index=False)
            print(
                f"{algo} run {run}: best profit {df['best_feasible_profit'].iloc[-1]:.1f}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
