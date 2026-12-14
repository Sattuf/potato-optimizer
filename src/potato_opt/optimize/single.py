"""Task 6: does Differential Evolution beat the best of N random plans?

Both searches use the same ``PlanProblem`` (same evaluator, same constraints) and the
same number of plan evaluations, so the comparison is fair.

Usage::

    python -m potato_opt.optimize.single --quick   # 3 weather years, 100 evaluations each
    python -m potato_opt.optimize.single --full    # 20 weather years, 1000 evaluations each
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from datetime import UTC, datetime
from multiprocessing.pool import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pymoo.algorithms.soo.nonconvex.de import DE
from pymoo.algorithms.soo.nonconvex.pso import PSO
from pymoo.core.callback import Callback
from pymoo.operators.sampling.lhs import LHS
from pymoo.optimize import minimize
from pymoo.parallelization.starmap import StarmapParallelization

from potato_opt import __version__
from potato_opt.config import (
    DEParams,
    OptimizeConfig,
    load_cultivar,
    load_prices,
    load_yaml_model,
)
from potato_opt.data.site import load_site_data
from potato_opt.optimize.evaluate import AquaCropEvaluator
from potato_opt.optimize.problem import CONSTRAINT_NAMES, PlanProblem, decode


def best_feasible(F: np.ndarray, G: np.ndarray) -> int | None:
    """Index of the lowest ``F`` among rows with every ``G <= 0`` (``None`` if none)."""
    feasible = np.all(G <= 0, axis=1)
    if not feasible.any():
        return None
    idx = np.flatnonzero(feasible)
    return int(idx[np.argmin(F[idx, 0])])


def random_search(
    problem: PlanProblem, n: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate ``n`` plans drawn uniformly within the variable bounds."""
    rng = np.random.default_rng(seed)
    X = problem.xl + rng.random((n, problem.n_var)) * (problem.xu - problem.xl)
    out = problem.evaluate(X, return_as_dictionary=True)
    return X, np.asarray(out["F"]), np.asarray(out["G"])


class BestPerGeneration(Callback):  # type: ignore[misc]
    """Records the best feasible objective after each generation (convergence curve)."""

    def __init__(self) -> None:
        """Start with an empty history."""
        super().__init__()
        self.history: list[dict[str, float]] = []

    def notify(self, algorithm: Any) -> None:
        """Called by pymoo after every generation."""
        opt = algorithm.opt[0]
        self.history.append(
            {
                "n_eval": float(algorithm.evaluator.n_eval),
                "best_F": float(opt.F[0]),
                "best_CV": float(opt.CV[0]),
            }
        )


def run_pymoo_de(
    problem: PlanProblem, de: DEParams, pop_size: int, n_evals: int, seed: int
) -> tuple[Any, list[dict[str, float]]]:
    """Run pymoo's DE until ``n_evals`` plan evaluations; return result and convergence."""
    algorithm = DE(pop_size=pop_size, sampling=LHS(), variant=de.variant, CR=de.CR, F=de.F)
    callback = BestPerGeneration()
    res = minimize(
        problem, algorithm, ("n_eval", n_evals), seed=seed, callback=callback, verbose=False
    )
    return res, callback.history


def run_pymoo_pso(
    problem: PlanProblem, pop_size: int, n_evals: int, seed: int
) -> tuple[Any, list[dict[str, float]]]:
    """Run pymoo's PSO (its default adaptive settings, as in task 7) for ``n_evals``."""
    callback = BestPerGeneration()
    res = minimize(
        problem,
        PSO(pop_size=pop_size, sampling=LHS()),
        ("n_eval", n_evals),
        seed=seed,
        callback=callback,
        verbose=False,
    )
    return res, callback.history


def _config_hash(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[
        :16
    ]


def _plan_report(problem: PlanProblem, x: np.ndarray) -> dict[str, Any]:
    plan = decode(x, problem.plan_bounds)
    ev = problem.evaluator(plan)
    return {"plan": plan.model_dump(), "evaluation": asdict(ev)}


def run(config_path: str | Path, *, quick: bool) -> dict[str, Any]:
    """Run random search and DE on the same problem; save and return the comparison."""
    cfg = load_yaml_model(config_path, OptimizeConfig)
    settings = cfg.quick if quick else cfg.full
    site, weather = load_site_data(cfg.site, cfg.processed_dir)
    evaluator = AquaCropEvaluator(
        site=site,
        weather=weather,
        cultivar=load_cultivar(cfg.cultivar),
        years=settings.years.years(),
        prices=load_prices(cfg.prices),
    )
    out_dir = cfg.output_dir / ("quick" if quick else "full")
    out_dir.mkdir(parents=True, exist_ok=True)

    pool = Pool(settings.n_jobs) if settings.n_jobs > 1 else None
    runner = StarmapParallelization(pool.starmap) if pool else None
    extra = {"elementwise_runner": runner} if runner else {}
    problem = PlanProblem(evaluator, cfg.bounds, cfg.constraints, cfg.objective, **extra)
    try:
        # Random baseline (cached on disk: it does not depend on the optimizer).
        key = _config_hash(
            {"cfg": cfg.model_dump(), "settings": settings.model_dump(), "v": __version__}
        )
        cache = out_dir / f"random_{key}.parquet"
        t0 = time.perf_counter()
        if cache.exists():
            table = pd.read_parquet(cache)
            X_r = table.filter(like="x").to_numpy()
            F_r = table[["F"]].to_numpy()
            G_r = table[list(CONSTRAINT_NAMES)].to_numpy()
        else:
            X_r, F_r, G_r = random_search(problem, settings.n_random, cfg.seed)
            table = pd.DataFrame(X_r, columns=[f"x{i}" for i in range(X_r.shape[1])])
            table["F"] = F_r[:, 0]
            table[list(CONSTRAINT_NAMES)] = G_r
            table.to_parquet(cache, index=False)
        t_random = time.perf_counter() - t0

        t0 = time.perf_counter()
        res, history = run_pymoo_de(problem, cfg.de, settings.pop_size, settings.n_evals, cfg.seed)
        t_de = time.perf_counter() - t0
        pd.DataFrame(history).to_csv(out_dir / "de_convergence.csv", index=False)

        i_best = best_feasible(F_r, G_r)
        random_best = None if i_best is None else -float(F_r[i_best, 0])
        de_feasible = res.X is not None and bool(np.all(np.atleast_1d(res.G) <= 0))
        de_best = -float(np.atleast_1d(res.F)[0]) if de_feasible else None
        report: dict[str, Any] = {
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "potato_opt_version": __version__,
            "mode": "quick" if quick else "full",
            "config": json.loads(cfg.model_dump_json()),
            "settings": settings.model_dump(),
            "objective": cfg.objective,
            "random": {
                "n_evals": len(F_r),
                "n_feasible": int(np.all(G_r <= 0, axis=1).sum()),
                "best_objective": random_best,
                "best": None if i_best is None else _plan_report(problem, X_r[i_best]),
                "elapsed_s": round(t_random, 1),
            },
            "de": {
                "n_evals": int(res.algorithm.evaluator.n_eval),
                "best_objective": de_best,
                "best": _plan_report(problem, res.X) if de_feasible else None,
                "elapsed_s": round(t_de, 1),
            },
        }
        report["success"] = de_best is not None and (random_best is None or de_best > random_best)
        if de_best is not None and random_best is not None:
            report["improvement_abs"] = de_best - random_best
            report["improvement_pct"] = 100 * (de_best - random_best) / abs(random_best)
        (out_dir / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    finally:
        if pool:
            pool.close()
            pool.join()


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m potato_opt.optimize.single``."""
    parser = argparse.ArgumentParser(description="DE vs random search on the plan problem.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/optimize.yaml"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="small local run (default)")
    mode.add_argument("--full", action="store_true", help="full run (cloud)")
    args = parser.parse_args(argv)
    r = run(args.config, quick=not args.full)
    summary = {
        "random_best": r["random"]["best_objective"],
        "de_best": r["de"]["best_objective"],
        "improvement_pct": r.get("improvement_pct"),
        "success": r["success"],
    }
    print(json.dumps(summary, indent=2))
    return 0 if r["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
