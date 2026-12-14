"""Task 8: profit vs irrigation water with NSGA-II (pymoo).

Instead of one "best" plan, NSGA-II returns the Pareto front: plans where you cannot
earn more without using more water. The farmer (or water authority) then picks a point.

Usage::

    python -m potato_opt.optimize.pareto --quick
    python -m potato_opt.optimize.pareto --full
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from multiprocessing.pool import Pool
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.callback import Callback
from pymoo.core.problem import ElementwiseProblem
from pymoo.operators.sampling.lhs import LHS
from pymoo.optimize import minimize
from pymoo.parallelization.starmap import StarmapParallelization
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from potato_opt import __version__
from potato_opt.config import (
    FarmConstraints,
    OptimizeConfig,
    ParetoConfig,
    PlanBounds,
    load_cultivar,
    load_prices,
    load_yaml_model,
)
from potato_opt.data.site import load_site_data
from potato_opt.optimize.evaluate import AquaCropEvaluator, Evaluator
from potato_opt.optimize.problem import (
    CONSTRAINT_NAMES,
    FAILED_CONSTRAINT,
    FAILED_OBJECTIVE,
    constraint_values,
    decode,
    variable_bounds,
)
from potato_opt.sim.aquacrop_sim import SimulationError

SERIES_COLOR = "#257de0"  # categorical slot 1 of the validated reference palette
TEXT_PRIMARY = "#1f1f1f"
TEXT_SECONDARY = "#6b6b6b"
GRID = "#e6e6e6"


class ProfitWaterProblem(ElementwiseProblem):  # type: ignore[misc]
    """Minimize ``[-mean_profit, mean_water]`` subject to the kept farm constraints."""

    def __init__(
        self,
        evaluator: Evaluator,
        bounds: PlanBounds,
        limits: FarmConstraints,
        keep: list[str],
        **kwargs: Any,
    ) -> None:
        """Two objectives; one inequality constraint per kept limit."""
        xl, xu = variable_bounds(bounds)
        self.keep_idx = [CONSTRAINT_NAMES.index(k) for k in keep]
        super().__init__(
            n_var=len(xl), n_obj=2, n_ieq_constr=len(self.keep_idx), xl=xl, xu=xu, **kwargs
        )
        self.evaluator = evaluator
        self.plan_bounds = bounds
        self.limits = limits

    def _evaluate(self, x: np.ndarray, out: dict[str, Any], *args: Any, **kwargs: Any) -> None:
        try:
            ev = self.evaluator(decode(x, self.plan_bounds))
        except SimulationError:
            out["F"] = [FAILED_OBJECTIVE, FAILED_OBJECTIVE]
            out["G"] = [FAILED_CONSTRAINT] * len(self.keep_idx)
            return
        out["F"] = [-ev.mean_profit, ev.mean_water]
        out["G"] = constraint_values(ev, self.limits)[self.keep_idx]


class Archive(Callback):  # type: ignore[misc]
    """External archive: keeps every plan NSGA-II evaluated, not only the final population.

    The final population holds at most ``pop_size`` plans. Non-dominated plans that were
    pushed out along the way are still valid trade-offs, so the front is taken from all
    evaluations. Seasonal water comes in irrigation-event steps, so many plans tie on
    water; the archive keeps the best one of each step.
    """

    def __init__(self) -> None:
        """Start empty."""
        super().__init__()
        self.X: list[np.ndarray] = []
        self.F: list[np.ndarray] = []
        self.G: list[np.ndarray] = []

    def notify(self, algorithm: Any) -> None:
        """Store the plans evaluated in this generation."""
        batch = algorithm.pop if algorithm.n_gen == 1 or algorithm.off is None else algorithm.off
        self.X.append(batch.get("X"))
        self.F.append(batch.get("F"))
        g = batch.get("G")
        self.G.append(g if g is not None and g.size else np.zeros((len(batch), 0)))

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """All archived ``(X, F, G)`` stacked."""
        return np.vstack(self.X), np.vstack(self.F), np.vstack(self.G)


def run_nsga2(
    problem: ProfitWaterProblem, pop_size: int, n_evals: int, seed: int
) -> tuple[Any, Archive]:
    """Run NSGA-II with Latin-hypercube initial sampling; return the result and the archive."""
    algorithm = NSGA2(pop_size=pop_size, sampling=LHS(), eliminate_duplicates=True)
    archive = Archive()
    res = minimize(
        problem, algorithm, ("n_eval", n_evals), seed=seed, callback=archive, verbose=False
    )
    return res, archive


def feasible_front(
    problem: ProfitWaterProblem, X: np.ndarray, F: np.ndarray, G: np.ndarray
) -> pd.DataFrame:
    """Front table built from feasible archived plans only."""
    ok = np.all(G <= 0, axis=1) & np.all(F < FAILED_OBJECTIVE, axis=1)
    return front_table(problem, X[ok], F[ok])


def front_table(problem: ProfitWaterProblem, X: np.ndarray, F: np.ndarray) -> pd.DataFrame:
    """Unique non-dominated plans, sorted by water, with their decoded decisions."""
    front = NonDominatedSorting().do(F, only_non_dominated_front=True)
    rows = []
    for i in front:
        plan = decode(X[i], problem.plan_bounds)
        row: dict[str, Any] = {"mean_profit": -float(F[i, 0]), "mean_water_mm": float(F[i, 1])}
        row.update({k: v for k, v in plan.model_dump().items() if k != "n_doses"})
        row["n_doses"] = json.dumps([d.model_dump() for d in plan.n_doses])
        row["n_total_kg_ha"] = plan.n_total_kg_ha
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("mean_water_mm")
    return table.drop_duplicates(subset=["mean_profit", "mean_water_mm"]).reset_index(drop=True)


def knee_point(table: pd.DataFrame) -> int:
    """Index of the plan farthest from the line joining the front's two ends (normalized)."""
    w = table["mean_water_mm"].to_numpy()
    p = table["mean_profit"].to_numpy()
    if len(table) < 3:
        return 0
    wn = (w - w.min()) / (np.ptp(w) or 1.0)
    pn = (p - p.min()) / (np.ptp(p) or 1.0)
    a = np.array([wn[0], pn[0]])
    b = np.array([wn[-1], pn[-1]])
    d = b - a
    dist = np.abs(d[0] * (pn - a[1]) - d[1] * (wn - a[0])) / (np.hypot(*d) or 1.0)
    return int(np.argmax(dist))


def plot_front(table: pd.DataFrame, path: Path, currency: str) -> None:
    """Scatter of the Pareto front, knee point labelled."""
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    # Markers only: the front is a set of separate plans. A line would suggest plans in
    # the gaps (water comes in irrigation-event steps, so some water levels have none).
    ax.scatter(
        table["mean_water_mm"],
        table["mean_profit"],
        s=40,
        color=SERIES_COLOR,
        edgecolors="white",
        linewidths=2,
        zorder=3,
    )
    k = knee_point(table)
    kx = float(table["mean_water_mm"].to_numpy()[k])
    ky = float(table["mean_profit"].to_numpy()[k])
    ax.annotate(
        f"knee: {ky:,.0f} {currency}/ha at {kx:,.0f} mm",
        (kx, ky),
        xytext=(12, -24),
        textcoords="offset points",
        color=TEXT_PRIMARY,
        fontsize=9,
        arrowprops={"arrowstyle": "-", "color": TEXT_SECONDARY, "linewidth": 1},
    )
    ax.set_xlabel("Mean seasonal irrigation (mm)", color=TEXT_SECONDARY)
    ax.set_ylabel(f"Mean profit ({currency}/ha)", color=TEXT_SECONDARY)
    ax.set_title(
        f"Pareto front: profit vs water ({len(table)} plans)",
        color=TEXT_PRIMARY,
        loc="left",
        fontsize=11,
    )
    ax.grid(color=GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _g(pop: Any) -> np.ndarray:
    g = pop.get("G")
    return g if g is not None and g.size else np.zeros((len(pop), 0))


def run(config_path: str | Path, *, quick: bool) -> dict[str, Any]:
    """Run NSGA-II, save the front (table, figure) and a report with its settings."""
    cfg = load_yaml_model(config_path, ParetoConfig)
    base = load_yaml_model(cfg.base_config, OptimizeConfig)
    settings = cfg.quick if quick else cfg.full
    site, weather = load_site_data(base.site, base.processed_dir)
    prices = load_prices(base.prices)
    evaluator = AquaCropEvaluator(
        site=site,
        weather=weather,
        cultivar=load_cultivar(base.cultivar),
        years=settings.years.years(),
        prices=prices,
    )
    out_dir = cfg.output_dir / ("quick" if quick else "full")
    out_dir.mkdir(parents=True, exist_ok=True)
    pool = Pool(settings.n_jobs) if settings.n_jobs > 1 else None
    extra = {"elementwise_runner": StarmapParallelization(pool.starmap)} if pool else {}
    try:
        problem = ProfitWaterProblem(
            evaluator, base.bounds, base.constraints, list(cfg.keep_constraints), **extra
        )
        start = time.perf_counter()
        res, archive = run_nsga2(problem, settings.pop_size, settings.n_evals, cfg.seed)
        elapsed = time.perf_counter() - start
    finally:
        if pool:
            pool.close()
            pool.join()
    X_all, F_all, G_all = archive.arrays()
    table = feasible_front(problem, X_all, F_all, G_all)
    final_pop_front = len(feasible_front(problem, res.pop.get("X"), res.pop.get("F"), _g(res.pop)))
    table.to_csv(out_dir / "pareto_front.csv", index=False)
    plot_front(table, out_dir / "pareto_front.png", prices.currency)
    k = knee_point(table)
    report = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "potato_opt_version": __version__,
        "mode": "quick" if quick else "full",
        "config": json.loads(cfg.model_dump_json()),
        "settings": settings.model_dump(),
        "n_evals": int(res.algorithm.evaluator.n_eval),
        "front_size": len(table),
        "final_population_front_size": final_pop_front,
        "archived_evaluations": len(X_all),
        "success": len(table) >= cfg.min_front_size,
        "profit_range": [float(table["mean_profit"].min()), float(table["mean_profit"].max())],
        "water_range_mm": [
            float(table["mean_water_mm"].min()),
            float(table["mean_water_mm"].max()),
        ],
        "knee": table.loc[k].to_dict(),
        "elapsed_s": round(elapsed, 1),
    }
    (out_dir / "result.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m potato_opt.optimize.pareto``."""
    parser = argparse.ArgumentParser(description="NSGA-II profit vs water.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/pareto.yaml"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--full", action="store_true")
    args = parser.parse_args(argv)
    r = run(args.config, quick=not args.full)
    print(
        json.dumps(
            {k: r[k] for k in ("front_size", "profit_range", "water_range_mm", "success")}, indent=2
        )
    )
    return 0 if r["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
