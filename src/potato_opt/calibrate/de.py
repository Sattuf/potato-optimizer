"""Calibrate cultivar parameters with Differential Evolution (scipy) on twin observations.

Usage::

    python -m potato_opt.calibrate.de --quick   # 10 fields, tiny population (local)
    python -m potato_opt.calibrate.de --full    # 50 fields (GitHub Actions, ~2-3 h)

The hidden truth is read *only after* optimization, to report the recovery error.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeResult, differential_evolution

from potato_opt import __version__
from potato_opt.calibrate.objective import CalibrationObjective
from potato_opt.config import (
    CalibrationConfig,
    DEConfig,
    DESettings,
    TwinConfig,
    load_cultivar,
    load_yaml_model,
)
from potato_opt.data.schemas import FieldObservationSchema
from potato_opt.data.site import load_site_data

Objective = Callable[[np.ndarray], float]


def run_de(
    objective: Objective,
    bounds: list[tuple[float, float]],
    de: DEConfig,
    settings: DESettings,
    seed: int,
    on_generation: Callable[[int, np.ndarray, float], None] | None = None,
) -> OptimizeResult:
    """Run scipy's Differential Evolution with our settings.

    * ``polish=False``: the cost is a step function of the parameters (dates are whole
      days), so the gradient-based polishing step would be meaningless.
    * ``updating="deferred"`` when several worker processes evaluate a generation in
      parallel; results stay reproducible for a fixed seed and worker count.
    """
    generation = 0

    def callback(intermediate_result: OptimizeResult) -> None:
        nonlocal generation
        generation += 1
        if on_generation is not None:
            on_generation(
                generation, np.asarray(intermediate_result.x), float(intermediate_result.fun)
            )

    parallel = settings.workers > 1
    return differential_evolution(
        objective,
        bounds,
        strategy=de.strategy,
        maxiter=settings.maxiter,
        popsize=settings.popsize,
        tol=settings.tol,
        mutation=de.mutation,
        recombination=de.recombination,
        seed=seed,
        polish=False,
        init="latinhypercube",
        updating="deferred" if parallel else "immediate",
        workers=settings.workers if parallel else 1,
        callback=callback,
    )


def recovery_errors(estimates: dict[str, float], truth: dict[str, float]) -> dict[str, float]:
    """Relative error ``|estimate - truth| / |truth|`` per parameter."""
    return {k: abs(estimates[k] - truth[k]) / abs(truth[k]) for k in estimates}


def run(config_path: str | Path, *, quick: bool) -> dict[str, Any]:
    """Run the calibration experiment and save its results next to its configuration."""
    cfg = load_yaml_model(config_path, CalibrationConfig)
    twin = load_yaml_model(cfg.twin_config, TwinConfig)
    settings = cfg.de.quick if quick else cfg.de.full
    site, weather = load_site_data(twin.site, twin.processed_dir)
    obs_path = twin.output_dir / f"{twin.name}_observed.parquet"
    observations = FieldObservationSchema.validate(pd.read_parquet(obs_path)).head(
        settings.n_fields
    )
    names = list(cfg.params)
    objective = CalibrationObjective(
        site=site,
        weather=weather,
        cultivar=load_cultivar(cfg.start_cultivar),
        param_names=names,
        observations=observations,
        weights=cfg.weights,
        failure_cost=cfg.failure_cost,
    )
    bounds = [(r.low, r.high) for r in cfg.params.values()]

    out_dir = cfg.output_dir / ("quick" if quick else "full")
    out_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []

    def checkpoint(gen: int, x: np.ndarray, cost: float) -> None:
        history.append(
            {"generation": gen, "cost": cost, **dict(zip(names, map(float, x), strict=True))}
        )
        pd.DataFrame(history).to_csv(out_dir / "convergence.csv", index=False)
        print(f"generation {gen}: best cost {cost:.5f}", flush=True)

    start = time.perf_counter()
    result = run_de(objective, bounds, cfg.de, settings, cfg.seed, checkpoint)
    elapsed = time.perf_counter() - start

    estimates = dict(zip(names, map(float, result.x), strict=True))
    truth_cultivar = load_cultivar(twin.truth_cultivar)
    truth = {k: truth_cultivar.params[k] for k in names}
    errors = recovery_errors(estimates, truth)
    report: dict[str, Any] = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "potato_opt_version": __version__,
        "mode": "quick" if quick else "full",
        "config": json.loads(cfg.model_dump_json()),
        "settings": settings.model_dump(),
        "n_fields": len(observations),
        "estimates": estimates,
        "truth": truth,
        "relative_error": errors,
        "max_relative_error": max(errors.values()),
        "success": all(e < cfg.success_rel_error for e in errors.values()),
        "best_cost": float(result.fun),
        "cost_terms_at_estimate": objective.cost_terms(result.x),
        "cost_at_truth": objective(np.array([truth[k] for k in names])),
        "nfev": int(result.nfev),
        "generations": int(result.nit),
        "elapsed_s": round(elapsed, 1),
        "scipy_message": str(result.message),
    }
    (out_dir / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m potato_opt.calibrate.de``."""
    parser = argparse.ArgumentParser(description="Calibrate the twin cultivar with DE.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/calibration.yaml"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="small local run (default)")
    mode.add_argument("--full", action="store_true", help="full run (cloud)")
    args = parser.parse_args(argv)
    report = run(args.config, quick=not args.full)
    print(
        json.dumps(
            {k: report[k] for k in ("estimates", "truth", "relative_error", "success")}, indent=2
        )
    )
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
