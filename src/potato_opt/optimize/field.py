"""Task 13: optimized spring plans for the owner's Aleppo field sites (AquaCrop directly).

Three steps, each its own command so the cloud can run the six optimizations in parallel::

    python -m potato_opt.optimize.field fetch  --quick|--full
    python -m potato_opt.optimize.field run    --site aleppo_west_atarib --price base --quick|--full
    python -m potato_opt.optimize.field report --quick|--full

``run`` optimizes one site at one potato price (``low`` / ``base`` / ``high`` from the price
file) and also evaluates the best plan planted on the owner's reference date. ``report``
collects every run, compares it with the benchmark file (yield ranges, FAO crop water
requirement) and writes ``summary.json`` + ``summary.md``.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from datetime import UTC, datetime
from multiprocessing.pool import Pool
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field
from pymoo.parallelization.starmap import StarmapParallelization

from potato_opt import __version__
from potato_opt.config import (
    DEParams,
    FarmConstraints,
    PlanBounds,
    SiteTemplate,
    StrictModel,
    YearSpan,
    load_cultivar,
    load_yaml_model,
)
from potato_opt.data.fetch import save_site_data
from potato_opt.data.site import load_processed
from potato_opt.field_data import (
    AleppoBenchmarks,
    LocalSite,
    ModelAssumptions,
    SyriaPrices,
    classify,
    other_costs_usd_ha,
    to_prices_config,
    to_site_config,
)
from potato_opt.optimize.evaluate import AquaCropEvaluator, Evaluation
from potato_opt.optimize.problem import PlanProblem, decode
from potato_opt.optimize.single import run_pymoo_de

PriceLevel = Literal["low", "base", "high"]
PRICE_LEVELS: tuple[PriceLevel, ...] = ("low", "base", "high")


class FieldRunSettings(StrictModel):
    """Size of one optimization (quick local or full cloud)."""

    years: YearSpan
    n_evals: int = Field(gt=0)
    pop_size: int = Field(gt=1)
    n_jobs: int = Field(ge=1)


class FieldStudyConfig(StrictModel):
    """``configs/experiments/aleppo.yaml``."""

    name: str
    seed: int
    sites: list[Path] = Field(min_length=1)
    processed_dir: Path
    cultivar: Path
    cultivar_label: str
    prices: Path
    benchmarks: Path
    assumptions: ModelAssumptions
    site_template: SiteTemplate
    reference_planting_doy: int = Field(ge=1, le=365)
    objective: Literal["mean_profit", "p10_profit"]
    bounds: PlanBounds
    constraints: FarmConstraints
    quick: FieldRunSettings
    full: FieldRunSettings
    de: DEParams
    price_curve_points: int = Field(ge=2)
    output_dir: Path

    def local_sites(self) -> dict[str, LocalSite]:
        """The owner's site files, by ``site_id``."""
        sites = [load_yaml_model(p, LocalSite) for p in self.sites]
        return {s.site_id: s for s in sites}


def potato_price(prices: SyriaPrices, level: PriceLevel) -> float:
    """USD/t of the price file at ``level``."""
    p = prices.potato_price
    return {"low": p.model_low_usd_t, "base": p.model_base_usd_t, "high": p.model_high_usd_t}[level]


def _out_dir(cfg: FieldStudyConfig, quick: bool) -> Path:
    return cfg.output_dir / ("quick" if quick else "full")


def fetch(cfg: FieldStudyConfig, *, quick: bool) -> list[Path]:
    """Download and validate weather + soil for every site (cached on disk)."""
    written: list[Path] = []
    for local in cfg.local_sites().values():
        site = to_site_config(local, cfg.site_template)
        paths = save_site_data(site, out_dir=cfg.processed_dir, quick=quick)
        written.extend(paths.values())
    return written


def _evaluation_report(ev: Evaluation) -> dict[str, Any]:
    out = asdict(ev)
    out.pop("profits")
    out["min_profit"] = min(ev.profits)
    return out


def run(cfg: FieldStudyConfig, site_id: str, level: PriceLevel, *, quick: bool) -> dict[str, Any]:
    """Optimize one site at one potato price; save and return the result."""
    settings = cfg.quick if quick else cfg.full
    local = cfg.local_sites()[site_id]
    site, weather = load_processed(to_site_config(local, cfg.site_template), cfg.processed_dir)
    syria = load_yaml_model(cfg.prices, SyriaPrices)
    prices = to_prices_config(syria, cfg.assumptions, potato_price(syria, level))
    evaluator = AquaCropEvaluator(
        site=site,
        weather=weather,
        cultivar=load_cultivar(cfg.cultivar),
        years=list(range(settings.years.first, settings.years.last + 1)),
        prices=prices,
    )
    pool = Pool(settings.n_jobs) if settings.n_jobs > 1 else None
    extra = {"elementwise_runner": StarmapParallelization(pool.starmap)} if pool else {}
    problem = PlanProblem(evaluator, cfg.bounds, cfg.constraints, cfg.objective, **extra)
    try:
        t0 = time.perf_counter()
        res, history = run_pymoo_de(problem, cfg.de, settings.pop_size, settings.n_evals, cfg.seed)
        elapsed = time.perf_counter() - t0
    finally:
        if pool:
            pool.close()
            pool.join()

    feasible = res.X is not None and bool(np.all(np.atleast_1d(res.G) <= 0))
    report: dict[str, Any] = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "potato_opt_version": __version__,
        "mode": "quick" if quick else "full",
        "site_id": site_id,
        "lat": local.lat,
        "lon": local.lon,
        "elevation_m_nasa_power": site.elevation_m,
        "elevation_m_site_file": local.elevation_m,
        "price_level": level,
        "prices": prices.model_dump(),
        "config": json.loads(cfg.model_dump_json()),
        "settings": settings.model_dump(),
        "n_evals": int(res.algorithm.evaluator.n_eval),
        "elapsed_s": round(elapsed, 1),
        "convergence": history,
        "feasible": feasible,
    }
    if feasible:
        plan = decode(res.X, cfg.bounds)
        reference = plan.model_copy(update={"planting_doy": cfg.reference_planting_doy})
        report["best"] = {
            "plan": plan.model_dump(),
            "evaluation": _evaluation_report(evaluator(plan)),
        }
        report["reference_date"] = {
            "plan": reference.model_dump(),
            "evaluation": _evaluation_report(evaluator(reference)),
        }
    out_dir = _out_dir(cfg, quick)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{site_id}_{level}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def benchmark_checks(ev: dict[str, Any], bench: AleppoBenchmarks) -> dict[str, Any]:
    """Where a plan's mean yield and seasonal ET fall in the owner's benchmark ranges."""
    good = bench.yield_t_ha.model_check.good_farm_range
    typical = bench.yield_t_ha.model_check.typical_farm_range
    water = bench.water.model_check_mm
    y = float(ev["mean_yield"])
    return {
        "yield_t_ha": y,
        "yield_vs_good_farms": classify(y, good[0], good[1]),
        "yield_vs_typical_farms": classify(y, typical[0], typical[1]),
        "yield_ratio_to_national_mean": y / bench.yield_t_ha.national_mean_2026,
        "et_mm": float(ev["mean_et"]),
        "et_vs_fao_requirement": classify(float(ev["mean_et"]), water[0], water[1]),
        "irrigation_mm": float(ev["mean_water"]),
    }


def price_curve(ev: dict[str, Any], prices_usd_t: list[float]) -> list[dict[str, float]]:
    """Mean profit of a fixed plan at other potato prices (costs do not depend on price)."""
    y, cost = float(ev["mean_yield"]), float(ev["mean_cost"])
    return [{"price_usd_t": p, "mean_profit": y * p - cost} for p in prices_usd_t]


def report(cfg: FieldStudyConfig, *, quick: bool) -> dict[str, Any]:
    """Collect every ``run`` result into ``summary.json`` and ``summary.md``."""
    out_dir = _out_dir(cfg, quick)
    bench = load_yaml_model(cfg.benchmarks, AleppoBenchmarks)
    syria = load_yaml_model(cfg.prices, SyriaPrices)
    pp = syria.potato_price
    curve_prices = [
        float(p)
        for p in np.linspace(pp.model_low_usd_t, pp.model_high_usd_t, cfg.price_curve_points)
    ]
    cost_lo, cost_hi = syria.production_cost.model_range_usd_ha
    other_base = other_costs_usd_ha(syria, cfg.assumptions)
    other_range = [
        other_costs_usd_ha(syria, cfg.assumptions, cost_lo),
        other_costs_usd_ha(syria, cfg.assumptions, cost_hi),
    ]
    rows: list[dict[str, Any]] = []
    for site_id in cfg.local_sites():
        for level in PRICE_LEVELS:
            path = out_dir / f"{site_id}_{level}.json"
            if not path.exists():
                continue
            r = json.loads(path.read_text(encoding="utf-8"))
            row: dict[str, Any] = {
                "site_id": site_id,
                "price_level": level,
                "price_usd_t": r["prices"]["potato_price_per_t"],
                "feasible": r["feasible"],
                "elapsed_s": r["elapsed_s"],
            }
            if r["feasible"]:
                best, ref = r["best"]["evaluation"], r["reference_date"]["evaluation"]
                row |= {
                    "plan": r["best"]["plan"],
                    "best": best,
                    "reference_date": ref,
                    "reference_profit_loss": best["mean_profit"] - ref["mean_profit"],
                    "checks": benchmark_checks(best, bench),
                    "price_curve": price_curve(best, curve_prices),
                    # Fixed costs shift profit one-for-one: profit at the owner's cost range.
                    "profit_at_cost_range": [
                        best["mean_profit"] - (o - other_base) for o in other_range
                    ],
                }
            rows.append(row)
    summary = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "mode": "quick" if quick else "full",
        "cultivar_label": cfg.cultivar_label,
        "exchange_rate_syp_per_usd": syria.exchange_rate.model_rate(),
        "seed_price_usd_t": syria.seed_price_usd_t(),
        "other_costs_usd_ha": {"base": other_base, "range": other_range},
        "benchmarks": {
            "good_farm_range": bench.yield_t_ha.model_check.good_farm_range,
            "typical_farm_range": bench.yield_t_ha.model_check.typical_farm_range,
            "national_mean_2026": bench.yield_t_ha.national_mean_2026,
            "fao_crop_water_requirement_mm": bench.water.model_check_mm,
        },
        "runs": rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "summary.md").write_text(_markdown(summary), encoding="utf-8")
    return summary


def _markdown(summary: dict[str, Any]) -> str:
    lines = [
        f"# Aleppo spring plans ({summary['mode']})",
        "",
        "| Site | Price $/t | Planting doy | Density /ha | Thresholds % TAW | N kg/ha | "
        "Yield t/ha | Irrigation mm | ET mm | Cost $/ha | Profit $/ha | P10 $/ha | "
        "Profit at 1 Feb $/ha |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in summary["runs"]:
        if not r["feasible"]:
            lines.append(f"| {r['site_id']} | {r['price_usd_t']:.0f} | no feasible plan |")
            continue
        p, b = r["plan"], r["best"]
        smt = "/".join(f"{v:.0f}" for v in p["smt_pct"])
        n = sum(d["amount_kg_ha"] for d in p["n_doses"])
        lines.append(
            f"| {r['site_id']} | {r['price_usd_t']:.0f} | {p['planting_doy']} | "
            f"{p['plant_density_per_ha']:.0f} | {smt} | {n:.0f} | {b['mean_yield']:.1f} | "
            f"{b['mean_water']:.0f} | {b['mean_et']:.0f} | {b['mean_cost']:.0f} | "
            f"{b['mean_profit']:.0f} | {b['p10_profit']:.0f} | "
            f"{r['reference_date']['mean_profit']:.0f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m potato_opt.optimize.field``."""
    parser = argparse.ArgumentParser(description="Task 13: Aleppo field-site plans.")
    parser.add_argument("command", choices=["fetch", "run", "report"])
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/aleppo.yaml"))
    parser.add_argument("--site", help="site_id (run only)")
    parser.add_argument("--price", choices=PRICE_LEVELS, default="base")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="small local run (default)")
    mode.add_argument("--full", action="store_true", help="full run (cloud)")
    args = parser.parse_args(argv)
    cfg = load_yaml_model(args.config, FieldStudyConfig)
    quick = not args.full
    if args.command == "fetch":
        for path in fetch(cfg, quick=quick):
            print(path)
        return 0
    if args.command == "run":
        if args.site is None:
            parser.error("run needs --site")
        r = run(cfg, args.site, args.price, quick=quick)
        print(
            json.dumps({k: r.get(k) for k in ("site_id", "price_level", "feasible", "elapsed_s")})
        )
        if r["feasible"]:
            print(json.dumps(r["best"]["evaluation"], indent=2))
        return 0 if r["feasible"] else 1
    summary = report(cfg, quick=quick)
    print(_markdown(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
