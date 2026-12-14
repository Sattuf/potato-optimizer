"""Generate surrogate training data: Latin-hypercube plans x random weather years -> AquaCrop.

Two sample sets:

* ``uniform``: Latin hypercube over the whole decision space. The test set is drawn only
  from these, so test scores describe the space the optimizer searches.
* ``failure_region``: extra samples with a low first-stage irrigation threshold, where
  AquaCrop's crop can die right after emergence. Failures are rare (about 1 in 1000
  uniform samples), so the classifier needs these to learn them. Training only.

Usage::

    python -m potato_opt.surrogate.dataset --quick   # 300 + 100 samples
    python -m potato_opt.surrogate.dataset --full    # 20000 + 10000 samples (GitHub Actions)

Samples are written in chunks, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import argparse
from collections.abc import Hashable
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import qmc

from potato_opt.config import OptimizeConfig, SurrogateConfig, load_cultivar, load_yaml_model
from potato_opt.data.schemas import SurrogateSampleSchema
from potato_opt.data.site import load_site_data
from potato_opt.sim.aquacrop_sim import crop_temperature_limits, simulate
from potato_opt.sim.models import Plan
from potato_opt.surrogate.features import PLAN_FEATURES, SeasonFeatures

MAX_CHUNK_SIZE = 500
CHUNKS_PER_WORKER = 4  # several chunks per worker keeps all cores busy to the end
SOURCES = ("uniform", "failure_region")


def sample_inputs(
    cfg: SurrogateConfig, base: OptimizeConfig, n: int, *, source: str = "uniform"
) -> pd.DataFrame:
    """Latin-hypercube sample of the six AquaCrop decisions, each paired with a random year.

    LHS splits every variable's range into ``n`` equal slices and uses each slice once,
    covering the space far more evenly than plain random sampling.
    """
    b = base.bounds
    lows = [b.planting_doy.low, b.plant_density_per_ha.low] + [r.low for r in b.smt_ranges()]
    highs = [b.planting_doy.high, b.plant_density_per_ha.high] + [r.high for r in b.smt_ranges()]
    seed = cfg.seed + SOURCES.index(source)
    if source == "failure_region":
        highs[2] = min(highs[2], cfg.failure_region.smt1_max_pct)
    if n == 0:
        return pd.DataFrame(columns=["source", "year", *PLAN_FEATURES])
    unit = qmc.LatinHypercube(d=len(lows), seed=seed).random(n)
    frame = pd.DataFrame(qmc.scale(unit, lows, highs), columns=PLAN_FEATURES)
    frame["planting_doy"] = frame["planting_doy"].round()
    frame["plant_density_per_ha"] = frame["plant_density_per_ha"].round()
    frame.insert(0, "year", np.random.default_rng(seed).choice(cfg.years.years(), size=n))
    frame.insert(0, "source", source)
    return frame


def _simulate_chunk(args: tuple[Path, list[dict[Hashable, Any]]]) -> pd.DataFrame:
    config_path, rows = args
    cfg = load_yaml_model(config_path, SurrogateConfig)
    base = load_yaml_model(cfg.base_config, OptimizeConfig)
    site, weather = load_site_data(base.site, base.processed_dir)
    cultivar = load_cultivar(base.cultivar)
    tbase, tupp = crop_temperature_limits(cultivar)
    features = SeasonFeatures(weather, cfg.weather_window_days, cfg.n_blocks, tbase, tupp)
    out = []
    for r in rows:
        plan = Plan(
            planting_doy=int(r["planting_doy"]),
            plant_density_per_ha=float(r["plant_density_per_ha"]),
            smt_pct=(r["smt1_pct"], r["smt2_pct"], r["smt3_pct"], r["smt4_pct"]),
        )
        year = int(r["year"])
        res = simulate(plan, site, weather, cultivar, year=year)
        out.append(
            {
                "source": r["source"],
                **features.row(plan, year),
                "year": year,
                "yield_water_limited_t_ha": res.yield_water_limited_t_ha,
                "irrigation_mm": res.irrigation_mm,
                "season_days": float((res.date_harvest - res.date_planting).days),
            }
        )
    return pd.DataFrame(out)


def generate(config_path: Path, *, quick: bool) -> Path:
    """Generate (or resume) both sample sets and save one validated Parquet file."""
    cfg = load_yaml_model(config_path, SurrogateConfig)
    base = load_yaml_model(cfg.base_config, OptimizeConfig)
    settings = cfg.quick if quick else cfg.full
    out_dir = cfg.output_dir / ("quick" if quick else "full")
    parts = [
        sample_inputs(cfg, base, settings.n_samples, source="uniform"),
        sample_inputs(cfg, base, settings.n_failure_samples, source="failure_region"),
    ]
    inputs = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    size = max(1, min(MAX_CHUNK_SIZE, len(inputs) // (settings.n_jobs * CHUNKS_PER_WORKER)))
    chunk_dir = out_dir / "chunks" / f"n{len(inputs)}_size{size}"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunks = [inputs.iloc[i : i + size] for i in range(0, len(inputs), size)]
    todo = [
        (i, c) for i, c in enumerate(chunks) if not (chunk_dir / f"chunk_{i:04d}.parquet").exists()
    ]
    print(f"{len(chunks) - len(todo)} chunks cached, {len(todo)} to simulate", flush=True)
    jobs = [(config_path, c.to_dict("records")) for _, c in todo]
    with Pool(settings.n_jobs) as pool:
        for (i, _), df in zip(todo, pool.imap(_simulate_chunk, jobs), strict=True):
            df.to_parquet(chunk_dir / f"chunk_{i:04d}.parquet", index=False)
            print(f"chunk {i + 1}/{len(chunks)} done", flush=True)
    samples = pd.concat(
        [pd.read_parquet(chunk_dir / f"chunk_{i:04d}.parquet") for i in range(len(chunks))],
        ignore_index=True,
    )
    samples = SurrogateSampleSchema.validate(samples)
    path = out_dir / "samples.parquet"
    samples.to_parquet(path, index=False)
    return path


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m potato_opt.surrogate.dataset``."""
    parser = argparse.ArgumentParser(description="Generate surrogate training samples.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/surrogate.yaml"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--full", action="store_true")
    args = parser.parse_args(argv)
    print(generate(args.config, quick=not args.full))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
