"""Twin experiment: synthetic field observations from a hidden "true" cultivar.

Why: before real field data exist, we generate data where we *know* the right answer
(the hidden cultivar parameters). If calibration recovers them, the pipeline works.

Steps (all reproducible from one seed):
1. Draw random management plans and weather years (random stream A).
2. Simulate each field with the hidden cultivar (``twin_truth.yaml``) -> clean truth.
3. Add bounded measurement noise to yields and dates (random stream B).
4. Validate with the same pandera schema real data will use.

Usage::

    python -m potato_opt.calibrate.twin --config configs/experiments/twin.yaml --quick
    python -m potato_opt.calibrate.twin --config configs/experiments/twin.yaml --full
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from potato_opt import __version__
from potato_opt.config import (
    CultivarConfig,
    NoiseConfig,
    PlanSampling,
    TwinConfig,
    load_cultivar,
    load_yaml_model,
)
from potato_opt.data.schemas import FieldObservationSchema
from potato_opt.data.site import Site, load_site_data
from potato_opt.sim.aquacrop_sim import simulate
from potato_opt.sim.models import NDose, Plan, plan_to_columns

DATE_COLUMNS = ["date_emergence", "date_tuber_init", "date_maturity"]


def sample_plan(sampling: PlanSampling, rng: np.random.Generator) -> Plan:
    """Draw one plan uniformly within the configured ranges."""
    n_doses = int(rng.integers(0, sampling.max_n_doses + 1))
    daps = np.sort(
        rng.integers(int(sampling.n_dose_dap.low), int(sampling.n_dose_dap.high) + 1, n_doses)
    )
    doses = tuple(
        NDose(
            amount_kg_ha=round(
                float(rng.uniform(sampling.n_dose_kg_ha.low, sampling.n_dose_kg_ha.high)), 1
            ),
            dap=int(dap),
        )
        for dap in daps
    )
    smt = rng.uniform(sampling.smt_pct.low, sampling.smt_pct.high, 4).round(1)
    return Plan(
        planting_doy=int(
            rng.integers(int(sampling.planting_doy.low), int(sampling.planting_doy.high) + 1)
        ),
        plant_density_per_ha=float(
            round(
                rng.uniform(sampling.plant_density_per_ha.low, sampling.plant_density_per_ha.high)
            )
        ),
        smt_pct=(float(smt[0]), float(smt[1]), float(smt[2]), float(smt[3])),
        n_doses=doses,
    )


def simulate_fields(
    plans: list[tuple[int, Plan]],
    site: Site,
    weather: pd.DataFrame,
    cultivar: CultivarConfig,
    max_n_doses: int,
) -> pd.DataFrame:
    """Simulate each (year, plan) and return one noise-free row per field."""
    rows = []
    for field_id, (year, plan) in enumerate(plans):
        res = simulate(plan, site, weather, cultivar, year=year)
        rows.append(
            {
                "field_id": field_id,
                "year": year,
                **plan_to_columns(plan, max_n_doses),
                "date_planting": pd.Timestamp(res.date_planting),
                "date_emergence": pd.Timestamp(res.date_emergence)
                if res.date_emergence
                else pd.NaT,
                "date_tuber_init": pd.Timestamp(res.date_tuber_init)
                if res.date_tuber_init
                else pd.NaT,
                "date_maturity": pd.Timestamp(res.date_harvest),
                "yield_t_ha": res.yield_t_ha,
                "biomass_t_ha": res.biomass_t_ha,
                "irrigation_mm": res.irrigation_mm,
                "n_kg_ha": res.n_kg_ha,
            }
        )
    return pd.DataFrame(rows)


def add_noise(clean: pd.DataFrame, noise: NoiseConfig, rng: np.random.Generator) -> pd.DataFrame:
    """Add bounded measurement noise: relative on yield/biomass, whole days on dates."""
    obs = clean.copy()
    n = len(obs)
    obs["yield_t_ha"] = obs["yield_t_ha"] * rng.uniform(1 - noise.yield_rel, 1 + noise.yield_rel, n)
    obs["biomass_t_ha"] = obs["biomass_t_ha"] * rng.uniform(
        1 - noise.biomass_rel, 1 + noise.biomass_rel, n
    )
    for col in DATE_COLUMNS:
        shift = rng.integers(-noise.date_days, noise.date_days + 1, n)
        obs[col] = obs[col] + pd.to_timedelta(shift, unit="D")
    return obs


def generate_twin(
    cfg: TwinConfig,
    site: Site,
    weather: pd.DataFrame,
    truth: CultivarConfig,
    n_fields: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate the twin data set.

    Two independent random streams are spawned from ``cfg.seed``: one for plans and
    years, one for noise. Changing the noise settings therefore never changes the plans.

    Returns:
        ``(clean, observed)``: noise-free simulations and noisy, schema-validated observations.
    """
    plan_stream, noise_stream = (
        np.random.default_rng(s) for s in np.random.SeedSequence(cfg.seed).spawn(2)
    )
    years = cfg.years.years()
    plans = [
        (int(plan_stream.choice(years)), sample_plan(cfg.plan_sampling, plan_stream))
        for _ in range(n_fields)
    ]
    clean = simulate_fields(plans, site, weather, truth, cfg.plan_sampling.max_n_doses)
    observed = FieldObservationSchema.validate(add_noise(clean, cfg.noise, noise_stream))
    return clean, observed


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(config_path: str | Path, *, quick: bool) -> dict[str, Path]:
    """Load configs and data, generate the twin data, save Parquet + metadata."""
    cfg = load_yaml_model(config_path, TwinConfig)
    site, weather = load_site_data(cfg.site, cfg.processed_dir)
    truth = load_cultivar(cfg.truth_cultivar)
    n_fields = cfg.quick_n_fields if quick else cfg.n_fields
    clean, observed = generate_twin(cfg, site, weather, truth, n_fields)

    out = cfg.output_dir
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "observed": out / f"{cfg.name}_observed.parquet",
        "clean": out / f"{cfg.name}_clean.parquet",
        "meta": out / f"{cfg.name}_meta.json",
    }
    observed.to_parquet(paths["observed"], index=False)
    clean.to_parquet(paths["clean"], index=False)
    meta = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "potato_opt_version": __version__,
        "mode": "quick" if quick else "full",
        "n_fields": n_fields,
        "config": json.loads(cfg.model_dump_json()),
        "truth_params": {k: truth.params[k] for k in cfg.hidden_params},
        "observed_sha256": _sha256(paths["observed"]),
    }
    paths["meta"].write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return paths


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m potato_opt.calibrate.twin``."""
    parser = argparse.ArgumentParser(description="Generate twin-experiment observations.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/twin.yaml"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="few fields (default)")
    mode.add_argument("--full", action="store_true", help="all configured fields")
    args = parser.parse_args(argv)
    for kind, path in run(args.config, quick=not args.full).items():
        print(f"{kind}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
