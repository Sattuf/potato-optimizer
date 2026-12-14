"""Features shared by surrogate training and prediction (one definition, no drift)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from potato_opt.sim.aquacrop_sim import planting_date
from potato_opt.sim.models import Plan

PLAN_FEATURES = [
    "planting_doy",
    "plant_density_per_ha",
    "smt1_pct",
    "smt2_pct",
    "smt3_pct",
    "smt4_pct",
]
WEATHER_FEATURES = ["w_precip_mm", "w_et0_mm", "w_tmax_mean_c", "w_tmin_mean_c", "w_srad_mean"]
# AquaCrop raises water productivity with the atmospheric CO2 of each year, so the year is
# a physical input. The surrogate is only used for historical years inside the training range.
YEAR_FEATURE = ["year"]
FEATURES = PLAN_FEATURES + YEAR_FEATURE + WEATHER_FEATURES
TARGETS = ["yield_water_limited_t_ha", "irrigation_mm", "season_days"]


def plan_features(plan: Plan) -> dict[str, float]:
    """The six decisions AquaCrop responds to (nitrogen is handled analytically)."""
    return {
        "planting_doy": float(plan.planting_doy),
        "plant_density_per_ha": plan.plant_density_per_ha,
        **{f"smt{i}_pct": float(v) for i, v in enumerate(plan.smt_pct, start=1)},
    }


def weather_features(
    weather: pd.DataFrame, planting_doy: int, year: int, window_days: int
) -> dict[str, float]:
    """Summaries of the ``window_days`` after planting in ``year``."""
    start = pd.Timestamp(planting_date(planting_doy, year))
    end = start + pd.Timedelta(days=window_days - 1)
    w = weather[(weather["date"] >= start) & (weather["date"] <= end)]
    if len(w) < window_days:
        msg = f"weather covers {len(w)} of {window_days} days after planting in {year}"
        raise ValueError(msg)
    return {
        "w_precip_mm": float(w["precip_mm"].sum()),
        "w_et0_mm": float(w["et0_mm"].sum()),
        "w_tmax_mean_c": float(w["tmax_c"].mean()),
        "w_tmin_mean_c": float(w["tmin_c"].mean()),
        "w_srad_mean": float(w["srad_mj_m2_day"].mean()),
    }


def feature_row(plan: Plan, weather: pd.DataFrame, year: int, window_days: int) -> dict[str, float]:
    """All model inputs for one (plan, year)."""
    return {
        **plan_features(plan),
        "year": float(year),
        **weather_features(weather, plan.planting_doy, year, window_days),
    }


def as_matrix(rows: list[dict[str, float]] | pd.DataFrame) -> np.ndarray:
    """Rows -> float matrix in the fixed ``FEATURES`` column order."""
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    return frame[FEATURES].to_numpy(dtype=float)
