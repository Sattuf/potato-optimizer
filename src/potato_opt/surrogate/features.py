"""Features shared by surrogate training and prediction (one definition, no drift).

A season is described by the six decisions AquaCrop sees, the year (AquaCrop raises water
productivity with each year's CO2), and weather after planting: totals over the window and
the same quantities in consecutive blocks (early drought kills emergence, late heat cuts
tuber bulking, so *when* weather happens matters, not only how much).

Weather sums come from cumulative sums computed once, so a feature row costs a few array
lookups (the optimizer asks for thousands of them).
"""

from __future__ import annotations

from dataclasses import dataclass, field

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
YEAR_FEATURE = ["year"]
WEATHER_TOTALS = ["w_precip_mm", "w_et0_mm", "w_tmax_mean_c", "w_tmin_mean_c", "w_srad_mean"]
# per block: precipitation, ET0, growing degree-days (sums); max/min temperature, radiation (means)
BLOCK_QUANTITIES = {"p": True, "e": True, "g": True, "tx": False, "tn": False, "s": False}
TARGETS = ["yield_water_limited_t_ha", "irrigation_mm", "season_days"]


def block_features(n_blocks: int) -> list[str]:
    """Names of the per-block weather features."""
    return [f"b{b}_{q}" for b in range(n_blocks) for q in BLOCK_QUANTITIES]


def feature_names(n_blocks: int) -> list[str]:
    """All model inputs, in the fixed column order."""
    return PLAN_FEATURES + YEAR_FEATURE + WEATHER_TOTALS + block_features(n_blocks)


def plan_features(plan: Plan) -> dict[str, float]:
    """The six decisions AquaCrop responds to (nitrogen is handled analytically)."""
    return {
        "planting_doy": float(plan.planting_doy),
        "plant_density_per_ha": plan.plant_density_per_ha,
        **{f"smt{i}_pct": float(v) for i, v in enumerate(plan.smt_pct, start=1)},
    }


def growing_degree_days(tmax: pd.Series, tmin: pd.Series, tbase: float, tupp: float) -> pd.Series:
    """Daily GDD with AquaCrop's method 3 (both temperatures bounded by Tbase and Tupper)."""
    hi = tmax.clip(lower=tbase, upper=tupp)
    lo = tmin.clip(upper=tupp)
    mean = ((hi + lo) / 2).clip(lower=tbase)
    return mean - tbase


@dataclass
class SeasonFeatures:
    """Builds feature rows for any (plan, year) from one weather table.

    Args:
        weather: Daily weather (``WeatherSchema``), consecutive days.
        window_days: Days after planting that are summarized.
        n_blocks: Equal blocks the window is split into.
        tbase: Crop base temperature for GDD (read from AquaCrop's crop file).
        tupp: Crop upper temperature for GDD.
    """

    weather: pd.DataFrame
    window_days: int
    n_blocks: int
    tbase: float
    tupp: float
    _day: dict[pd.Timestamp, int] = field(init=False, repr=False)
    _cum: dict[str, np.ndarray] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Precompute cumulative sums so any window sum is two lookups."""
        if self.window_days % self.n_blocks:
            msg = "window_days must be a multiple of n_blocks"
            raise ValueError(msg)
        w = self.weather.reset_index(drop=True)
        self._day = {pd.Timestamp(d): i for i, d in enumerate(w["date"])}
        daily = {
            "p": w["precip_mm"],
            "e": w["et0_mm"],
            "g": growing_degree_days(w["tmax_c"], w["tmin_c"], self.tbase, self.tupp),
            "tx": w["tmax_c"],
            "tn": w["tmin_c"],
            "s": w["srad_mj_m2_day"],
        }
        self._cum = {
            k: np.concatenate([[0.0], v.to_numpy(dtype=float).cumsum()]) for k, v in daily.items()
        }

    def _sum(self, key: str, start: int, days: int) -> float:
        return float(self._cum[key][start + days] - self._cum[key][start])

    def weather_row(self, planting_doy: int, year: int) -> dict[str, float]:
        """Weather features of the window after planting in ``year``."""
        start = self._day.get(pd.Timestamp(planting_date(planting_doy, year)))
        n = self.window_days
        if start is None or start + n > len(self._cum["p"]) - 1:
            msg = f"weather does not cover {n} days after planting in {year}"
            raise ValueError(msg)
        row = {
            "w_precip_mm": self._sum("p", start, n),
            "w_et0_mm": self._sum("e", start, n),
            "w_tmax_mean_c": self._sum("tx", start, n) / n,
            "w_tmin_mean_c": self._sum("tn", start, n) / n,
            "w_srad_mean": self._sum("s", start, n) / n,
        }
        size = n // self.n_blocks
        for b in range(self.n_blocks):
            for q, is_sum in BLOCK_QUANTITIES.items():
                total = self._sum(q, start + b * size, size)
                row[f"b{b}_{q}"] = total if is_sum else total / size
        return row

    def row(self, plan: Plan, year: int) -> dict[str, float]:
        """All model inputs for one (plan, year)."""
        return {
            **plan_features(plan),
            "year": float(year),
            **self.weather_row(plan.planting_doy, year),
        }

    @property
    def names(self) -> list[str]:
        """Feature names in model column order."""
        return feature_names(self.n_blocks)

    def matrix(self, rows: list[dict[str, float]] | pd.DataFrame) -> np.ndarray:
        """Rows -> float matrix in model column order."""
        frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
        return frame[self.names].to_numpy(dtype=float)
