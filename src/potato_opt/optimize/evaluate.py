"""Plan evaluation over many weather years: the bridge between optimizer and simulator.

The optimizer only sees an ``Evaluator``: a callable ``plan -> Evaluation``. Today it is
backed by AquaCrop (``AquaCropEvaluator``); in task 9 a surrogate model provides the same
interface, so no optimizer code changes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from potato_opt.config import CultivarConfig, PricesConfig
from potato_opt.data.site import Site
from potato_opt.sim.aquacrop_sim import simulate
from potato_opt.sim.models import Plan, SimResult

M3_PER_MM_HA = 10.0  # 1 mm of water over 1 ha = 10 m3
G_PER_T = 1_000_000.0
P10 = 10  # percentile used for the risk measure


@dataclass(frozen=True)
class Evaluation:
    """How a plan performs across weather years (all per hectare)."""

    mean_profit: float
    p10_profit: float
    mean_yield: float
    mean_water: float
    mean_cost: float
    n_kg_ha: float
    profits: tuple[float, ...]
    mean_et: float = math.nan  # seasonal evapotranspiration, mm (NaN for the surrogate)
    yields: tuple[float, ...] = ()  # yield of each season, t/ha

    @property
    def p10_yield(self) -> float:
        """Bad-year yield: 10th percentile over the seasons (NaN if unknown)."""
        return float(np.percentile(self.yields, P10)) if self.yields else math.nan


class Evaluator(Protocol):
    """Anything that scores a plan (AquaCrop now, a surrogate model later)."""

    def __call__(self, plan: Plan) -> Evaluation:
        """Evaluate ``plan``."""
        ...


def season_cost(plan: Plan, irrigation_mm: float, prices: PricesConfig) -> float:
    """Cost of one season: water + nitrogen + seed tubers + fixed other costs."""
    water = irrigation_mm * M3_PER_MM_HA * prices.water_price_per_m3
    nitrogen = plan.n_total_kg_ha * prices.n_price_per_kg
    seed_t = plan.plant_density_per_ha * prices.seed_tuber_mass_g / G_PER_T
    return water + nitrogen + seed_t * prices.seed_price_per_t + prices.other_costs_per_ha


def season_profit(plan: Plan, result: SimResult, prices: PricesConfig) -> float:
    """Profit = yield x price - season cost (water, nitrogen, seed and other costs)."""
    revenue = result.yield_t_ha * prices.potato_price_per_t
    return revenue - season_cost(plan, result.irrigation_mm, prices)


def summarize(plan: Plan, results: list[SimResult], prices: PricesConfig) -> Evaluation:
    """Aggregate yearly results into mean and 10th-percentile profit."""
    profits = np.array([season_profit(plan, r, prices) for r in results])
    costs = [season_cost(plan, r.irrigation_mm, prices) for r in results]
    return Evaluation(
        mean_profit=float(profits.mean()),
        p10_profit=float(np.percentile(profits, P10)),
        mean_yield=float(np.mean([r.yield_t_ha for r in results])),
        mean_water=float(np.mean([r.irrigation_mm for r in results])),
        mean_cost=float(np.mean(costs)),
        n_kg_ha=plan.n_total_kg_ha,
        profits=tuple(float(p) for p in profits),
        mean_et=float(np.mean([r.et_mm for r in results])),
        yields=tuple(float(r.yield_t_ha) for r in results),
    )


def evaluate(
    plan: Plan,
    site: Site,
    cultivar: CultivarConfig,
    years: list[int],
    prices: PricesConfig,
    *,
    weather: pd.DataFrame,
) -> Evaluation:
    """Simulate ``plan`` in every year of ``years`` and summarize profit and water."""
    results = [simulate(plan, site, weather, cultivar, year=y) for y in years]
    return summarize(plan, results, prices)


@dataclass
class AquaCropEvaluator:
    """``Evaluator`` backed by AquaCrop; picklable for parallel workers."""

    site: Site
    weather: pd.DataFrame
    cultivar: CultivarConfig
    years: list[int]
    prices: PricesConfig

    def __call__(self, plan: Plan) -> Evaluation:
        """Evaluate ``plan`` over ``years``."""
        return evaluate(
            plan, self.site, self.cultivar, self.years, self.prices, weather=self.weather
        )
