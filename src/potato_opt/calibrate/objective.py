"""Calibration objective: how far simulations with candidate parameters are from observations."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from potato_opt.config import CultivarConfig
from potato_opt.data.site import Site
from potato_opt.sim.aquacrop_sim import SimulationError, simulate
from potato_opt.sim.models import Plan, plan_from_columns

OBSERVATION_KEYS = ("tuber_init_dap", "maturity_dap", "yield_t_ha", "biomass_t_ha")


def observed_targets(obs: pd.DataFrame) -> pd.DataFrame:
    """Observation table -> the quantities compared in the cost (dates as days after planting)."""
    return pd.DataFrame(
        {
            "tuber_init_dap": (obs["date_tuber_init"] - obs["date_planting"]).dt.days.astype(float),
            "maturity_dap": (obs["date_maturity"] - obs["date_planting"]).dt.days.astype(float),
            "yield_t_ha": obs["yield_t_ha"].astype(float),
            "biomass_t_ha": obs["biomass_t_ha"].astype(float),
        }
    ).reset_index(drop=True)


def with_params(cultivar: CultivarConfig, names: list[str], values: np.ndarray) -> CultivarConfig:
    """Copy of ``cultivar`` with the named AquaCrop parameters replaced by ``values``."""
    params = dict(cultivar.params)
    params.update({n: float(v) for n, v in zip(names, values, strict=True)})
    return cultivar.model_copy(update={"params": params})


@dataclass
class CalibrationObjective:
    """Callable cost ``f(x)`` for an optimizer; picklable so it can run in worker processes.

    Attributes:
        site: Site and soil.
        weather: Daily weather covering all observed seasons.
        cultivar: Starting cultivar; only ``param_names`` are changed.
        param_names: AquaCrop parameters being calibrated (order of ``x``).
        observations: Field observations (``FieldObservationSchema``).
        weights: Weight of each observation type in the cost.
        failure_cost: Cost returned if any field cannot be simulated.
    """

    site: Site
    weather: pd.DataFrame
    cultivar: CultivarConfig
    param_names: list[str]
    observations: pd.DataFrame
    weights: dict[str, float]
    failure_cost: float
    _plans: list[tuple[int, Plan]] = field(init=False, repr=False)
    _targets: pd.DataFrame = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Pre-compute plans and targets once."""
        rows = self.observations.to_dict("records")
        self._plans = [
            (int(r["year"]), plan_from_columns({str(k): v for k, v in r.items()})) for r in rows
        ]
        self._targets = observed_targets(self.observations)

    def simulate_targets(self, x: np.ndarray) -> pd.DataFrame | None:
        """Simulate every field with parameters ``x``; ``None`` if any field fails."""
        cultivar = with_params(self.cultivar, self.param_names, x)
        rows = []
        for year, plan in self._plans:
            try:
                res = simulate(plan, self.site, self.weather, cultivar, year=year)
            except SimulationError:
                return None
            if res.date_tuber_init is None:
                return None
            rows.append(
                {
                    "tuber_init_dap": float((res.date_tuber_init - res.date_planting).days),
                    "maturity_dap": float((res.date_harvest - res.date_planting).days),
                    "yield_t_ha": res.yield_t_ha,
                    "biomass_t_ha": res.biomass_t_ha,
                }
            )
        return pd.DataFrame(rows)

    def cost_terms(self, x: np.ndarray) -> dict[str, float] | None:
        """Normalized RMSE (RMSE / mean observed) per observation type."""
        sim = self.simulate_targets(x)
        if sim is None:
            return None
        terms = {}
        for key in OBSERVATION_KEYS:
            err = sim[key].to_numpy() - self._targets[key].to_numpy()
            terms[key] = float(np.sqrt(np.mean(err**2)) / np.mean(self._targets[key].to_numpy()))
        return terms

    def __call__(self, x: np.ndarray) -> float:
        """Weighted sum of normalized RMSEs (lower is better)."""
        terms = self.cost_terms(x)
        if terms is None:
            return self.failure_cost
        return float(sum(self.weights[k] * v for k, v in terms.items()))
