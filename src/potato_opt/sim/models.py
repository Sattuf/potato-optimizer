"""Data types exchanged with the simulator: the plan in, the result out."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field


class NDose(BaseModel):
    """One nitrogen application."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    amount_kg_ha: float = Field(ge=0)
    dap: int = Field(ge=0, description="days after planting")


class Plan(BaseModel):
    """A candidate management plan (the decision variables).

    Attributes:
        planting_doy: Planting day of year on a 365-day calendar (60 = 1 March, every year).
        plant_density_per_ha: Seed tubers (plants) per hectare.
        smt_pct: Soil-moisture thresholds (% of total available water) for the four
            AquaCrop growth stages; irrigation starts when the root zone drops below them.
        n_doses: Nitrogen applications (amount and timing).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    planting_doy: int = Field(ge=1, le=365)
    plant_density_per_ha: float = Field(gt=0)
    smt_pct: tuple[float, float, float, float]
    n_doses: tuple[NDose, ...] = ()

    def model_post_init(self, __context: object) -> None:
        """Check that every irrigation threshold is a percentage."""
        if any(not 0 <= v <= 100 for v in self.smt_pct):
            msg = "smt_pct values must be within [0, 100]"
            raise ValueError(msg)

    @property
    def n_total_kg_ha(self) -> float:
        """Total nitrogen applied (kg/ha)."""
        return float(sum(d.amount_kg_ha for d in self.n_doses))


@dataclass(frozen=True)
class SimResult:
    """Outcome of one simulated season.

    ``yield_t_ha`` is fresh tuber yield after the nitrogen factor;
    ``yield_water_limited_t_ha`` is AquaCrop's fresh yield before it.
    ``biomass_t_ha`` is final dry biomass, also scaled by the nitrogen factor (so the
    harvest index yield/biomass does not depend on nitrogen).
    Stage dates are ``None`` if the crop never reached that stage.
    ``et_mm`` is seasonal evapotranspiration (crop transpiration + soil evaporation),
    the quantity FAO's "crop water requirement" ranges refer to; NaN when unknown.
    """

    year: int
    date_planting: date
    date_emergence: date | None
    date_tuber_init: date | None
    date_harvest: date
    yield_t_ha: float
    yield_water_limited_t_ha: float
    biomass_t_ha: float
    n_yield_factor: float
    irrigation_mm: float
    n_kg_ha: float
    n_effective_kg_ha: float
    daily: pd.DataFrame | None = None
    et_mm: float = math.nan


def plan_to_columns(plan: Plan, max_n_doses: int) -> dict[str, float]:
    """Flatten a plan into table columns (``n1_kg_ha``, ``n1_dap``, ... padded with 0).

    Raises:
        ValueError: If the plan has more than ``max_n_doses`` doses.
    """
    if len(plan.n_doses) > max_n_doses:
        msg = f"plan has {len(plan.n_doses)} doses, table allows {max_n_doses}"
        raise ValueError(msg)
    row: dict[str, float] = {
        "planting_doy": plan.planting_doy,
        "plant_density_per_ha": plan.plant_density_per_ha,
    }
    for i, v in enumerate(plan.smt_pct, start=1):
        row[f"smt{i}_pct"] = v
    for i in range(1, max_n_doses + 1):
        dose = plan.n_doses[i - 1] if i <= len(plan.n_doses) else None
        row[f"n{i}_kg_ha"] = dose.amount_kg_ha if dose else 0.0
        row[f"n{i}_dap"] = dose.dap if dose else 0
    return row


def plan_from_columns(row: Mapping[str, Any]) -> Plan:
    """Rebuild a plan from a table row written by ``plan_to_columns``.

    Zero-amount doses are padding and are dropped.
    """
    doses = []
    i = 1
    while f"n{i}_kg_ha" in row:
        amount = float(row[f"n{i}_kg_ha"])
        if amount > 0:
            doses.append(NDose(amount_kg_ha=amount, dap=int(row[f"n{i}_dap"])))
        i += 1
    return Plan(
        planting_doy=int(row["planting_doy"]),
        plant_density_per_ha=float(row["plant_density_per_ha"]),
        smt_pct=(
            float(row["smt1_pct"]),
            float(row["smt2_pct"]),
            float(row["smt3_pct"]),
            float(row["smt4_pct"]),
        ),
        n_doses=tuple(doses),
    )
