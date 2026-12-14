"""Data types exchanged with the simulator: the plan in, the result out."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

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
    Stage dates are ``None`` if the crop never reached that stage.
    """

    year: int
    date_planting: date
    date_emergence: date | None
    date_tuber_init: date | None
    date_harvest: date
    yield_t_ha: float
    yield_water_limited_t_ha: float
    n_yield_factor: float
    irrigation_mm: float
    n_kg_ha: float
    n_effective_kg_ha: float
    daily: pd.DataFrame | None = None
