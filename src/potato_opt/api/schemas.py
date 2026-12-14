"""Request and response bodies of the HTTP API.

Every input is validated here before any work starts: unknown fields are rejected,
numbers must be finite and inside physical/sane ranges. Limits that depend on the server
configuration (years, evaluation budget) are checked again in the service.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

LAT_MIN, LAT_MAX = -60.0, 75.0  # SoilGrids covers land between these latitudes
LON_MIN, LON_MAX = -180.0, 180.0


class _In(BaseModel):
    """Strict input: unknown fields and NaN/inf are errors."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)


class _Out(BaseModel):
    model_config = ConfigDict(frozen=True)


class FarmLimits(_In):
    """The farmer's limits (all optional; server defaults apply)."""

    max_irrigation_mm: float | None = Field(default=None, gt=0, le=2000)
    max_cost_per_ha: float | None = Field(default=None, gt=0, le=100_000)
    max_n_kg_ha: float | None = Field(default=None, ge=0, le=500)


class PriceOverrides(_In):
    """Local prices (all optional; the configured placeholder prices apply)."""

    potato_price_per_t: float | None = Field(default=None, ge=0, le=10_000)
    water_price_per_m3: float | None = Field(default=None, ge=0, le=100)
    n_price_per_kg: float | None = Field(default=None, ge=0, le=100)
    seed_price_per_t: float | None = Field(default=None, ge=0, le=20_000)


class YieldTargetsIn(_In):
    """Lowest-cost goal: the yields a season must reach to count as a success."""

    min_mean_yield_t_ha: float | None = Field(default=None, ge=0, le=150)
    min_p10_yield_t_ha: float | None = Field(default=None, ge=0, le=150)


Goal = Literal["mean_profit", "p10_profit", "min_cost", "max_yield"]


class OptimizeRequest(_In):
    """``POST /optimize`` body: where the farm is and what the farmer wants.

    Goals: ``mean_profit`` (highest average profit), ``p10_profit`` (safest profit in bad
    years), ``min_cost`` (cheapest plan that still reaches the yield ``targets``) and
    ``max_yield`` (highest yield within the limits; the cheapest of the near-best plans).
    """

    lat: float = Field(ge=LAT_MIN, le=LAT_MAX)
    lon: float = Field(ge=LON_MIN, le=LON_MAX)
    objective: Goal = "mean_profit"
    targets: YieldTargetsIn = YieldTargetsIn()
    years: int | None = Field(default=None, ge=1, le=50, description="Past seasons to plan over")
    n_evals: int | None = Field(default=None, ge=10, le=100_000, description="Optimizer budget")
    limits: FarmLimits = FarmLimits()
    prices: PriceOverrides = PriceOverrides()


class JobAccepted(_Out):
    """``POST /optimize`` answer."""

    job_id: UUID
    status: Literal["queued"]


class NDoseOut(_Out):
    """One nitrogen application."""

    amount_kg_ha: float
    dap: int


class PlanOut(_Out):
    """The recommended plan."""

    planting_doy: int
    planting_date: str = Field(description="MM-DD")
    plant_density_per_ha: float
    smt_pct: list[float] = Field(description="Irrigate when soil water falls below, per stage")
    n_doses: list[NDoseOut]
    n_total_kg_ha: float
    expected_harvest_dap: int


class EvaluationOut(_Out):
    """Expected outcome of the plan over the historical seasons."""

    mean_profit: float
    p10_profit: float = Field(description="Bad-year profit: 10th percentile")
    mean_yield_t_ha: float
    p10_yield_t_ha: float = Field(description="Bad-year yield: 10th percentile")
    mean_irrigation_mm: float
    mean_cost_per_ha: float
    years: list[int]


class YieldTargetsOut(_Out):
    """Yield floors that were applied (lowest-cost goal)."""

    min_mean_yield_t_ha: float
    min_p10_yield_t_ha: float


class OptimizeResult(_Out):
    """A finished optimization."""

    objective: Goal
    algorithm: Literal["PSO", "DE"]
    yield_targets: YieldTargetsOut | None = None
    best_yield_found_t_ha: float | None = Field(
        default=None, description="Highest-yield goal: best yield seen before cost tie-break"
    )
    plan: PlanOut
    evaluation: EvaluationOut = Field(description="Verified with AquaCrop")
    optimizer_evaluator: Literal["surrogate", "aquacrop"]
    n_evals: int
    feasible: bool
    unmet: list[str] = Field(
        default_factory=list, description="Limits or targets the returned plan misses"
    )
    currency: str
    placeholders: list[str] = Field(description="Inputs that are still provisional")
    elapsed_s: float


class JobOut(_Out):
    """``GET /jobs/{id}`` answer."""

    job_id: UUID
    status: Literal["queued", "running", "done", "failed"]
    created_utc: datetime
    result: OptimizeResult | None = None
    error: str | None = None


class SoilLayerOut(_Out):
    """One SoilGrids layer."""

    depth_top_cm: float
    depth_bottom_cm: float
    clay_pct: float
    sand_pct: float
    silt_pct: float
    bdod_kg_dm3: float
    soc_g_kg: float


class ClimateOut(_Out):
    """Summary of the historical weather at the point."""

    first_year: int
    last_year: int
    mean_annual_precip_mm: float
    mean_annual_et0_mm: float
    mean_tmax_c: float
    mean_tmin_c: float


class SiteOut(_Out):
    """``GET /sites/{lat}/{lon}`` answer."""

    lat: float
    lon: float
    elevation_m: float
    soil: list[SoilLayerOut]
    climate: ClimateOut
    surrogate_available: bool


class ErrorOut(_Out):
    """Every error has this shape; internal details are never included."""

    detail: str
    error_id: str | None = None
