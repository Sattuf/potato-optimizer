"""Typed configuration models loaded from ``configs/*.yaml``.

Every number that describes the real world (sites, cultivars, prices, variable bounds)
lives in YAML files and is read through these pydantic models, never hard-coded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ModelT = TypeVar("ModelT", bound=BaseModel)


class StrictModel(BaseModel):
    """Base model that rejects unknown keys and is immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class WeatherSource(StrictModel):
    """Where and how much historical weather to download for a site."""

    source: Literal["nasa_power"]
    start_year: int = Field(ge=1981)
    end_year: int
    quick_years: int = Field(ge=1)
    max_gap_days: int = Field(ge=0)

    @model_validator(mode="after")
    def _check_years(self) -> WeatherSource:
        if self.end_year < self.start_year:
            msg = "end_year must be >= start_year"
            raise ValueError(msg)
        return self


class SoilSource(StrictModel):
    """Which SoilGrids properties and depth intervals to download."""

    source: Literal["soilgrids"]
    properties: list[str] = Field(min_length=1)
    depths: list[str] = Field(min_length=1)


class ManagementConfig(StrictModel):
    """Farm-level practice that is not optimized (how water is delivered)."""

    placeholder: bool
    irrigation_method: Literal["drip", "sprinkler", "surface"]
    application_efficiency_pct: float = Field(gt=0, le=100)
    max_irrigation_event_mm: float = Field(gt=0)
    season_max_days: int = Field(gt=0, le=366)


class SiteConfig(StrictModel):
    """A farm location plus its data-source settings."""

    name: str = Field(pattern=r"^[a-z0-9_]+$")
    placeholder: bool
    description: str = ""
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    weather: WeatherSource
    soil: SoilSource
    management: ManagementConfig


class TimingEfficiency(StrictModel):
    """Share of an N dose the crop can use if applied up to ``until_dap``."""

    until_dap: int = Field(gt=0)
    efficiency: float = Field(ge=0, le=1)


class NitrogenConfig(StrictModel):
    """Mitscherlich nitrogen response parameters (see docs/adr/0001)."""

    placeholder: bool
    soil_supply_kg_ha: float = Field(ge=0)
    response_rate_per_kg: float = Field(gt=0)
    timing_efficiency: list[TimingEfficiency] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_sorted(self) -> NitrogenConfig:
        days = [t.until_dap for t in self.timing_efficiency]
        if days != sorted(days) or len(set(days)) != len(days):
            msg = "timing_efficiency must be sorted by strictly increasing until_dap"
            raise ValueError(msg)
        return self


class CultivarConfig(StrictModel):
    """A potato cultivar: an AquaCrop base crop plus parameter overrides."""

    name: str = Field(pattern=r"^[a-z0-9_]+$")
    placeholder: bool
    aquacrop_base: str
    params: dict[str, float] = Field(default_factory=dict)
    nitrogen: NitrogenConfig


class Range(StrictModel):
    """A closed numeric interval ``[low, high]``."""

    low: float
    high: float

    @model_validator(mode="after")
    def _check_order(self) -> Range:
        if self.high < self.low:
            msg = "high must be >= low"
            raise ValueError(msg)
        return self


class YearSpan(StrictModel):
    """Inclusive range of weather years."""

    first: int
    last: int

    @model_validator(mode="after")
    def _check_order(self) -> YearSpan:
        if self.last < self.first:
            msg = "last must be >= first"
            raise ValueError(msg)
        return self

    def years(self) -> list[int]:
        """All years in the span."""
        return list(range(self.first, self.last + 1))


class PlanSampling(StrictModel):
    """Ranges used to draw random management plans."""

    placeholder: bool
    planting_doy: Range
    plant_density_per_ha: Range
    smt_pct: Range
    max_n_doses: int = Field(ge=0)
    n_dose_kg_ha: Range
    n_dose_dap: Range


class NoiseConfig(StrictModel):
    """Measurement noise added to synthetic observations."""

    yield_rel: float = Field(ge=0, lt=1)
    biomass_rel: float = Field(ge=0, lt=1)
    date_days: int = Field(ge=0)


class TwinConfig(StrictModel):
    """Configuration of the twin experiment (``configs/experiments/twin.yaml``)."""

    name: str
    seed: int
    site: Path
    processed_dir: Path
    truth_cultivar: Path
    hidden_params: list[str] = Field(min_length=1)
    n_fields: int = Field(gt=0)
    quick_n_fields: int = Field(gt=0)
    years: YearSpan
    plan_sampling: PlanSampling
    noise: NoiseConfig
    output_dir: Path


class DESettings(StrictModel):
    """Run size for one Differential Evolution mode (quick or full)."""

    n_fields: int = Field(gt=0)
    popsize: int = Field(gt=0)
    maxiter: int = Field(gt=0)
    tol: float = Field(ge=0)
    workers: int = Field(ge=1)


class DEConfig(StrictModel):
    """Differential Evolution hyper-parameters (scipy naming)."""

    strategy: str
    mutation: tuple[float, float]
    recombination: float = Field(ge=0, le=1)
    quick: DESettings
    full: DESettings


class CalibrationConfig(StrictModel):
    """Configuration of the calibration experiment (``configs/experiments/calibration.yaml``)."""

    name: str
    seed: int
    twin_config: Path
    start_cultivar: Path
    params: dict[str, Range] = Field(min_length=1)
    weights: dict[str, float]
    failure_cost: float = Field(gt=0)
    success_rel_error: float = Field(gt=0)
    de: DEConfig
    output_dir: Path


class PricesConfig(StrictModel):
    """Market prices used to turn a simulated season into profit."""

    name: str
    placeholder: bool
    currency: str
    potato_price_per_t: float = Field(ge=0)
    water_price_per_m3: float = Field(ge=0)
    n_price_per_kg: float = Field(ge=0)
    seed_price_per_t: float = Field(ge=0)
    seed_tuber_mass_g: float = Field(gt=0)
    # Costs that do not depend on the plan (rent, labour, pesticides, harvest, ...).
    # They lower profit but never change which plan is best (except via the budget).
    other_costs_per_ha: float = Field(default=0.0, ge=0)


class PlanBounds(StrictModel):
    """Lower/upper bounds of every decision variable."""

    placeholder: bool
    planting_doy: Range
    plant_density_per_ha: Range
    smt1_pct: Range  # first stage (establishment): seedlings die if the soil dries too far
    smt_pct: Range  # stages 2-4
    n_splits: int = Field(ge=0)
    n_dose_kg_ha: Range
    n_dose_dap: Range

    def smt_ranges(self) -> list[Range]:
        """Irrigation-threshold range of each of the four growth stages, in order."""
        return [self.smt1_pct, self.smt_pct, self.smt_pct, self.smt_pct]


class FarmConstraints(StrictModel):
    """The farmer's limits: water quota, budget, environmental N cap."""

    placeholder: bool
    max_mean_irrigation_mm: float = Field(gt=0)
    max_mean_cost_per_ha: float = Field(gt=0)
    max_total_n_kg_ha: float = Field(ge=0)


class YieldTargets(StrictModel):
    """What a "successful" season means when the goal is the lowest cost.

    Without such a floor the cheapest plan is to plant nothing.
    """

    placeholder: bool
    min_mean_yield_t_ha: float = Field(ge=0)
    min_p10_yield_t_ha: float = Field(ge=0)  # yield in a bad year (10th percentile)


class OptimizeRunSettings(StrictModel):
    """Size of one optimization run (quick local or full cloud)."""

    years: YearSpan
    n_evals: int = Field(gt=0)
    n_random: int = Field(gt=0)
    pop_size: int = Field(gt=1)
    n_jobs: int = Field(ge=1)


class DEParams(StrictModel):
    """pymoo DE hyper-parameters."""

    variant: str
    CR: float = Field(ge=0, le=1)
    F: float = Field(gt=0, le=2)


class OptimizeConfig(StrictModel):
    """Configuration of the single-objective plan optimization (task 6)."""

    name: str
    seed: int
    site: Path
    processed_dir: Path
    cultivar: Path
    prices: Path
    objective: Literal["mean_profit", "p10_profit"]
    bounds: PlanBounds
    constraints: FarmConstraints
    targets: YieldTargets | None = None  # used by the API's "lowest cost" goal
    quick: OptimizeRunSettings
    full: OptimizeRunSettings
    de: DEParams
    output_dir: Path


class CompareRunSettings(StrictModel):
    """Size of a comparison experiment (quick or full)."""

    budget: int = Field(gt=0)
    years: YearSpan
    runs: int = Field(gt=0)
    n_jobs: int = Field(ge=1)


class CompareConfig(StrictModel):
    """Configuration of the algorithm comparison (task 7)."""

    name: str
    base_config: Path
    base_seed: int
    algorithms: list[Literal["GA", "DE", "PSO", "CMAES", "BO"]] = Field(min_length=2)
    penalty_per_unit: float = Field(gt=0)
    pop_size: int = Field(gt=1)
    de: DEParams
    cmaes: dict[str, float]
    bo: dict[str, int]
    quick: CompareRunSettings
    full: CompareRunSettings
    output_dir: Path


class ParetoRunSettings(StrictModel):
    """Size of an NSGA-II run (quick or full)."""

    years: YearSpan
    pop_size: int = Field(gt=1)
    n_evals: int = Field(gt=0)
    n_jobs: int = Field(ge=1)


class ParetoConfig(StrictModel):
    """Configuration of the profit-vs-water experiment (task 8)."""

    name: str
    seed: int
    base_config: Path
    keep_constraints: list[Literal["cost", "nitrogen"]]
    quick: ParetoRunSettings
    full: ParetoRunSettings
    min_front_size: int = Field(gt=0)
    output_dir: Path


class SurrogateRunSettings(StrictModel):
    """Size of surrogate data generation (quick or full)."""

    n_samples: int = Field(gt=0)
    n_failure_samples: int = Field(ge=0)
    n_jobs: int = Field(ge=1)


class FailureRegion(StrictModel):
    """Where extra training samples are drawn to learn crop failures."""

    smt1_max_pct: float = Field(gt=0, le=100)


class SurrogateConfig(StrictModel):
    """Configuration of the surrogate model experiment (task 9)."""

    name: str
    seed: int
    base_config: Path
    weather_window_days: int = Field(gt=0)
    n_blocks: int = Field(ge=1)
    years: YearSpan
    failure_yield_t_ha: float = Field(gt=0)
    failure_region: FailureRegion
    quick: SurrogateRunSettings
    full: SurrogateRunSettings
    test_fraction: float = Field(gt=0, lt=1)
    min_r2: float = Field(gt=0, le=1)
    xgboost: dict[str, float]
    classifier: dict[str, float]
    threshold: float = Field(gt=0, lt=1)
    output_dir: Path


class SiteTemplate(StrictModel):
    """Data-source and farm-practice settings applied to any requested point (API)."""

    placeholder: bool
    weather: WeatherSource
    soil: SoilSource
    management: ManagementConfig


class ApiSurrogate(StrictModel):
    """Where the trained surrogate lives and where it may be trusted."""

    site: Path
    models_dir: Path
    max_distance_km: float = Field(gt=0)


class ApiLimits(StrictModel):
    """Hard limits that keep the API responsive and hard to abuse."""

    max_years: int = Field(ge=1)
    max_evals_aquacrop: int = Field(ge=1)
    max_evals_surrogate: int = Field(ge=1)
    max_active_jobs: int = Field(ge=1)
    max_queued_jobs: int = Field(ge=0)
    max_stored_jobs: int = Field(ge=1)
    rate_limit_per_minute: int = Field(ge=1)
    poll_rate_limit_per_minute: int = Field(ge=1)
    max_body_bytes: int = Field(ge=256)


class ApiDefaults(StrictModel):
    """Values used when a request leaves an option out."""

    years: int = Field(ge=1)
    n_evals_aquacrop: int = Field(ge=1)
    n_evals_surrogate: int = Field(ge=1)
    pop_size: int = Field(ge=2)
    seed: int
    # PSO ranked first in the task-7 comparison (30 runs, Friedman + Holm); DE kept for checks.
    algorithm: Literal["PSO", "DE"] = "PSO"
    # "Highest yield": among plans within this share of the best yield, take the cheapest.
    yield_tolerance_pct: float = Field(default=1.0, ge=0, le=20)
    # "Lowest cost": the cheapest plan sits exactly on the yield floor, so a small error of the
    # fast surrogate can push it below once AquaCrop checks it. Search above the floor by this.
    surrogate_target_margin_pct: float = Field(default=5.0, ge=0, le=50)


class ApiConfig(StrictModel):
    """Configuration of the HTTP API (task 10)."""

    name: str
    site_template: SiteTemplate
    coordinate_decimals: int = Field(ge=0, le=6)
    cultivar: Path
    prices: Path
    optimize_base: Path
    surrogate: ApiSurrogate
    limits: ApiLimits
    defaults: ApiDefaults

    @model_validator(mode="after")
    def _defaults_within_limits(self) -> ApiConfig:
        d, lim = self.defaults, self.limits
        if d.years > lim.max_years or d.n_evals_aquacrop > lim.max_evals_aquacrop:
            msg = "defaults exceed limits"
            raise ValueError(msg)
        if d.n_evals_surrogate > lim.max_evals_surrogate:
            msg = "defaults exceed limits"
            raise ValueError(msg)
        return self


class UiPreset(StrictModel):
    """A named location offered in the UI."""

    label: str
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)


class UiConfig(StrictModel):
    """Configuration of the Streamlit UI (task 11)."""

    name: str
    api_url: str = Field(pattern=r"^https?://")
    poll_interval_s: float = Field(gt=0)
    timeout_s: float = Field(gt=0)
    presets: list[UiPreset] = Field(min_length=1)


def load_yaml_model(path: str | Path, model: type[ModelT]) -> ModelT:
    """Read a YAML file and validate it into ``model``.

    Args:
        path: Path to the YAML file.
        model: The pydantic model class to validate against.

    Returns:
        A validated, immutable model instance.
    """
    with Path(path).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return model.model_validate(raw)


def load_site(path: str | Path) -> SiteConfig:
    """Load a site configuration from ``configs/sites/<name>.yaml``."""
    return load_yaml_model(path, SiteConfig)


def load_cultivar(path: str | Path) -> CultivarConfig:
    """Load a cultivar configuration from ``configs/cultivars/<name>.yaml``."""
    return load_yaml_model(path, CultivarConfig)


def load_prices(path: str | Path) -> PricesConfig:
    """Load market prices from ``configs/prices/<name>.yaml``."""
    return load_yaml_model(path, PricesConfig)
