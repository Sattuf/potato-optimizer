"""Readers for the owner's field-data files (task 13) and their conversion to model inputs.

The files in ``configs/sites/aleppo_*.yaml``, ``configs/prices/syria_2026_12.yaml`` and
``configs/benchmarks/aleppo_potato.yaml`` are kept exactly as the project owner wrote them
(Arabic notes and sources included). Each has its own strict pydantic model here, so a typo
or a missing key fails loudly. Two small functions then turn them into the ``SiteConfig``
and ``PricesConfig`` the simulator and the optimizer already understand.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import Field, model_validator

from potato_opt.config import (
    PricesConfig,
    SiteConfig,
    SiteTemplate,
    StrictModel,
)

# The price file's own rounding of "80 new SYP/kg / 134.50 * 1000"; a larger gap means the
# USD figures and the exchange rate in the file disagree.
USD_CHECK_TOLERANCE = 1.0
KG_PER_T = 1000.0

# ---------------------------------------------------------------- sites


class LocalSoil(StrictModel):
    """Soil source of a field site (the profile itself is fetched from SoilGrids)."""

    source: Literal["soilgrids"]
    expected_texture: str | None = None  # a check on SoilGrids' answer, not an input


class LocalIrrigation(StrictModel):
    """How the field is irrigated, as the owner reported it."""

    method: Literal["drip", "sprinkler", "surface"]
    water_source: str
    placeholder: bool
    note: str = ""


class LocalSite(StrictModel):
    """One field site file, e.g. ``configs/sites/aleppo_south_tel_hadya.yaml``."""

    site_id: str = Field(pattern=r"^[a-z0-9_]+$")
    name_ar: str
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    elevation_m: float | None = None
    placeholder: bool
    verified: bool | Literal["partial"]
    coords_note: str
    source: list[str] = Field(default_factory=list)
    soil: LocalSoil
    irrigation: LocalIrrigation
    context: list[str] = Field(default_factory=list)


def to_site_config(local: LocalSite, template: SiteTemplate) -> SiteConfig:
    """Site file + template (weather years, soil layers, irrigation hardware) -> ``SiteConfig``.

    The irrigation method comes from the site file; its efficiency and event size come
    from the template, which must describe the same method.
    """
    if template.management.irrigation_method != local.irrigation.method:
        msg = (
            f"{local.site_id}: site irrigates by {local.irrigation.method} but the template "
            f"describes {template.management.irrigation_method}"
        )
        raise ValueError(msg)
    return SiteConfig(
        name=local.site_id,
        placeholder=local.placeholder or template.placeholder,
        description=local.name_ar,
        lat=local.lat,
        lon=local.lon,
        weather=template.weather,
        soil=template.soil,
        management=template.management,
    )


# ---------------------------------------------------------------- prices


class ExchangeRate(StrictModel):
    """Official and parallel SYP (new) per USD, and which one the model uses."""

    official_mid_syp_per_usd: float = Field(gt=0)
    official_date: date
    official_source: str
    parallel_syp_per_usd: float = Field(gt=0)
    parallel_date: date
    parallel_source: str
    use_for_model: Literal["official_mid_syp_per_usd", "parallel_syp_per_usd"]

    def model_rate(self) -> float:
        """The rate chosen for the model (new SYP per USD)."""
        return float(getattr(self, self.use_for_model))


class PotatoPrice(StrictModel):
    """Observed potato prices and the farm-gate range used by the model (USD/t)."""

    wholesale_damascus_last_6_months_syp_kg: list[float]
    wholesale_damascus_now_syp_kg: float
    retail_now_syp_kg: list[float]
    source: str
    model_base_usd_t: float = Field(gt=0)
    model_low_usd_t: float = Field(gt=0)
    model_high_usd_t: float = Field(gt=0)
    placeholder: bool
    note: str

    @model_validator(mode="after")
    def _check_order(self) -> PotatoPrice:
        if not self.model_low_usd_t <= self.model_base_usd_t <= self.model_high_usd_t:
            msg = "potato prices must satisfy low <= base <= high"
            raise ValueError(msg)
        return self


class SeedRate(StrictModel):
    """Seed tubers planted per hectare."""

    value: float = Field(gt=0)
    range: list[float] = Field(min_length=2, max_length=2)
    placeholder: bool
    note: str


class SeedPrice(StrictModel):
    """Government seed-tuber prices (new SYP per tonne)."""

    gov_open_field_syp_t: float = Field(gt=0)
    gov_screenhouse_syp_t: float = Field(gt=0)
    date: date
    source: str
    note: str
    seed_rate_kg_ha: SeedRate


class CostBreakdown(StrictModel):
    """Published cost of production per dunum (0.1 ha), by item."""

    total: float = Field(gt=0)
    items: dict[str, float]
    note: str
    source: str


class ProductionCost(StrictModel):
    """Published production costs and the model's placeholder total."""

    idlib_west_aleppo_2023_usd_per_dunum: CostBreakdown
    taftanaz_2023_usd_per_ha: float = Field(gt=0)
    taftanaz_source: str
    labor_2026_syp_per_hour: float = Field(gt=0)
    labor_source: str
    model_base_usd_ha: float = Field(gt=0)
    model_range_usd_ha: list[float] = Field(min_length=2, max_length=2)
    placeholder: bool
    todo: str


class WaterCost(StrictModel):
    """Cost of irrigation water (unknown for private wells)."""

    value_usd_m3: float | None = Field(default=None, ge=0)
    placeholder: bool
    note: str


class SyriaPrices(StrictModel):
    """``configs/prices/syria_2026_12.yaml``."""

    currency: str
    retrieved: date
    exchange_rate: ExchangeRate
    potato_price: PotatoPrice
    seed: SeedPrice
    production_cost: ProductionCost
    water_cost: WaterCost

    @model_validator(mode="after")
    def _check_usd_conversion(self) -> SyriaPrices:
        rate = self.exchange_rate.model_rate()
        high = self.potato_price.wholesale_damascus_now_syp_kg / rate * KG_PER_T
        if abs(high - self.potato_price.model_high_usd_t) > USD_CHECK_TOLERANCE:
            msg = (
                f"model_high_usd_t {self.potato_price.model_high_usd_t} does not match "
                f"{self.potato_price.wholesale_damascus_now_syp_kg} SYP/kg at {rate} SYP/USD "
                f"({high:.1f})"
            )
            raise ValueError(msg)
        return self

    def seed_price_usd_t(self) -> float:
        """Government open-field seed price converted at the model's exchange rate."""
        return self.seed.gov_open_field_syp_t / self.exchange_rate.model_rate()


class Assumption(StrictModel):
    """A value the owner has not supplied yet, with where it came from."""

    value: float = Field(ge=0)
    placeholder: bool
    source: str


class ModelAssumptions(StrictModel):
    """Values missing from the price file, chosen with the owner on 2026-12-14."""

    water_price_usd_m3: Assumption
    n_price_usd_kg: Assumption
    seed_tuber_mass_g: Assumption
    # Items of the published cost breakdown that the model already prices from the plan.
    modelled_cost_items: list[str] = Field(min_length=1)


def other_costs_share(prices: SyriaPrices, modelled_items: list[str]) -> float:
    """Share of the published cost breakdown that the model does NOT compute itself.

    The model already prices seed, nitrogen and irrigation water from the plan, so only
    the remaining items (rent, manure, pesticides, harvest, ...) are a fixed cost.
    """
    items = prices.production_cost.idlib_west_aleppo_2023_usd_per_dunum.items
    unknown = set(modelled_items) - set(items)
    if unknown:
        msg = f"unknown cost items: {sorted(unknown)}"
        raise ValueError(msg)
    total = sum(items.values())
    return sum(v for k, v in items.items() if k not in modelled_items) / total


def other_costs_usd_ha(
    prices: SyriaPrices, assumptions: ModelAssumptions, total_usd_ha: float | None = None
) -> float:
    """Fixed other costs: the owner's total cost (default: base) x the non-modelled share."""
    total = prices.production_cost.model_base_usd_ha if total_usd_ha is None else total_usd_ha
    return total * other_costs_share(prices, assumptions.modelled_cost_items)


def to_prices_config(
    prices: SyriaPrices, assumptions: ModelAssumptions, potato_usd_t: float
) -> PricesConfig:
    """The price file + assumptions -> ``PricesConfig`` in USD at one potato price."""
    return PricesConfig(
        name=f"syria_{prices.retrieved:%Y_%m}_potato_{potato_usd_t:.0f}",
        placeholder=True,
        currency="USD",
        potato_price_per_t=potato_usd_t,
        water_price_per_m3=(
            prices.water_cost.value_usd_m3
            if prices.water_cost.value_usd_m3 is not None
            else assumptions.water_price_usd_m3.value
        ),
        n_price_per_kg=assumptions.n_price_usd_kg.value,
        seed_price_per_t=prices.seed_price_usd_t(),
        seed_tuber_mass_g=assumptions.seed_tuber_mass_g.value,
        other_costs_per_ha=other_costs_usd_ha(prices, assumptions),
    )


# ---------------------------------------------------------------- benchmarks


class SpringSeason(StrictModel):
    """Spring season dates in the region."""

    planting_window: list[str] = Field(min_length=2, max_length=2)
    harvest_start_idlib: str
    source: str
    model_planting_date: str


class AutumnSeason(StrictModel):
    """Autumn season dates in the region."""

    planting_window: list[str] = Field(min_length=2, max_length=2)
    harvest_window: list[str] = Field(min_length=2, max_length=2)
    source: str


class SeasonInfo(StrictModel):
    """Season shares and calendars."""

    national_area_share_2026: dict[str, float]
    aleppo_share_of_national_area_2026: float
    source: str
    spring: SpringSeason
    autumn: AutumnSeason


class CultivarInfo(StrictModel):
    """Cultivars reported in the region and the one chosen."""

    reported_in_region: list[str]
    model_choice: str
    note: str


class YieldCheck(StrictModel):
    """Ranges the simulated yield is compared with."""

    good_farm_range: list[float] = Field(min_length=2, max_length=2)
    typical_farm_range: list[float] = Field(min_length=2, max_length=2)
    note: str


class YieldBenchmarks(StrictModel):
    """Published yields (t/ha)."""

    national_mean_2026: float
    national_mean_2026_source: str
    syria_irrigated_spring_1996_2005: float
    syria_irrigated_spring_source: str
    idlib_2023_most_varieties: list[float]
    idlib_2023_industrial_varieties: list[float]
    idlib_2023_farmer_reports: list[float]
    idlib_2023_source: str
    north_aleppo_2018: list[float]
    north_aleppo_2018_source: str
    model_check: YieldCheck


class WaterBenchmarks(StrictModel):
    """Crop water requirement ranges (mm)."""

    fao_crop_water_requirement_mm: list[float] = Field(min_length=2, max_length=2)
    fao_source: str
    aleppo_univ_claim_m3_ha: dict[str, float]
    aleppo_univ_claim_verified: bool
    aleppo_univ_note: str
    model_check_mm: list[float] = Field(min_length=2, max_length=2)


class AleppoBenchmarks(StrictModel):
    """``configs/benchmarks/aleppo_potato.yaml``: for comparison only, never a model input."""

    season: SeasonInfo
    cultivars: CultivarInfo
    yield_t_ha: YieldBenchmarks
    water: WaterBenchmarks


def classify(value: float, low: float, high: float) -> str:
    """``below`` / ``within`` / ``above`` the closed range ``[low, high]``."""
    if value < low:
        return "below"
    if value > high:
        return "above"
    return "within"
