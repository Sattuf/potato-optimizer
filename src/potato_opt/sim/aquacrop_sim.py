"""The unified ``simulate()`` entry point, backed by AquaCrop-OSPy (used unmodified).

Flow of one call:
1. Translate our ``Plan``/``Site``/``Cultivar`` into AquaCrop objects
   (``Crop``, ``Soil``, ``IrrigationManagement``).
2. Run AquaCrop from planting until crop maturity.
3. Read stage dates from cumulative growing degree days, apply the nitrogen factor.
"""

from __future__ import annotations

import copy
import hashlib
import warnings
from datetime import date, timedelta

import pandas as pd
from aquacrop import AquaCropModel, Crop, InitialWaterContent, IrrigationManagement, Soil

from potato_opt.config import CultivarConfig
from potato_opt.data.site import Site
from potato_opt.sim.models import Plan, SimResult
from potato_opt.sim.nitrogen import effective_nitrogen, n_yield_factor

# Organic matter = 1.724 x organic carbon (van Bemmelen factor, standard soil-science
# convention; e.g. Nelson & Sommers 1996). SoilGrids gives organic carbon in g/kg.
VAN_BEMMELEN_FACTOR = 1.724
G_PER_KG_TO_PCT = 0.1
CM_TO_M = 0.01
G_M2_TO_T_HA = 0.01  # 1 g/m2 = 10 kg/ha = 0.01 t/ha
AQUACROP_SMT_METHOD = 1  # "irrigate when soil moisture falls below a threshold"
FULL_PENETRABILITY_PCT = 100.0  # no root-restricting layer (AquaCrop default)


NON_LEAP_REFERENCE_YEAR = 2001


class SimulationError(RuntimeError):
    """Raised when a season cannot be simulated with the inputs given."""


def build_soil(soil: pd.DataFrame) -> Soil:
    """Create an AquaCrop ``Soil`` from SoilGrids texture layers (pedotransfer inside AquaCrop)."""
    aq_soil = Soil("custom")
    thickness_cm = (soil["depth_bottom_cm"] - soil["depth_top_cm"]).astype(float).tolist()
    for thick, sand, clay, soc in zip(
        thickness_cm,
        soil["sand_pct"].astype(float).tolist(),
        soil["clay_pct"].astype(float).tolist(),
        soil["soc_g_kg"].astype(float).tolist(),
        strict=True,
    ):
        aq_soil.add_layer_from_texture(
            thickness=thick * CM_TO_M,
            Sand=sand,
            Clay=clay,
            OrgMat=soc * G_PER_KG_TO_PCT * VAN_BEMMELEN_FACTOR,
            penetrability=FULL_PENETRABILITY_PCT,
        )
    return aq_soil


_SOIL_CACHE: dict[str, Soil] = {}


def cached_soil(soil: pd.DataFrame) -> Soil:
    """Return a fresh copy of the AquaCrop soil for this profile, building it only once.

    Building a soil runs AquaCrop's pedotransfer functions (~0.15 s); a deep copy of
    the cached prototype is much cheaper and guarantees no run can alter another.
    """
    key = hashlib.sha256(
        pd.util.hash_pandas_object(soil, index=True).to_numpy().tobytes()
    ).hexdigest()
    if key not in _SOIL_CACHE:
        _SOIL_CACHE[key] = build_soil(soil)
    return copy.deepcopy(_SOIL_CACHE[key])


def to_aquacrop_weather(weather: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """Select ``[start, end]`` and rename columns to AquaCrop's names."""
    mask = (weather["date"] >= pd.Timestamp(start)) & (weather["date"] <= pd.Timestamp(end))
    window = weather.loc[mask]
    if window.empty or window["date"].min().date() > start or window["date"].max().date() < end:
        msg = f"weather does not cover the season {start}..{end}"
        raise SimulationError(msg)
    return pd.DataFrame(
        {
            "MinTemp": window["tmin_c"].to_numpy(),
            "MaxTemp": window["tmax_c"].to_numpy(),
            "Precipitation": window["precip_mm"].to_numpy(),
            "ReferenceET": window["et0_mm"].to_numpy(),
            "Date": window["date"].to_numpy(),
        }
    )


def planting_date(planting_doy: int, year: int) -> date:
    """Map a 365-day-calendar day of year to a date in ``year``.

    Day 60 is always 1 March, also in leap years. This keeps a plan's meaning the same
    every year, and AquaCrop cannot plant on 29 February (it parses planting dates
    against a non-leap reference year).
    """
    ref = date(NON_LEAP_REFERENCE_YEAR, 1, 1) + timedelta(days=planting_doy - 1)
    return date(year, ref.month, ref.day)


def _first_date_reaching(growth: pd.DataFrame, gdd: float, planting: date) -> date | None:
    reached = growth.loc[growth["gdd_cum"] >= gdd, "dap"]
    if reached.empty:
        return None
    return planting + timedelta(days=int(reached.iloc[0]) - 1)


def simulate(
    plan: Plan,
    site: Site,
    weather: pd.DataFrame,
    cultivar: CultivarConfig,
    *,
    year: int,
    keep_daily: bool = False,
) -> SimResult:
    """Simulate one potato season.

    Args:
        plan: Management decisions (planting date, density, irrigation thresholds, N).
        site: Site config and soil profile.
        weather: Daily weather (``WeatherSchema``) covering the season.
        cultivar: AquaCrop base crop + overrides + nitrogen response.
        year: Calendar year of planting.
        keep_daily: Also return AquaCrop's daily crop-growth table.

    Returns:
        The season's ``SimResult``.

    Raises:
        SimulationError: If the weather does not cover the season or the crop does
            not reach maturity within ``management.season_max_days``.
    """
    mgmt = site.config.management
    planting = planting_date(plan.planting_doy, year)
    end = planting + timedelta(days=mgmt.season_max_days)
    crop = Crop(
        cultivar.aquacrop_base,
        planting_date=planting.strftime("%m/%d"),
        PlantPop=plan.plant_density_per_ha,
        **cultivar.params,
    )
    irrigation = IrrigationManagement(
        AQUACROP_SMT_METHOD,
        SMT=list(plan.smt_pct),
        AppEff=mgmt.application_efficiency_pct,
        MaxIrr=mgmt.max_irrigation_event_mm,
    )
    model = AquaCropModel(
        sim_start_time=planting.strftime("%Y/%m/%d"),
        sim_end_time=end.strftime("%Y/%m/%d"),
        weather_df=to_aquacrop_weather(weather, planting, end),
        soil=cached_soil(site.soil),
        crop=crop,
        initial_water_content=InitialWaterContent(value=["FC"]),
        irrigation_management=irrigation,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        model.run_model(till_termination=True)
    summary = model.get_simulation_results()
    if summary.empty:
        msg = f"crop did not reach maturity within {mgmt.season_max_days} days ({year})"
        raise SimulationError(msg)
    season = summary.iloc[0]
    harvest = pd.Timestamp(season["Harvest Date (YYYY/MM/DD)"]).date()
    growth = model.get_crop_growth()
    growth = growth[growth["dap"] > 0]
    flux = model.get_water_flux()
    flux = flux[flux["dap"] > 0]

    season_days = (harvest - planting).days
    n_eff = effective_nitrogen(plan.n_doses, cultivar.nitrogen, season_days)
    factor = n_yield_factor(n_eff, cultivar.nitrogen)
    water_limited = float(season["Fresh yield (tonne/ha)"])
    return SimResult(
        year=year,
        date_planting=planting,
        date_emergence=_first_date_reaching(growth, model.crop.Emergence, planting),
        date_tuber_init=_first_date_reaching(growth, model.crop.HIstart, planting),
        date_harvest=harvest,
        yield_t_ha=water_limited * factor,
        yield_water_limited_t_ha=water_limited,
        biomass_t_ha=float(growth["biomass"].iloc[-1]) * G_M2_TO_T_HA * factor,
        n_yield_factor=factor,
        irrigation_mm=float(season["Seasonal irrigation (mm)"]),
        n_kg_ha=plan.n_total_kg_ha,
        n_effective_kg_ha=n_eff,
        daily=growth.reset_index(drop=True) if keep_daily else None,
        et_mm=float(flux["Tr"].sum() + flux["Es"].sum()),
    )


def crop_temperature_limits(cultivar: CultivarConfig) -> tuple[float, float]:
    """Base and upper temperature (deg C) of the cultivar's AquaCrop crop file.

    Used for growing degree-days outside AquaCrop (surrogate features), so both use the
    same numbers.
    """
    crop = Crop(cultivar.aquacrop_base, planting_date="01/01", **cultivar.params)
    return float(crop.Tbase), float(crop.Tupp)
