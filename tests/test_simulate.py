"""Task 3 acceptance: one season returns a sensible yield in under a second."""

import time
from datetime import date

import pytest

from potato_opt.sim.aquacrop_sim import SimulationError, build_soil, planting_date, simulate
from potato_opt.sim.models import NDose, Plan

# Test-only reference values, not used by the library.
PLANTING_DOY = 60  # 1 March, spring season
DENSITY = 40_000
WELL_WATERED = (60.0, 60.0, 60.0, 60.0)
DRY = (5.0, 5.0, 5.0, 5.0)
N_SPLITS = (NDose(amount_kg_ha=80, dap=20), NDose(amount_kg_ha=100, dap=50))
# Plausibility range for fresh tuber yield (t/ha); world potato yields fall inside it.
PLAUSIBLE_YIELD_T_HA = (5.0, 80.0)


def _plan(smt=WELL_WATERED, doses=N_SPLITS) -> Plan:
    return Plan(planting_doy=PLANTING_DOY, plant_density_per_ha=DENSITY, smt_pct=smt, n_doses=doses)


def test_one_season_plausible_and_fast(site_and_weather, cultivar) -> None:
    site, weather = site_and_weather
    simulate(_plan(), site, weather, cultivar, year=2015)  # warm-up (imports, JIT)
    start = time.perf_counter()
    res = simulate(_plan(), site, weather, cultivar, year=2015)
    elapsed = time.perf_counter() - start
    print(
        f"\nseason 2015: yield={res.yield_t_ha:.1f} t/ha irr={res.irrigation_mm:.0f} mm "
        f"harvest={res.date_harvest} elapsed={elapsed:.3f}s"
    )
    assert elapsed < 1.0
    lo, hi = PLAUSIBLE_YIELD_T_HA
    assert lo <= res.yield_t_ha <= hi
    assert res.irrigation_mm > 0
    assert res.n_kg_ha == 180
    assert 0 < res.biomass_t_ha < res.yield_t_ha  # dry biomass < fresh tuber yield
    # Seasonal ET (transpiration + soil evaporation) is positive and at most what the crop
    # could get from rain + irrigation + the soil water it started with (FC, ~2 m profile).
    assert 0 < res.et_mm < 2000


def test_stage_dates_are_ordered(site_and_weather, cultivar) -> None:
    site, weather = site_and_weather
    res = simulate(_plan(), site, weather, cultivar, year=2015)
    assert res.date_emergence is not None and res.date_tuber_init is not None
    assert res.date_planting < res.date_emergence < res.date_tuber_init < res.date_harvest


def test_deterministic(site_and_weather, cultivar) -> None:
    site, weather = site_and_weather
    a = simulate(_plan(), site, weather, cultivar, year=2015)
    b = simulate(_plan(), site, weather, cultivar, year=2015)
    assert a == b


def test_more_water_more_yield(site_and_weather, cultivar) -> None:
    site, weather = site_and_weather
    wet = simulate(_plan(WELL_WATERED), site, weather, cultivar, year=2015)
    dry = simulate(_plan(DRY), site, weather, cultivar, year=2015)
    assert wet.irrigation_mm > dry.irrigation_mm
    assert wet.yield_t_ha > dry.yield_t_ha


def test_nitrogen_factor_applied(site_and_weather, cultivar) -> None:
    site, weather = site_and_weather
    with_n = simulate(_plan(), site, weather, cultivar, year=2015)
    no_n = simulate(_plan(doses=()), site, weather, cultivar, year=2015)
    assert with_n.yield_water_limited_t_ha == pytest.approx(no_n.yield_water_limited_t_ha)
    assert with_n.yield_t_ha > no_n.yield_t_ha
    assert with_n.yield_t_ha == pytest.approx(
        with_n.yield_water_limited_t_ha * with_n.n_yield_factor
    )


def test_weather_must_cover_season(site_and_weather, cultivar) -> None:
    site, weather = site_and_weather
    with pytest.raises(SimulationError):
        simulate(_plan(), site, weather, cultivar, year=2016 + 1)


def test_keep_daily(site_and_weather, cultivar) -> None:
    site, weather = site_and_weather
    res = simulate(_plan(), site, weather, cultivar, year=2015, keep_daily=True)
    assert res.daily is not None and {"canopy_cover", "gdd_cum"} <= set(res.daily.columns)


def test_build_soil_layers(site_and_weather) -> None:
    site, _ = site_and_weather
    soil = build_soil(site.soil)
    assert soil.profile is not None


def test_leap_year_planting(site_and_weather, cultivar) -> None:
    site, weather = site_and_weather
    assert planting_date(60, 2016) == date(2016, 3, 1)
    assert planting_date(59, 2016) == date(2016, 2, 28)
    res = simulate(_plan(), site, weather, cultivar, year=2016)
    assert res.date_planting == date(2016, 3, 1)
