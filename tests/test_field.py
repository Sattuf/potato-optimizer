"""Task 13: the owner's Aleppo files are read as they are and turned into model inputs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from potato_opt.config import load_yaml_model
from potato_opt.field_data import (
    AleppoBenchmarks,
    LocalSite,
    SyriaPrices,
    classify,
    other_costs_share,
    other_costs_usd_ha,
    to_prices_config,
    to_site_config,
)
from potato_opt.optimize.field import (
    PRICE_LEVELS,
    FieldStudyConfig,
    benchmark_checks,
    potato_price,
    price_curve,
    report,
)

CONFIG = Path("configs/experiments/aleppo.yaml")
PRICES = Path("configs/prices/syria_2026_12.yaml")


@pytest.fixture(scope="module")
def cfg() -> FieldStudyConfig:
    return load_yaml_model(CONFIG, FieldStudyConfig)


@pytest.fixture(scope="module")
def syria() -> SyriaPrices:
    return load_yaml_model(PRICES, SyriaPrices)


def test_owner_files_load_as_they_are(cfg) -> None:
    sites = cfg.local_sites()
    assert set(sites) == {"aleppo_south_tel_hadya", "aleppo_west_atarib"}
    assert all(s.irrigation.method == "sprinkler" for s in sites.values())
    bench = load_yaml_model(cfg.benchmarks, AleppoBenchmarks)
    assert bench.yield_t_ha.model_check.good_farm_range == [35, 50]
    assert bench.water.model_check_mm == [350, 650]
    # The unverified 6222 m3/ha claim is kept in the file but flagged as unverified.
    assert bench.water.aleppo_univ_claim_verified is False


def test_unknown_key_in_owner_file_is_rejected(tmp_path) -> None:
    text = Path(cfg_site := "configs/sites/aleppo_west_atarib.yaml").read_text(encoding="utf-8")
    bad = tmp_path / "bad.yaml"
    bad.write_text(text + "\nunexpected_key: 1\n", encoding="utf-8")
    load_yaml_model(cfg_site, LocalSite)  # the original is fine
    with pytest.raises(ValidationError):
        load_yaml_model(bad, LocalSite)


def test_usd_prices_match_exchange_rate(syria) -> None:
    rate = syria.exchange_rate.model_rate()
    assert rate == 134.50
    # 80 SYP/kg -> 595 $/t (checked by the model itself), 65 SYP/kg -> 483 $/t.
    assert 65 / rate * 1000 == pytest.approx(syria.potato_price.model_base_usd_t, abs=1)
    assert syria.seed_price_usd_t() == pytest.approx(58950 / 134.50)
    assert [potato_price(syria, lv) for lv in PRICE_LEVELS] == [300, 483, 595]


def test_mismatched_exchange_rate_is_rejected(syria) -> None:
    data = syria.model_dump()
    data["exchange_rate"]["official_mid_syp_per_usd"] = 110.0
    with pytest.raises(ValidationError, match="does not match"):
        SyriaPrices.model_validate(data)


def test_other_costs_exclude_what_the_model_prices(cfg, syria) -> None:
    items = syria.production_cost.idlib_west_aleppo_2023_usd_per_dunum.items
    modelled = sum(items[k] for k in cfg.assumptions.modelled_cost_items)
    share = other_costs_share(syria, cfg.assumptions.modelled_cost_items)
    assert share == pytest.approx(1 - modelled / sum(items.values()))
    assert other_costs_usd_ha(syria, cfg.assumptions) == pytest.approx(5000 * share)
    with pytest.raises(ValueError, match="unknown cost items"):
        other_costs_share(syria, ["no_such_item"])


def test_prices_config_in_usd(cfg, syria) -> None:
    prices = to_prices_config(syria, cfg.assumptions, 483.0)
    assert prices.currency == "USD"
    assert prices.placeholder
    assert prices.potato_price_per_t == 483.0
    assert syria.water_cost.value_usd_m3 is None
    assert prices.water_price_per_m3 == cfg.assumptions.water_price_usd_m3.value
    assert prices.other_costs_per_ha == pytest.approx(other_costs_usd_ha(syria, cfg.assumptions))


def test_site_config_uses_site_method(cfg) -> None:
    local = cfg.local_sites()["aleppo_south_tel_hadya"]
    site = to_site_config(local, cfg.site_template)
    assert (site.name, site.lat, site.lon) == (local.site_id, local.lat, local.lon)
    assert site.management.irrigation_method == "sprinkler"
    assert site.management.application_efficiency_pct == 75
    drip = local.model_copy(
        update={"irrigation": local.irrigation.model_copy(update={"method": "drip"})}
    )
    with pytest.raises(ValueError, match="irrigates by drip"):
        to_site_config(drip, cfg.site_template)


def test_reference_date_inside_planting_window(cfg) -> None:
    assert cfg.bounds.planting_doy.low <= cfg.reference_planting_doy <= cfg.bounds.planting_doy.high


def test_classify_and_checks(cfg) -> None:
    assert [classify(v, 35, 50) for v in (20, 35, 50, 58)] == ["below", "within", "within", "above"]
    bench = load_yaml_model(cfg.benchmarks, AleppoBenchmarks)
    ev = {"mean_yield": 58.0, "mean_et": 400.0, "mean_water": 450.0}
    checks = benchmark_checks(ev, bench)
    assert checks["yield_vs_good_farms"] == "above"
    assert checks["et_vs_fao_requirement"] == "within"
    assert checks["yield_ratio_to_national_mean"] == pytest.approx(58 / 25.5)


def test_price_curve_is_linear() -> None:
    curve = price_curve({"mean_yield": 50.0, "mean_cost": 4000.0}, [300.0, 400.0])
    assert [c["mean_profit"] for c in curve] == [11000.0, 16000.0]


def _fake_run(site_id: str, level: str, price: float) -> dict:
    ev = {
        "mean_profit": 20000.0,
        "p10_profit": 18000.0,
        "mean_yield": 55.0,
        "mean_water": 420.0,
        "mean_cost": 4500.0,
        "n_kg_ha": 200.0,
        "mean_et": 390.0,
        "min_profit": 17000.0,
    }
    plan = {
        "planting_doy": 25,
        "plant_density_per_ha": 50000,
        "smt_pct": [60, 50, 40, 30],
        "n_doses": [{"amount_kg_ha": 100, "dap": 30}, {"amount_kg_ha": 100, "dap": 50}],
    }
    return {
        "site_id": site_id,
        "price_level": level,
        "prices": {"potato_price_per_t": price},
        "feasible": True,
        "elapsed_s": 1.0,
        "best": {"plan": plan, "evaluation": ev},
        "reference_date": {"plan": plan, "evaluation": ev | {"mean_profit": 19500.0}},
    }


def test_report_collects_runs(cfg, tmp_path) -> None:
    local = cfg.model_copy(update={"output_dir": tmp_path})
    out = tmp_path / "quick"
    out.mkdir()
    for site_id in local.local_sites():
        run = _fake_run(site_id, "base", 483.0)
        (out / f"{site_id}_base.json").write_text(json.dumps(run), encoding="utf-8")
    summary = report(local, quick=True)
    assert len(summary["runs"]) == 2
    row = summary["runs"][0]
    assert row["reference_profit_loss"] == pytest.approx(500.0)
    assert len(row["price_curve"]) == cfg.price_curve_points
    lo, hi = summary["other_costs_usd_ha"]["range"]
    base = summary["other_costs_usd_ha"]["base"]
    assert row["profit_at_cost_range"] == pytest.approx([20000 - (lo - base), 20000 - (hi - base)])
    assert (out / "summary.md").read_text(encoding="utf-8").count("| aleppo_") == 2
