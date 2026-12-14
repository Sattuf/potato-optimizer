"""Turn API answers into tables and sentences for the farmer (pure functions)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pandas as pd

STAGES = ("Emergence", "Canopy growth", "Tuber bulking", "Late season")
NON_LEAP_YEAR = 2001


def build_request(
    lat: float,
    lon: float,
    *,
    objective: str,
    years: int,
    max_irrigation_mm: float | None,
    max_cost_per_ha: float | None,
    max_n_kg_ha: float | None,
    potato_price_per_t: float | None,
) -> dict[str, Any]:
    """``POST /optimize`` body from the form values (empty fields left to the server)."""
    limits = {
        "max_irrigation_mm": max_irrigation_mm,
        "max_cost_per_ha": max_cost_per_ha,
        "max_n_kg_ha": max_n_kg_ha,
    }
    prices = {"potato_price_per_t": potato_price_per_t}
    return {
        "lat": lat,
        "lon": lon,
        "objective": objective,
        "years": years,
        "limits": {k: v for k, v in limits.items() if v is not None},
        "prices": {k: v for k, v in prices.items() if v is not None},
    }


def calendar(plan: dict[str, Any]) -> pd.DataFrame:
    """Dated field calendar: planting, nitrogen applications, harvest."""
    planted = date(NON_LEAP_YEAR, 1, 1) + timedelta(days=plan["planting_doy"] - 1)
    rows = [{"when": planted, "day after planting": 0, "action": "Plant seed tubers"}]
    for d in plan["n_doses"]:
        rows.append(
            {
                "when": planted + timedelta(days=d["dap"]),
                "day after planting": d["dap"],
                "action": f"Apply {d['amount_kg_ha']:.0f} kg N/ha",
            }
        )
    harvest = plan["expected_harvest_dap"]
    rows.append(
        {
            "when": planted + timedelta(days=harvest),
            "day after planting": harvest,
            "action": "Harvest",
        }
    )
    df = pd.DataFrame(rows).sort_values("day after planting")
    df["when"] = df["when"].map(lambda d: d.strftime("%d %b"))
    return df.reset_index(drop=True)


def irrigation_rule(plan: dict[str, Any]) -> pd.DataFrame:
    """When to irrigate in each growth stage, in plain words."""
    return pd.DataFrame(
        {
            "growth stage": STAGES,
            "irrigate when available soil water falls below (%)": [
                round(v) for v in plan["smt_pct"]
            ],
        }
    )


def headline(result: dict[str, Any]) -> dict[str, str]:
    """Key numbers for metric tiles."""
    ev, cur = result["evaluation"], result["currency"]
    return {
        "Expected profit": f"{ev['mean_profit']:,.0f} {cur}/ha",
        "Bad-year profit (P10)": f"{ev['p10_profit']:,.0f} {cur}/ha",
        "Yield": f"{ev['mean_yield_t_ha']:.1f} t/ha",
        "Irrigation": f"{ev['mean_irrigation_mm']:.0f} mm",
        "Cost": f"{ev['mean_cost_per_ha']:,.0f} {cur}/ha",
    }


def compare(base: dict[str, Any], what_if: dict[str, Any]) -> pd.DataFrame:
    """Side-by-side of two results (the 'what if' panel)."""
    keys = {
        "mean_profit": "Profit / ha",
        "p10_profit": "Bad-year profit / ha",
        "mean_yield_t_ha": "Yield (t/ha)",
        "mean_irrigation_mm": "Irrigation (mm)",
        "mean_cost_per_ha": "Cost / ha",
    }
    rows = []
    for k, label in keys.items():
        a, b = base["evaluation"][k], what_if["evaluation"][k]
        rows.append(
            {
                "": label,
                "current plan": round(a, 1),
                "what if": round(b, 1),
                "change": round(b - a, 1),
            }
        )
    return pd.DataFrame(rows)
