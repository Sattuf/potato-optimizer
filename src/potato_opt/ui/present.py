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
    targets: dict[str, float] | None = None,
) -> dict[str, Any]:
    """``POST /optimize`` body from the form values (empty fields left to the server)."""
    limits = {
        "max_irrigation_mm": max_irrigation_mm,
        "max_cost_per_ha": max_cost_per_ha,
        "max_n_kg_ha": max_n_kg_ha,
    }
    prices = {"potato_price_per_t": potato_price_per_t}
    body: dict[str, Any] = {
        "lat": lat,
        "lon": lon,
        "objective": objective,
        "years": years,
        "limits": {k: v for k, v in limits.items() if v is not None},
        "prices": {k: v for k, v in prices.items() if v is not None},
    }
    if targets:
        body["targets"] = targets
    return body


GOAL_LABELS = {
    "mean_profit": "Highest average profit",
    "p10_profit": "Safest profit in bad years",
    "min_cost": "Lowest cost of a successful season",
    "max_yield": "Highest yield",
}


def goal_label(result: dict[str, Any]) -> str:
    """Plain-words name of the goal a result was optimized for."""
    return GOAL_LABELS.get(result.get("objective", "mean_profit"), "Highest average profit")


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
    """Key numbers for metric tiles, the goal's own number first."""
    ev, cur = result["evaluation"], result["currency"]
    money = f"{cur}/ha"
    tiles = {
        f"Expected profit ({money})": f"{ev['mean_profit']:,.0f}",
        f"Bad-year profit, P10 ({money})": f"{ev['p10_profit']:,.0f}",
        "Yield (t/ha)": f"{ev['mean_yield_t_ha']:.1f}",
        "Irrigation (mm)": f"{ev['mean_irrigation_mm']:.0f}",
        f"Cost ({money})": f"{ev['mean_cost_per_ha']:,.0f}",
    }
    goal = result.get("objective", "mean_profit")
    if goal in {"min_cost", "max_yield"} and "p10_yield_t_ha" in ev:
        tiles.pop(f"Bad-year profit, P10 ({money})")
        tiles["Bad-year yield, P10 (t/ha)"] = f"{ev['p10_yield_t_ha']:.1f}"
    first = {"min_cost": f"Cost ({money})", "max_yield": "Yield (t/ha)"}.get(goal)
    if first:
        tiles = {first: tiles.pop(first), **tiles}
    return tiles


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
