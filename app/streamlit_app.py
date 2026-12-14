"""Streamlit UI: pick a field, state the conditions, get a potato plan.

Run (with the API already running)::

    uv run --extra ui streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import os
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st

from potato_opt.config import UiConfig, load_yaml_model
from potato_opt.ui.client import ApiClient, ApiError
from potato_opt.ui.present import (
    build_request,
    calendar,
    compare,
    goal_label,
    headline,
    irrigation_rule,
)

CONFIG = Path(os.environ.get("POTATO_UI_CONFIG", "configs/ui.yaml"))
CUSTOM = "Custom coordinates"
HTTP_TIMEOUT_S = 30.0

st.set_page_config(page_title="Potato plan", page_icon=":seedling:", layout="wide")


@st.cache_resource
def get_client() -> tuple[ApiClient, UiConfig]:
    """One API client per server process."""
    cfg = load_yaml_model(CONFIG, UiConfig)
    url = os.environ.get("POTATO_API_URL", cfg.api_url)
    http = httpx.Client(base_url=url, timeout=HTTP_TIMEOUT_S)
    return ApiClient(http, poll_interval_s=cfg.poll_interval_s, timeout_s=cfg.timeout_s), cfg


client, cfg = get_client()
state = st.session_state

st.title("Potato production plan")
st.caption(
    "Recommends planting date, density, irrigation and nitrogen from 30 years of local "
    "weather, the soil at your field and a calibrated crop model."
)

# ---- 1. Field -------------------------------------------------------------------------
st.header("1. Your field")
labels = [p.label for p in cfg.presets] + [CUSTOM]
choice = st.selectbox("Location", labels)
if choice == CUSTOM:
    c1, c2 = st.columns(2)
    lat = c1.number_input(
        "Latitude", min_value=-60.0, max_value=75.0, value=35.60, step=0.01, format="%.2f"
    )
    lon = c2.number_input(
        "Longitude", min_value=-180.0, max_value=180.0, value=36.36, step=0.01, format="%.2f"
    )
else:
    preset = cfg.presets[labels.index(choice)]
    lat, lon = preset.lat, preset.lon
st.map(pd.DataFrame({"lat": [lat], "lon": [lon]}), zoom=8, height=260)

if st.button("Check soil and climate"):
    with st.spinner("Fetching soil (SoilGrids) and weather (NASA POWER)..."):
        try:
            state["site"] = client.site(lat, lon)
        except ApiError as exc:
            st.error(str(exc))
site = state.get("site")
if site and (site["lat"], site["lon"]) == (round(lat, 2), round(lon, 2)):
    clim = site["climate"]
    m = st.columns(4)
    m[0].metric("Rain per year", f"{clim['mean_annual_precip_mm']:.0f} mm")
    m[1].metric("Crop water demand (ET0)", f"{clim['mean_annual_et0_mm']:.0f} mm")
    m[2].metric("Mean max / min temp", f"{clim['mean_tmax_c']:.1f} / {clim['mean_tmin_c']:.1f} °C")
    m[3].metric("Elevation", f"{site['elevation_m']:.0f} m")
    soil = pd.DataFrame(site["soil"])[
        ["depth_top_cm", "depth_bottom_cm", "clay_pct", "sand_pct", "silt_pct"]
    ]
    st.dataframe(soil, hide_index=True, use_container_width=True)
    if not site["surrogate_available"]:
        st.info(
            "No fast model for this area yet: planning uses the full crop model and takes longer."
        )

# ---- 2. Goal (each goal is set up in its own dialog) ----------------------------------
st.header("2. Your goal")
GOALS = {
    "profit": ("Highest profit", "Most money per hectare, on average or in bad years."),
    "min_cost": ("Lowest cost", "Cheapest plan that still gives a successful harvest."),
    "max_yield": ("Highest yield", "Most tonnes per hectare within your water and budget."),
}


# Widget names of the yield floors (constants: gitleaks reads `key="..."` as a possible secret).
WIDGET_FLOOR_MEAN = "cost_floor_mean"
WIDGET_FLOOR_BAD = "cost_floor_bad"


def _opt(v: float) -> float | None:
    return v if v > 0 else None


def _limit_inputs(goal: str, *, budget: bool) -> dict[str, float | None]:
    """The farmer's limits (0 = server default), shared by every goal."""
    c1, c2, c3 = st.columns(3)
    water = c1.number_input(
        "Water quota (mm/season, 0 = default)",
        min_value=0.0,
        max_value=2000.0,
        value=0.0,
        key=f"{goal}_water",
    )
    n_cap = c2.number_input(
        "Nitrogen cap (kg N/ha, 0 = default)",
        min_value=0.0,
        max_value=500.0,
        value=0.0,
        key=f"{goal}_n",
    )
    cost = 0.0
    if budget:
        cost = c3.number_input(
            "Budget (per ha, 0 = default)",
            min_value=0.0,
            max_value=100000.0,
            value=0.0,
            key=f"{goal}_budget",
        )
    return {
        "max_irrigation_mm": _opt(water),
        "max_n_kg_ha": _opt(n_cap),
        "max_cost_per_ha": _opt(cost),
    }


@st.dialog("Set up your goal", width="large")
def goal_dialog(goal: str) -> None:
    """One dialog per goal: only the questions that goal needs."""
    title, blurb = GOALS[goal]
    st.subheader(title)
    st.caption(blurb)
    years = st.slider(
        "Plan over the last N seasons", min_value=1, max_value=10, value=5, key=f"{goal}_years"
    )
    targets = None
    price = None
    if goal == "profit":
        kind = st.radio(
            "Which profit?",
            ["Highest average profit", "Safest profit in bad years"],
            horizontal=True,
            key="profit_kind",
        )
        objective = "mean_profit" if kind.startswith("Highest") else "p10_profit"
        price = _opt(
            st.number_input(
                "Potato price (per tonne, 0 = default)",
                min_value=0.0,
                max_value=10000.0,
                value=0.0,
                key="profit_price",
            )
        )
        limits = _limit_inputs(goal, budget=True)
    elif goal == "min_cost":
        objective = "min_cost"
        st.write("A season counts as **successful** only if it reaches these yields:")
        c1, c2 = st.columns(2)
        targets = {
            "min_mean_yield_t_ha": c1.number_input(
                "Average yield at least (t/ha)",
                min_value=0.0,
                max_value=150.0,
                value=35.0,
                key=WIDGET_FLOOR_MEAN,
            ),
            "min_p10_yield_t_ha": c2.number_input(
                "Bad-year yield at least (t/ha)",
                min_value=0.0,
                max_value=150.0,
                value=25.0,
                key=WIDGET_FLOOR_BAD,
            ),
        }
        limits = _limit_inputs(goal, budget=False)
    else:
        objective = "max_yield"
        st.caption("Among plans within 1 % of the best yield, the cheapest is chosen.")
        limits = _limit_inputs(goal, budget=True)
    if st.button("Get my plan", type="primary", key=f"{goal}_submit"):
        state["pending"] = build_request(
            lat,
            lon,
            objective=objective,
            years=years,
            potato_price_per_t=price,
            targets=targets,
            **limits,
        )
        st.rerun()


cards = st.columns(len(GOALS))
for card, (goal, (title, blurb)) in zip(cards, GOALS.items(), strict=True):
    with card.container(border=True):
        st.markdown(f"**{title}**")
        st.caption(blurb)
        if st.button("Set up", key=f"open_{goal}", use_container_width=True):
            goal_dialog(goal)


def run(request: dict) -> dict | None:
    """Call the API with a live status line; show errors in plain words."""
    status = st.status("Optimizing...", expanded=False)
    try:
        result = client.optimize(
            request, on_status=lambda s: status.update(label=f"Optimizing... ({s})")
        )
    except ApiError as exc:
        status.update(label="Failed", state="error")
        st.error(str(exc))
        return None
    status.update(label=f"Done in {result['elapsed_s']:.0f} s", state="complete")
    return result


pending = state.pop("pending", None)
if pending:
    result = run(pending)
    if result:
        state["request"], state["result"] = pending, result
        state.pop("what_if", None)

# ---- 3. Plan --------------------------------------------------------------------------
result = state.get("result")
if result:
    st.header("3. Recommended plan")
    st.caption(f"Goal: **{goal_label(result)}** · searched with {result['algorithm']}")
    if not result["feasible"]:
        missed = ", ".join(result.get("unmet", [])) or "a limit"
        st.warning(
            f"This plan misses: {missed}. It is the closest one found; "
            "consider relaxing that limit or target."
        )
    if result["placeholders"]:
        st.warning(
            "Provisional inputs (replace with local data): " + ", ".join(result["placeholders"])
        )
    tiles = st.columns(5)
    for tile, (label, value) in zip(tiles, headline(result).items(), strict=True):
        tile.metric(label, value)
    plan = result["plan"]
    left, right = st.columns(2)
    with left:
        st.subheader("Field calendar")
        st.dataframe(calendar(plan), hide_index=True, use_container_width=True)
        st.write(f"Plant density: **{plan['plant_density_per_ha']:,.0f} plants/ha**")
    with right:
        st.subheader("Irrigation rule")
        st.dataframe(irrigation_rule(plan), hide_index=True, use_container_width=True)
    years_used = result["evaluation"]["years"]
    st.caption(
        f"Checked with AquaCrop on {years_used[0]}-{years_used[-1]} weather; "
        f"searched {result['n_evals']} plans with the {result['optimizer_evaluator']} model."
    )

    # ---- 4. What if ---------------------------------------------------------------------
    st.header("4. What if?")
    with st.form("what_if"):
        c1, c2 = st.columns(2)
        wi_water = c1.number_input(
            "Water quota (mm/season)",
            min_value=1.0,
            max_value=2000.0,
            value=float(round(result["evaluation"]["mean_irrigation_mm"] * 0.8)),
        )
        wi_price = c2.number_input(
            "Potato price (per tonne, 0 = same)", min_value=0.0, max_value=10000.0, value=0.0
        )
        go = st.form_submit_button("Compare")
    if go:
        base_req = state["request"]
        wi_req = {
            **base_req,
            "limits": {**base_req["limits"], "max_irrigation_mm": wi_water},
            "prices": {
                **base_req["prices"],
                **({"potato_price_per_t": wi_price} if wi_price > 0 else {}),
            },
        }
        state["what_if"] = run(wi_req)
    if state.get("what_if"):
        st.dataframe(compare(result, state["what_if"]), hide_index=True, use_container_width=True)
