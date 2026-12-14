"""Task 11: the UI's API client, presentation helpers and the Streamlit page end to end."""

import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn

from potato_opt.api.main import create_app
from potato_opt.ui.client import ApiClient, ApiError
from potato_opt.ui.present import build_request, calendar, compare, headline, irrigation_rule
from tests_helpers import api_config, tiny_surrogate

ROOT = Path(__file__).resolve().parents[1]
AL_GHAB = (35.60, 36.36)
UI_DEADLINE_S = 60  # acceptance: a plan in under a minute


def test_build_request_leaves_empty_fields_to_server() -> None:
    req = build_request(
        *AL_GHAB,
        objective="p10_profit",
        years=3,
        max_irrigation_mm=400.0,
        max_cost_per_ha=None,
        max_n_kg_ha=None,
        potato_price_per_t=None,
    )
    assert req == {
        "lat": 35.60,
        "lon": 36.36,
        "objective": "p10_profit",
        "years": 3,
        "limits": {"max_irrigation_mm": 400.0},
        "prices": {},
    }


RESULT = {
    "plan": {
        "planting_doy": 60,
        "plant_density_per_ha": 45000.0,
        "smt_pct": [40.2, 55.0, 60.7, 30.1],
        "n_doses": [{"amount_kg_ha": 90.0, "dap": 50}, {"amount_kg_ha": 60.0, "dap": 20}],
        "n_total_kg_ha": 150.0,
        "expected_harvest_dap": 110,
    },
    "evaluation": {
        "mean_profit": 12000.0,
        "p10_profit": 10000.0,
        "mean_yield_t_ha": 50.0,
        "mean_irrigation_mm": 450.0,
        "mean_cost_per_ha": 2000.0,
        "years": [2015, 2016],
    },
    "currency": "USD",
}


def test_calendar_is_dated_and_ordered() -> None:
    cal = calendar(RESULT["plan"])
    assert list(cal["day after planting"]) == [0, 20, 50, 110]
    assert cal.loc[0, "when"] == "01 Mar"  # day 60 of a non-leap year
    assert cal.iloc[-1]["action"] == "Harvest"
    assert list(irrigation_rule(RESULT["plan"]).iloc[:, 1]) == [40, 55, 61, 30]


def test_headline_and_compare() -> None:
    assert headline(RESULT)["Expected profit (USD/ha)"] == "12,000"
    other = {**RESULT, "evaluation": {**RESULT["evaluation"], "mean_profit": 11000.0}}
    table = compare(RESULT, other)
    assert table.loc[0, "change"] == -1000.0


def test_client_against_api(client_factory) -> None:
    api = ApiClient(client_factory(), poll_interval_s=0.2, timeout_s=120)
    site = api.site(*AL_GHAB)
    assert site["climate"]["first_year"] == 2015
    statuses: list[str] = []
    result = api.optimize(
        {"lat": 35.6, "lon": 36.36, "years": 2, "n_evals": 10}, on_status=statuses.append
    )
    assert statuses[-1] == "done"
    assert len(result["plan"]["smt_pct"]) == 4
    with pytest.raises(ApiError, match="only 2 complete years"):
        api.optimize({"lat": 35.6, "lon": 36.36, "years": 8, "n_evals": 10})
    with pytest.raises(ApiError, match="lat"):
        api.start({"lat": 99, "lon": 0})


def test_client_times_out_cleanly() -> None:
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(
                202, json={"job_id": "00000000-0000-4000-8000-000000000001", "status": "queued"}
            )
        return httpx.Response(200, json={"status": "running"})

    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://api")
    api = ApiClient(http, poll_interval_s=0.01, timeout_s=0.05)
    with pytest.raises(ApiError, match="taking too long"):
        api.optimize({"lat": 1, "lon": 1})


@pytest.fixture
def live_api(site_and_weather, tmp_path):
    """A real HTTP server on a free local port (the UI talks to it like in production)."""
    cfg = api_config(tmp_path)
    tiny_surrogate(cfg.surrogate.models_dir)
    app = create_app(cfg, site_provider=lambda lat, lon: site_and_weather)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(10)


def _page(live_api, monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    st.cache_resource.clear()  # the API client is cached per process; each test has a new server
    monkeypatch.setenv("POTATO_API_URL", live_api)
    monkeypatch.setenv("POTATO_UI_CONFIG", str(ROOT / "configs/ui.yaml"))
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=UI_DEADLINE_S)
    at.run()
    assert not at.exception
    at.selectbox[0].select_index(0).run()  # Al-Ghab preset
    return at


def _submit_goal(at, goal: str, **inputs: float) -> float:
    """Open the goal's dialog, fill it, press its button; return seconds to the plan."""
    at.button(key=f"open_{goal}").click().run()
    assert not at.exception, at.exception
    at.slider(key=f"{goal}_years").set_value(2)
    for key, value in inputs.items():
        at.number_input(key=key).set_value(value)
    start = time.monotonic()
    at.button(key=f"{goal}_submit").click().run()
    at.run()  # the dialog closes with st.rerun(); the plan is computed on the next run
    elapsed = time.monotonic() - start
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    return elapsed


def test_streamlit_page_gives_plan_within_a_minute(live_api, monkeypatch) -> None:
    """Acceptance: pick a location, set up a goal in its dialog, see a plan in under 60 s."""
    at = _page(live_api, monkeypatch)
    elapsed = _submit_goal(at, "profit")
    labels = [m.label for m in at.metric]
    assert "Expected profit (USD/ha)" in labels
    assert any("Field calendar" in s.value for s in at.subheader)
    assert elapsed < UI_DEADLINE_S


def test_lowest_cost_dialog(live_api, monkeypatch) -> None:
    at = _page(live_api, monkeypatch)
    _submit_goal(at, "min_cost", min_cost_mean_yield=30.0, min_cost_p10_yield=20.0)
    labels = [m.label for m in at.metric]
    assert labels[0] == "Cost (USD/ha)"  # the goal's own number comes first
    assert "Bad-year yield, P10 (t/ha)" in labels
    assert any("Lowest cost" in c.value for c in at.caption)


def test_goal_headlines() -> None:
    res = {
        **RESULT,
        "objective": "max_yield",
        "evaluation": {**RESULT["evaluation"], "p10_yield_t_ha": 41.0},
    }
    tiles = headline(res)
    assert next(iter(tiles)) == "Yield (t/ha)"
    assert tiles["Bad-year yield, P10 (t/ha)"] == "41.0"
    req = build_request(
        *AL_GHAB,
        objective="min_cost",
        years=2,
        max_irrigation_mm=None,
        max_cost_per_ha=None,
        max_n_kg_ha=None,
        potato_price_per_t=None,
        targets={"min_mean_yield_t_ha": 30.0, "min_p10_yield_t_ha": 20.0},
    )
    assert req["targets"] == {"min_mean_yield_t_ha": 30.0, "min_p10_yield_t_ha": 20.0}
