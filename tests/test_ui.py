"""Task 11: the UI's API client, presentation helpers and the Streamlit page end to end."""

import socket
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import uvicorn

from potato_opt.api.main import create_app
from potato_opt.ui.client import ApiClient, ApiError
from potato_opt.ui.present import build_request, calendar, compare, headline, irrigation_rule
from tests_helpers import api_config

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
    assert headline(RESULT)["Expected profit"] == "12,000 USD/ha"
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


def _tiny_surrogate(models_dir: Path) -> None:
    from xgboost import XGBRegressor

    from potato_opt.surrogate.features import FEATURES, TARGETS
    from potato_opt.surrogate.model import save_models

    rng = np.random.default_rng(1)
    x = pd.DataFrame({f: rng.uniform(0, 100, 60) for f in FEATURES}).to_numpy()
    level = {"yield_water_limited_t_ha": 45.0, "irrigation_mm": 400.0, "season_days": 110.0}
    models = {}
    for t in TARGETS:
        m = XGBRegressor(n_estimators=3, max_depth=2)
        m.fit(x, level[t] + x[:, 2] * 0.05)
        models[t] = m
    save_models(models, models_dir)


@pytest.fixture
def live_api(site_and_weather, tmp_path):
    """A real HTTP server on a free local port (the UI talks to it like in production)."""
    cfg = api_config(tmp_path)
    _tiny_surrogate(cfg.surrogate.models_dir)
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


def test_streamlit_page_gives_plan_within_a_minute(live_api, monkeypatch) -> None:
    """Acceptance: pick a location, submit the form, see a plan in under 60 s."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("POTATO_API_URL", live_api)
    monkeypatch.setenv("POTATO_UI_CONFIG", str(ROOT / "configs/ui.yaml"))
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=UI_DEADLINE_S)
    at.run()
    assert not at.exception
    at.selectbox[0].select_index(0).run()  # Al-Ghab preset
    at.slider[0].set_value(2)
    start = time.monotonic()
    at.button(key="FormSubmitter:conditions-Get my plan").click().run()
    elapsed = time.monotonic() - start
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    labels = [m.label for m in at.metric]
    assert "Expected profit" in labels
    assert any("Field calendar" in s.value for s in at.subheader)
    assert elapsed < UI_DEADLINE_S
