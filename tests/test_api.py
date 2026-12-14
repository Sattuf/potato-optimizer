"""Task 10: the HTTP API — acceptance (send conditions, receive a plan) and hardening."""

import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from potato_opt.api.service import JobManager, haversine_km, site_config_for
from potato_opt.config import ApiConfig, load_yaml_model
from potato_opt.data.soil import NoSoilDataError
from tests_helpers import api_config, tiny_surrogate

ROOT = Path(__file__).resolve().parents[1]
AL_GHAB = {"lat": 35.60, "lon": 36.36}
POLL_TIMEOUT_S = 240


def wait_for(client: TestClient, job_id: str) -> dict:
    deadline = time.monotonic() + POLL_TIMEOUT_S
    while time.monotonic() < deadline:
        body = client.get(f"/jobs/{job_id}").json()
        if body["status"] in {"done", "failed"}:
            return body
        time.sleep(0.5)
    raise AssertionError("job did not finish")


def test_send_conditions_receive_plan(client_factory) -> None:
    """Acceptance: an automated client posts farm conditions and gets a full plan back."""
    client = client_factory()
    request = {
        **AL_GHAB,
        "objective": "mean_profit",
        "years": 2,
        "n_evals": 12,
        "limits": {"max_irrigation_mm": 600, "max_n_kg_ha": 200},
        "prices": {"potato_price_per_t": 260},
    }
    r = client.post("/optimize", json=request)
    assert r.status_code == 202
    job = wait_for(client, r.json()["job_id"])
    assert job["status"] == "done", job
    res = job["result"]
    plan = res["plan"]
    assert 40 <= plan["planting_doy"] <= 90
    assert len(plan["smt_pct"]) == 4
    assert plan["n_total_kg_ha"] <= 200 + 1e-6
    assert plan["expected_harvest_dap"] > 60
    ev = res["evaluation"]
    assert ev["years"] == [2015, 2016]
    assert ev["mean_yield_t_ha"] > 0
    assert res["optimizer_evaluator"] == "aquacrop"
    assert res["n_evals"] >= 12
    assert "irrigation method" in res["placeholders"]
    assert "prices" not in res["placeholders"]  # the request gave its own price


def _solve(client, **extra) -> dict:
    request = {**AL_GHAB, "years": 2, "n_evals": 12, **extra}
    r = client.post("/optimize", json=request)
    assert r.status_code == 202, r.text
    job = wait_for(client, r.json()["job_id"])
    assert job["status"] == "done", job
    return job["result"]


def test_lowest_cost_goal_meets_yield_targets(client_factory) -> None:
    """Cheapest plan that still counts as a success (targets given by the farmer)."""
    client = client_factory()
    res = _solve(
        client,
        objective="min_cost",
        targets={"min_mean_yield_t_ha": 20, "min_p10_yield_t_ha": 15},
    )
    assert res["objective"] == "min_cost"
    assert res["algorithm"] == "PSO"
    assert res["yield_targets"] == {"min_mean_yield_t_ha": 20, "min_p10_yield_t_ha": 15}
    ev = res["evaluation"]
    if res["feasible"]:
        assert ev["mean_yield_t_ha"] >= 20
        assert ev["p10_yield_t_ha"] >= 15
    assert "yield targets" not in res["placeholders"]  # the farmer gave their own


def test_impossible_target_is_reported_by_name(client_factory) -> None:
    res = _solve(
        client_factory(),
        objective="min_cost",
        targets={"min_mean_yield_t_ha": 140, "min_p10_yield_t_ha": 0},
    )
    assert res["feasible"] is False
    assert res["unmet"] == ["average yield target"]


def test_lowest_cost_goal_uses_configured_targets(client_factory) -> None:
    res = _solve(client_factory(), objective="min_cost")
    assert res["yield_targets"] == {"min_mean_yield_t_ha": 35, "min_p10_yield_t_ha": 25}
    assert "yield targets" in res["placeholders"]


def test_highest_yield_goal_keeps_near_best_yield(client_factory) -> None:
    """Highest yield, then the cheapest plan within 1 % of it (AquaCrop both times here)."""
    res = _solve(client_factory(), objective="max_yield")
    assert res["objective"] == "max_yield"
    best = res["best_yield_found_t_ha"]
    assert best is not None and best > 0
    assert res["evaluation"]["mean_yield_t_ha"] >= best * 0.99 - 1e-6
    assert res["yield_targets"] is None
    assert res["n_evals"] >= 12 + 6  # search + cost tie-break


def test_surrogate_used_near_its_site(client_factory, tmp_path) -> None:
    cfg = api_config(tmp_path)
    tiny_surrogate(cfg.surrogate.models_dir)
    client = client_factory(cfg=cfg)
    site = client.get("/sites/35.6/36.36").json()
    assert site["surrogate_available"] is True
    r = client.post("/optimize", json={**AL_GHAB, "years": 2, "n_evals": 40})
    job = wait_for(client, r.json()["job_id"])
    assert job["status"] == "done", job
    assert job["result"]["optimizer_evaluator"] == "surrogate"
    # the reported numbers come from AquaCrop, not from the surrogate's constant guess
    assert job["result"]["evaluation"]["mean_irrigation_mm"] != pytest.approx(400.0)


def test_site_summary(client_factory) -> None:
    r = client_factory().get("/sites/35.6/36.36")
    assert r.status_code == 200
    body = r.json()
    assert len(body["soil"]) == 6
    assert body["climate"]["first_year"] == 2015
    assert body["climate"]["mean_annual_precip_mm"] > 0
    assert body["surrogate_available"] is False


@pytest.mark.parametrize(
    "payload",
    [
        {"lat": 100, "lon": 36.36},
        {"lat": 35.6, "lon": 36.36, "years": 0},
        {"lat": 35.6, "lon": 36.36, "objective": "max_luck"},
        {"lat": 35.6, "lon": 36.36, "targets": {"min_mean_yield_t_ha": -1}},
        {"lat": 35.6, "lon": 36.36, "limits": {"max_n_kg_ha": -5}},
        {"lat": 35.6, "lon": 36.36, "prices": {"potato_price_per_t": 1e9}},
        {"lat": 35.6, "lon": 36.36, "secret_field": "DROP TABLE"},
        {"lat": "north", "lon": 36.36},
    ],
)
def test_invalid_requests_rejected_without_echo(client_factory, payload) -> None:
    r = client_factory().post("/optimize", json=payload)
    assert r.status_code == 422
    assert "DROP TABLE" not in r.text
    assert "1000000000" not in r.text
    assert set(r.json()) == {"detail"}


def test_path_parameters_validated(client_factory) -> None:
    client = client_factory()
    assert client.get("/sites/91/0").status_code == 422
    assert client.get("/sites/0/181").status_code == 422
    assert client.get("/jobs/not-a-uuid").status_code == 422
    r = client.get("/jobs/00000000-0000-4000-8000-000000000000")
    assert r.status_code == 404
    assert r.json() == {"detail": "unknown job id"}


def test_too_many_years_fails_with_safe_message(client_factory) -> None:
    client = client_factory()
    r = client.post("/optimize", json={**AL_GHAB, "years": 5, "n_evals": 10})
    job = wait_for(client, r.json()["job_id"])
    assert job["status"] == "failed"
    assert job["error"] == "only 2 complete years of weather are available here"


def test_budget_over_limit_refused(client_factory) -> None:
    client = client_factory()
    r = client.post("/optimize", json={**AL_GHAB, "years": 2, "n_evals": 5000})
    job = wait_for(client, r.json()["job_id"])
    assert job["status"] == "failed"
    assert "n_evals must be at most" in job["error"]


def test_body_size_limit(client_factory, tmp_path) -> None:
    client = client_factory(cfg=api_config(tmp_path, max_body_bytes=256))
    r = client.post(
        "/optimize", content=b"{" + b" " * 300 + b"}", headers={"content-type": "application/json"}
    )
    assert r.status_code == 413


def test_rate_limit(client_factory, tmp_path) -> None:
    cfg = api_config(tmp_path, rate_limit_per_minute=3, poll_rate_limit_per_minute=6)
    client = client_factory(cfg=cfg)
    codes = [client.get("/sites/35.6/36.36").status_code for _ in range(5)]
    assert codes == [200, 200, 200, 429, 429]
    # status polling has its own, larger budget: a UI waiting on a job is not blocked ...
    unknown = "/jobs/00000000-0000-4000-8000-000000000000"
    polls = [client.get(unknown).status_code for _ in range(8)]
    assert polls == [404] * 6 + [429, 429]  # ... but it is still limited
    assert client.get("/health").status_code == 200  # health checks are never limited


def test_internal_errors_are_hidden(client_factory) -> None:
    def broken(lat, lon):
        raise RuntimeError("secret detail C:/Users/admin/key.pem")

    client = client_factory(provider=broken)
    r = client.get("/sites/35.6/36.36")
    assert r.status_code == 500
    assert "secret" not in r.text
    assert r.json()["detail"] == "internal error"
    assert len(r.json()["error_id"]) == 12
    job = wait_for(client, client.post("/optimize", json=AL_GHAB).json()["job_id"])
    assert job["status"] == "failed"
    assert "secret" not in job["error"]
    assert job["error"].startswith("internal error (reference ")


def test_no_soil_is_a_clear_404(client_factory) -> None:
    def city(lat, lon):
        raise NoSoilDataError("SoilGrids returned null for clay at 0-5cm")

    r = client_factory(provider=city).get("/sites/35.13/36.75")
    assert r.status_code == 404
    assert "no soil data" in r.json()["detail"]
    assert "SoilGrids" not in r.text


def test_queue_is_bounded(client_factory, tmp_path) -> None:
    release = threading.Event()

    def slow(lat, lon):
        release.wait(30)
        raise NoSoilDataError("x")

    jobs = JobManager(max_active=1, max_queued=0, max_stored=10)
    client = client_factory(provider=slow, jobs=jobs)
    assert client.post("/optimize", json=AL_GHAB).status_code == 202
    r = client.post("/optimize", json=AL_GHAB)
    assert r.status_code == 503
    assert "busy" in r.json()["detail"]
    release.set()


def test_security_headers(client_factory) -> None:
    r = client_factory().get("/health")
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-frame-options"] == "DENY"
    assert "access-control-allow-origin" not in r.headers


def test_site_names_and_distance() -> None:
    cfg = load_yaml_model(ROOT / "configs/api.yaml", ApiConfig)
    assert site_config_for(cfg, -12.5, 36.36).name == "pt_m12d50_p36d36"
    assert haversine_km(35.6, 36.36, 35.6, 36.36) == 0
    assert haversine_km(35.6, 36.36, 35.7, 36.36) == pytest.approx(11.1, abs=0.1)
