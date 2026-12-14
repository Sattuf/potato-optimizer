"""Shared pytest fixtures."""

import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"


@pytest.fixture
def root() -> Path:
    return ROOT


@pytest.fixture
def power_payload() -> dict[str, Any]:
    """Real NASA POWER response, Al-Ghab, 2023-01-01..10."""
    return json.loads((FIXTURES / "power_alghab_2023-01-01_10.json").read_text(encoding="utf-8"))


@pytest.fixture
def soil_payload() -> dict[str, Any]:
    """Real SoilGrids v2.0 response, Al-Ghab, six standard depths."""
    return json.loads((FIXTURES / "soilgrids_alghab.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def site_and_weather():  # -> tuple[Site, pd.DataFrame]
    """Real Al-Ghab soil and 2015-2016 weather (committed CSV fixtures)."""
    import pandas as pd

    from potato_opt.config import load_site
    from potato_opt.data.schemas import SoilSchema, WeatherSchema
    from potato_opt.data.site import Site

    soil = SoilSchema.validate(pd.read_csv(FIXTURES / "soil_al_ghab.csv"))
    weather = WeatherSchema.validate(
        pd.read_csv(FIXTURES / "weather_al_ghab_2015_2016.csv", parse_dates=["date"])
    )
    config = load_site(ROOT / "configs/sites/al_ghab.yaml")
    return Site(config=config, soil=soil, elevation_m=0.0), weather


@pytest.fixture(scope="session")
def cultivar():
    from potato_opt.config import load_cultivar

    return load_cultivar(ROOT / "configs/cultivars/potato_local.yaml")


@pytest.fixture
def client_factory(site_and_weather, tmp_path):
    clients = []

    def make(provider=None, cfg=None, jobs=None):
        from fastapi.testclient import TestClient

        from potato_opt.api.main import create_app
        from tests_helpers import api_config

        cfg = cfg or api_config(tmp_path)
        app = create_app(
            cfg, site_provider=provider or (lambda lat, lon: site_and_weather), jobs=jobs
        )
        c = TestClient(app, raise_server_exceptions=False)
        c.__enter__()
        clients.append(c)
        return c

    yield make
    for c in clients:
        c.__exit__(None, None, None)
