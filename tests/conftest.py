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
