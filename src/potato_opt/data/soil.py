"""Soil profile from ISRIC SoilGrids v2.0 (250 m global soil maps)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from potato_opt.data.http import cached_get_json

SOILGRIDS_URL = "https://rest.isric.org/soilgrids/v2.0/properties/query"

# SoilGrids property -> our column name (target units, from the API's own unit_measure).
SOIL_COLUMNS: dict[str, str] = {
    "bdod": "bdod_kg_dm3",
    "clay": "clay_pct",
    "sand": "sand_pct",
    "silt": "silt_pct",
    "soc": "soc_g_kg",
}


class NoSoilDataError(ValueError):
    """Raised when SoilGrids has no value for the point (urban area, water, rock)."""


def fetch_soilgrids(
    client: httpx.Client,
    lat: float,
    lon: float,
    properties: list[str],
    depths: list[str],
    cache_dir: Path,
) -> dict[str, Any]:
    """Download (or read from cache) the mean SoilGrids prediction at one point."""
    params: dict[str, Any] = {
        "lon": lon,
        "lat": lat,
        "property": properties,
        "depth": depths,
        "value": "mean",
    }
    return cached_get_json(client, SOILGRIDS_URL, params, cache_dir, backoff_s=15.0)


def parse_soilgrids(payload: dict[str, Any]) -> pd.DataFrame:
    """Convert a SoilGrids response into one row per depth interval.

    Mapped integer values are divided by the ``d_factor`` given in the response
    (e.g. clay g/kg / 10 -> %), so no conversion factor is hard-coded here.

    Raises:
        NoSoilDataError: If any requested value is null at this point.
    """
    rows: dict[tuple[int, int], dict[str, float]] = {}
    for layer in payload["properties"]["layers"]:
        name = layer["name"]
        if name not in SOIL_COLUMNS:
            continue
        factor = float(layer["unit_measure"]["d_factor"])
        for depth in layer["depths"]:
            value = depth["values"]["mean"]
            if value is None:
                msg = (
                    f"SoilGrids has no '{name}' value at {depth['label']} for this point; "
                    "move the site coordinates onto farmland"
                )
                raise NoSoilDataError(msg)
            key = (int(depth["range"]["top_depth"]), int(depth["range"]["bottom_depth"]))
            rows.setdefault(key, {})[SOIL_COLUMNS[name]] = value / factor
    frame = pd.DataFrame(
        [
            {"depth_top_cm": top, "depth_bottom_cm": bottom, **vals}
            for (top, bottom), vals in rows.items()
        ]
    )
    return frame.sort_values("depth_top_cm").reset_index(drop=True)
