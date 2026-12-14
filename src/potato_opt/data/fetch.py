"""Command line: download, clean, validate and save weather + soil for one site.

Usage::

    python -m potato_opt.data.fetch --site configs/sites/al_ghab.yaml --quick   # 3 years
    python -m potato_opt.data.fetch --site configs/sites/al_ghab.yaml --full    # 30 years

Outputs (in ``--out``, default ``data/processed``)::

    weather_<site>.parquet, soil_<site>.parquet, <site>_meta.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from potato_opt import __version__
from potato_opt.config import SiteConfig, load_site
from potato_opt.data import soil as soil_mod
from potato_opt.data import weather as weather_mod
from potato_opt.data.schemas import SoilSchema, WeatherSchema

DEFAULT_OUT = Path("data/processed")
DEFAULT_CACHE = Path("data/raw/cache")
HTTP_TIMEOUT_S = 120.0


@dataclass(frozen=True)
class FetchedData:
    """Validated weather and soil for one point, plus provenance."""

    weather: pd.DataFrame
    soil: pd.DataFrame
    elevation_m: float
    cleaning_report: dict[str, Any]


def fetch_site_data(
    site: SiteConfig,
    *,
    cache_dir: Path = DEFAULT_CACHE,
    quick: bool = False,
    client: httpx.Client | None = None,
) -> FetchedData:
    """Download, clean and validate weather and soil for ``site`` (nothing written to disk).

    Args:
        site: Site configuration (any coordinates; the API builds one per request).
        cache_dir: Folder for raw API responses (re-runs do not hit the network).
        quick: Only the last ``weather.quick_years`` years.
        client: Optional httpx client (tests inject a mock transport).

    Returns:
        Weather and soil that passed their pandera schemas.
    """
    own_client = client is None
    http = client or httpx.Client(timeout=HTTP_TIMEOUT_S)
    try:
        start, end = weather_mod.year_window(
            site.weather.start_year, site.weather.end_year, site.weather.quick_years, quick=quick
        )
        power = weather_mod.fetch_power(http, site.lat, site.lon, start, end, cache_dir)
        soilgrids = soil_mod.fetch_soilgrids(
            http, site.lat, site.lon, site.soil.properties, site.soil.depths, cache_dir
        )
    finally:
        if own_client:
            http.close()

    raw_weather, elevation = weather_mod.parse_power(power)
    clean, report = weather_mod.clean_weather(raw_weather, site.weather.max_gap_days)
    weather = WeatherSchema.validate(weather_mod.add_et0(clean, site.lat, elevation))
    soil = SoilSchema.validate(soil_mod.parse_soilgrids(soilgrids))
    return FetchedData(weather=weather, soil=soil, elevation_m=elevation, cleaning_report=report)


def fetch_site(
    site_path: str | Path,
    *,
    out_dir: Path = DEFAULT_OUT,
    cache_dir: Path = DEFAULT_CACHE,
    quick: bool = False,
    client: httpx.Client | None = None,
) -> dict[str, Path]:
    """Download, clean, validate and save weather and soil data for one site.

    Args:
        site_path: Path to ``configs/sites/<name>.yaml``.
        out_dir: Folder for the Parquet files and metadata.
        cache_dir: Folder for raw API responses (re-runs do not hit the network).
        quick: Only the last ``weather.quick_years`` years (for weak local machines).
        client: Optional httpx client (tests inject a mock transport).

    Returns:
        Paths of the written ``weather``, ``soil`` and ``meta`` files.
    """
    return save_site_data(
        load_site(site_path), out_dir=out_dir, cache_dir=cache_dir, quick=quick, client=client
    )


def save_site_data(
    site: SiteConfig,
    *,
    out_dir: Path = DEFAULT_OUT,
    cache_dir: Path = DEFAULT_CACHE,
    quick: bool = False,
    client: httpx.Client | None = None,
) -> dict[str, Path]:
    """Like ``fetch_site`` but for a ``SiteConfig`` already in memory."""
    data = fetch_site_data(site, cache_dir=cache_dir, quick=quick, client=client)
    weather, soil = data.weather, data.soil

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "weather": out_dir / f"weather_{site.name}.parquet",
        "soil": out_dir / f"soil_{site.name}.parquet",
        "meta": out_dir / f"{site.name}_meta.json",
    }
    weather.to_parquet(paths["weather"], index=False)
    soil.to_parquet(paths["soil"], index=False)
    meta = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "potato_opt_version": __version__,
        "site": site.model_dump(),
        "elevation_m": data.elevation_m,
        "weather": {
            "source": "NASA POWER daily point API, community AG",
            "start": str(weather["date"].min().date()),
            "end": str(weather["date"].max().date()),
            "rows": len(weather),
            "cleaning": data.cleaning_report,
            "et0": "FAO-56 Penman-Monteith, ea from RH mean (eq. 19)",
        },
        "soil": {"source": "ISRIC SoilGrids v2.0 mean", "layers": len(soil)},
    }
    paths["meta"].write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return paths


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m potato_opt.data.fetch``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--site", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="last few years only (default)")
    mode.add_argument("--full", action="store_true", help="the full configured period")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args(argv)
    paths = fetch_site(args.site, out_dir=args.out, cache_dir=args.cache, quick=not args.full)
    for kind, path in paths.items():
        print(f"{kind}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
