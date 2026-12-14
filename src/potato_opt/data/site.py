"""A site ready for simulation: its configuration plus its validated soil profile."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from potato_opt.config import SiteConfig, load_site
from potato_opt.data.schemas import SoilSchema, WeatherSchema


@dataclass(frozen=True)
class Site:
    """Site configuration, soil profile and elevation."""

    config: SiteConfig
    soil: pd.DataFrame
    elevation_m: float


def load_site_data(site_path: str | Path, processed_dir: str | Path) -> tuple[Site, pd.DataFrame]:
    """Load a site config and its processed soil + weather files (validated again).

    Args:
        site_path: ``configs/sites/<name>.yaml``.
        processed_dir: Folder written by ``potato_opt.data.fetch``.

    Returns:
        The ``Site`` and the full daily weather DataFrame.
    """
    return load_processed(load_site(site_path), processed_dir)


def load_processed(config: SiteConfig, processed_dir: str | Path) -> tuple[Site, pd.DataFrame]:
    """Like ``load_site_data`` but for a ``SiteConfig`` already in memory."""
    folder = Path(processed_dir)
    soil = SoilSchema.validate(pd.read_parquet(folder / f"soil_{config.name}.parquet"))
    weather = WeatherSchema.validate(pd.read_parquet(folder / f"weather_{config.name}.parquet"))
    meta = json.loads((folder / f"{config.name}_meta.json").read_text(encoding="utf-8"))
    return Site(config=config, soil=soil, elevation_m=float(meta["elevation_m"])), weather
