"""Typed configuration models loaded from ``configs/*.yaml``.

Every number that describes the real world (sites, cultivars, prices, variable bounds)
lives in YAML files and is read through these pydantic models, never hard-coded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ModelT = TypeVar("ModelT", bound=BaseModel)


class StrictModel(BaseModel):
    """Base model that rejects unknown keys and is immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class WeatherSource(StrictModel):
    """Where and how much historical weather to download for a site."""

    source: Literal["nasa_power"]
    start_year: int = Field(ge=1981)
    end_year: int
    quick_years: int = Field(ge=1)
    max_gap_days: int = Field(ge=0)

    @model_validator(mode="after")
    def _check_years(self) -> WeatherSource:
        if self.end_year < self.start_year:
            msg = "end_year must be >= start_year"
            raise ValueError(msg)
        return self


class SoilSource(StrictModel):
    """Which SoilGrids properties and depth intervals to download."""

    source: Literal["soilgrids"]
    properties: list[str] = Field(min_length=1)
    depths: list[str] = Field(min_length=1)


class SiteConfig(StrictModel):
    """A farm location plus its data-source settings."""

    name: str = Field(pattern=r"^[a-z0-9_]+$")
    placeholder: bool
    description: str = ""
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    weather: WeatherSource
    soil: SoilSource


def load_yaml_model(path: str | Path, model: type[ModelT]) -> ModelT:
    """Read a YAML file and validate it into ``model``.

    Args:
        path: Path to the YAML file.
        model: The pydantic model class to validate against.

    Returns:
        A validated, immutable model instance.
    """
    with Path(path).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return model.model_validate(raw)


def load_site(path: str | Path) -> SiteConfig:
    """Load a site configuration from ``configs/sites/<name>.yaml``."""
    return load_yaml_model(path, SiteConfig)
