"""Nitrogen yield factor (Mitscherlich response, see docs/adr/0001-nitrogen-response.md)."""

from __future__ import annotations

import math
from collections.abc import Iterable

from potato_opt.config import NitrogenConfig
from potato_opt.sim.models import NDose


def timing_efficiency(dap: int, cfg: NitrogenConfig) -> float:
    """Share of a dose applied ``dap`` days after planting that the crop can use."""
    for step in cfg.timing_efficiency:
        if dap <= step.until_dap:
            return step.efficiency
    return 0.0


def effective_nitrogen(doses: Iterable[NDose], cfg: NitrogenConfig, season_days: int) -> float:
    """Soil supply plus the usable part of each dose applied before harvest (kg/ha)."""
    applied = sum(
        d.amount_kg_ha * timing_efficiency(d.dap, cfg) for d in doses if d.dap <= season_days
    )
    return cfg.soil_supply_kg_ha + applied


def n_yield_factor(effective_n_kg_ha: float, cfg: NitrogenConfig) -> float:
    """Mitscherlich factor in (0, 1]: ``1 - exp(-c * N_eff)``."""
    return 1.0 - math.exp(-cfg.response_rate_per_kg * effective_n_kg_ha)
