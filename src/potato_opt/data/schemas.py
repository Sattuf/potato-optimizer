"""pandera schemas: every dataset must pass these before it is used.

Bounds are physical plausibility limits, not agronomic assumptions:
* air temperature within the world records (-89.2 C, Vostok; 56.7 C, Death Valley),
* relative humidity 0-100 %,
* daily shortwave radiation below the top-of-atmosphere maximum (~45 MJ m-2 day-1),
* precipitation below the world 24-h record (1825 mm, La Reunion).
They catch unit errors (e.g. Kelvin instead of Celsius) and corrupted files.
"""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
from pandera.typing import Series

TEXTURE_SUM_TOLERANCE_PCT = 5.0  # SoilGrids predicts sand/silt/clay independently.


class WeatherSchema(pa.DataFrameModel):
    """Daily weather for one site, ready for AquaCrop."""

    date: Series[pd.Timestamp] = pa.Field(unique=True, nullable=False)
    tmax_c: Series[float] = pa.Field(ge=-90, le=60, nullable=False)
    tmin_c: Series[float] = pa.Field(ge=-90, le=60, nullable=False)
    rh_pct: Series[float] = pa.Field(ge=0, le=100, nullable=False)
    wind2m_m_s: Series[float] = pa.Field(ge=0, le=60, nullable=False)
    srad_mj_m2_day: Series[float] = pa.Field(ge=0, le=45, nullable=False)
    precip_mm: Series[float] = pa.Field(ge=0, le=1825, nullable=False)
    et0_mm: Series[float] = pa.Field(ge=0, le=30, nullable=False)

    class Config:
        """Reject unexpected columns and coerce dtypes."""

        strict = True
        coerce = True

    @pa.dataframe_check
    @classmethod
    def tmax_not_below_tmin(cls, df: pd.DataFrame) -> pd.Series[bool]:
        """Daily maximum temperature must be >= the minimum."""
        return df["tmax_c"] >= df["tmin_c"]

    @pa.dataframe_check
    @classmethod
    def consecutive_days(cls, df: pd.DataFrame) -> bool:
        """Dates must be sorted with no missing day."""
        steps = df["date"].diff().dropna()
        return bool((steps == pd.Timedelta(days=1)).all())


class SoilSchema(pa.DataFrameModel):
    """Soil profile, one row per depth interval, top to bottom."""

    depth_top_cm: Series[int] = pa.Field(ge=0, nullable=False)
    depth_bottom_cm: Series[int] = pa.Field(gt=0, nullable=False)
    bdod_kg_dm3: Series[float] = pa.Field(gt=0, le=2.65, nullable=False)  # <= quartz density
    clay_pct: Series[float] = pa.Field(ge=0, le=100, nullable=False)
    sand_pct: Series[float] = pa.Field(ge=0, le=100, nullable=False)
    silt_pct: Series[float] = pa.Field(ge=0, le=100, nullable=False)
    soc_g_kg: Series[float] = pa.Field(ge=0, le=1000, nullable=False)

    class Config:
        """Reject unexpected columns and coerce dtypes."""

        strict = True
        coerce = True

    @pa.dataframe_check
    @classmethod
    def texture_sums_to_100(cls, df: pd.DataFrame) -> pd.Series[bool]:
        """Sand + silt + clay must be close to 100 %."""
        total = df["sand_pct"] + df["silt_pct"] + df["clay_pct"]
        return (total - 100).abs() <= TEXTURE_SUM_TOLERANCE_PCT

    @pa.dataframe_check
    @classmethod
    def layers_contiguous(cls, df: pd.DataFrame) -> bool:
        """Each layer starts where the previous one ends, beginning at the surface."""
        top = df["depth_top_cm"].to_numpy()
        bottom = df["depth_bottom_cm"].to_numpy()
        return bool(top[0] == 0 and (bottom > top).all() and (top[1:] == bottom[:-1]).all())
