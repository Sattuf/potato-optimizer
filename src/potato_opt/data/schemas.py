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

TEXTURE_SUM_TOLERANCE_PCT = 5.0
# Fresh potato yield plausibility range (t/ha): from total crop failure-level yields
# to above the best commercial yields reported worldwide.
YIELD_RANGE_T_HA = (5.0, 80.0)  # SoilGrids predicts sand/silt/clay independently.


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


class FieldObservationSchema(pa.DataFrameModel):
    """One row per field-season: management applied and what was observed.

    The same schema is used for synthetic (twin) and, later, real field data.
    """

    field_id: Series[int] = pa.Field(unique=True, ge=0)
    year: Series[int] = pa.Field(ge=1981)
    planting_doy: Series[int] = pa.Field(ge=1, le=365)
    plant_density_per_ha: Series[float] = pa.Field(gt=0)
    smt_pct: Series[float] = pa.Field(ge=0, le=100, alias=r"^smt[1-4]_pct$", regex=True)
    n_kg_ha_dose: Series[float] = pa.Field(ge=0, alias=r"^n\d+_kg_ha$", regex=True)
    n_dap_dose: Series[int] = pa.Field(ge=0, alias=r"^n\d+_dap$", regex=True)
    date_planting: Series[pd.Timestamp]
    date_emergence: Series[pd.Timestamp]
    date_tuber_init: Series[pd.Timestamp]
    date_maturity: Series[pd.Timestamp]
    yield_t_ha: Series[float] = pa.Field(ge=YIELD_RANGE_T_HA[0], le=YIELD_RANGE_T_HA[1])
    biomass_t_ha: Series[float] = pa.Field(gt=0)
    irrigation_mm: Series[float] = pa.Field(ge=0)
    n_kg_ha: Series[float] = pa.Field(ge=0)

    class Config:
        """No missing values anywhere; coerce dtypes."""

        coerce = True

    @pa.dataframe_check
    @classmethod
    def stages_in_order(cls, df: pd.DataFrame) -> pd.Series[bool]:
        """Emergence after planting, tuber initiation after emergence, maturity last."""
        return (
            (df["date_emergence"] > df["date_planting"])
            & (df["date_tuber_init"] > df["date_emergence"])
            & (df["date_maturity"] > df["date_tuber_init"])
        )

    @pa.dataframe_check
    @classmethod
    def no_missing(cls, df: pd.DataFrame) -> bool:
        """No missing value in any column."""
        return not bool(df.isna().any().any())


class SurrogateSampleSchema(pa.DataFrameModel):
    """Training samples for the AquaCrop surrogate: inputs and AquaCrop outputs.

    Weather-block columns (``b<k>_<quantity>``) are checked with a regex because their
    number depends on ``n_blocks`` in the config.
    """

    source: Series[str] = pa.Field(isin=["uniform", "failure_region"])
    year: Series[int] = pa.Field(ge=1981)
    planting_doy: Series[float] = pa.Field(ge=1, le=365)
    plant_density_per_ha: Series[float] = pa.Field(gt=0)
    smt_pct: Series[float] = pa.Field(ge=0, le=100, alias=r"^smt[1-4]_pct$", regex=True)
    w_precip_mm: Series[float] = pa.Field(ge=0)
    w_et0_mm: Series[float] = pa.Field(ge=0)
    w_tmax_mean_c: Series[float] = pa.Field(ge=-90, le=60)
    w_tmin_mean_c: Series[float] = pa.Field(ge=-90, le=60)
    w_srad_mean: Series[float] = pa.Field(ge=0, le=45)
    block_sum: Series[float] = pa.Field(ge=0, alias=r"^b\d+_(p|e|g)$", regex=True)
    block_temp: Series[float] = pa.Field(ge=-90, le=60, alias=r"^b\d+_(tx|tn)$", regex=True)
    block_srad: Series[float] = pa.Field(ge=0, le=45, alias=r"^b\d+_s$", regex=True)
    yield_water_limited_t_ha: Series[float] = pa.Field(ge=0)
    irrigation_mm: Series[float] = pa.Field(ge=0)
    season_days: Series[float] = pa.Field(gt=0)

    class Config:
        """Coerce dtypes; no missing values (pandera default: not nullable)."""

        coerce = True
