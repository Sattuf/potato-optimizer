import math
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import pandera.errors
import pytest

from potato_opt.data import weather as w
from potato_opt.data.schemas import WeatherSchema


def test_parse_power_columns_and_values(power_payload: dict[str, Any]) -> None:
    df, elevation = w.parse_power(power_payload)
    assert list(df.columns) == [
        "date",
        "tmax_c",
        "tmin_c",
        "rh_pct",
        "wind2m_m_s",
        "srad_mj_m2_day",
        "precip_mm",
    ]
    assert len(df) == 10
    assert df["date"].iloc[0] == pd.Timestamp("2023-01-01")
    assert elevation > 0
    raw_first = power_payload["properties"]["parameter"]["T2M_MAX"]["20230101"]
    assert df["tmax_c"].iloc[0] == pytest.approx(raw_first)


def test_parse_power_fill_value_becomes_nan(power_payload: dict[str, Any]) -> None:
    fill = power_payload["header"]["fill_value"]
    power_payload["properties"]["parameter"]["RH2M"]["20230103"] = fill
    df, _ = w.parse_power(power_payload)
    assert math.isnan(df.loc[2, "rh_pct"])


def test_extraterrestrial_radiation_fao56_example8() -> None:
    # FAO-56 Example 8: 20 deg S on 3 September (day 246) -> Ra = 32.2 MJ m-2 day-1.
    ra = w.extraterrestrial_radiation(np.array([-20.0]), np.array([246]))
    assert ra[0] == pytest.approx(32.2, abs=0.1)


def test_et0_penman_monteith_fao56_example18() -> None:
    # FAO-56 Example 18: Brussels, 6 July (day 187), lat 50.8 N, z = 100 m.
    et0 = w.et0_penman_monteith(
        tmax_c=np.array([21.5]),
        tmin_c=np.array([12.3]),
        ea_kpa=np.array([1.409]),
        wind2m_m_s=np.array([2.078]),
        srad_mj_m2_day=np.array([22.07]),
        lat_deg=50.8,
        elevation_m=100.0,
        day_of_year=np.array([187]),
    )
    assert et0[0] == pytest.approx(3.9, abs=0.1)


def _clean_frame(n: int = 10) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "tmax_c": np.linspace(15, 20, n),
            "tmin_c": np.linspace(2, 6, n),
            "rh_pct": np.full(n, 60.0),
            "wind2m_m_s": np.full(n, 2.0),
            "srad_mj_m2_day": np.full(n, 12.0),
            "precip_mm": np.zeros(n),
        }
    )


def test_clean_interpolates_short_gaps() -> None:
    df = _clean_frame()
    df.loc[3:4, "tmax_c"] = np.nan
    out, report = w.clean_weather(df, max_gap_days=3)
    assert not out.isna().any().any()
    assert report["interpolated_values"]["tmax_c"] == 2


def test_clean_rejects_long_gaps() -> None:
    df = _clean_frame()
    df.loc[2:7, "srad_mj_m2_day"] = np.nan
    with pytest.raises(w.WeatherQualityError):
        w.clean_weather(df, max_gap_days=3)


def test_clean_precip_gap_is_not_invented_as_rain() -> None:
    df = _clean_frame()
    df.loc[4, "precip_mm"] = np.nan
    out, _ = w.clean_weather(df, max_gap_days=3)
    assert out.loc[4, "precip_mm"] == 0.0


def test_add_et0_and_schema_pass(power_payload: dict[str, Any]) -> None:
    df, elevation = w.parse_power(power_payload)
    out = w.add_et0(df, lat_deg=35.6, elevation_m=elevation)
    validated = WeatherSchema.validate(out)
    assert (validated["et0_mm"] > 0).all()


def _valid_weather() -> pd.DataFrame:
    df = _clean_frame()
    return w.add_et0(df, lat_deg=35.6, elevation_m=100.0)


def test_schema_rejects_missing_values() -> None:
    df = _valid_weather()
    df.loc[0, "tmin_c"] = np.nan
    with pytest.raises(pandera.errors.SchemaError):
        WeatherSchema.validate(df)


def test_schema_rejects_tmax_below_tmin() -> None:
    df = _valid_weather()
    df.loc[1, "tmax_c"] = df.loc[1, "tmin_c"] - 1
    with pytest.raises(pandera.errors.SchemaError):
        WeatherSchema.validate(df)


def test_schema_rejects_date_gap() -> None:
    df = _valid_weather().drop(index=5).reset_index(drop=True)
    with pytest.raises(pandera.errors.SchemaError):
        WeatherSchema.validate(df)


def test_year_window_quick_mode() -> None:
    assert w.year_window(1995, 2024, quick_years=3, quick=True) == (
        date(2022, 1, 1),
        date(2024, 12, 31),
    )
    assert w.year_window(1995, 2024, quick_years=3, quick=False) == (
        date(1995, 1, 1),
        date(2024, 12, 31),
    )
