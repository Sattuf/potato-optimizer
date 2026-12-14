"""Historical daily weather from NASA POWER, cleaning, and FAO-56 reference ET.

AquaCrop needs daily Tmin, Tmax, rain and reference evapotranspiration (ET0). NASA POWER
does not provide ET0, so it is computed with the FAO-56 Penman-Monteith equation
(Allen et al., 1998, FAO Irrigation and Drainage Paper 56). All constants below are the
published FAO-56 constants, cited by equation number.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import numpy.typing as npt
import pandas as pd

from potato_opt.data.http import cached_get_json

FloatArray = npt.NDArray[np.float64]

POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"

# NASA POWER parameter name -> our column name (units in the column name).
POWER_PARAMETERS: dict[str, str] = {
    "T2M_MAX": "tmax_c",
    "T2M_MIN": "tmin_c",
    "RH2M": "rh_pct",
    "WS2M": "wind2m_m_s",
    "ALLSKY_SFC_SW_DWN": "srad_mj_m2_day",
    "PRECTOTCORR": "precip_mm",
}
WEATHER_COLUMNS = ["date", *POWER_PARAMETERS.values()]

# FAO-56 constants.
SOLAR_CONSTANT_MJ_M2_MIN = 0.0820  # Gsc, eq. 21
STEFAN_BOLTZMANN_MJ_K4_M2_DAY = 4.903e-9  # sigma, eq. 39
ALBEDO_REFERENCE_GRASS = 0.23  # eq. 38


class WeatherQualityError(ValueError):
    """Raised when weather data has gaps too long to fill safely."""


def year_window(
    start_year: int, end_year: int, quick_years: int, *, quick: bool
) -> tuple[date, date]:
    """Return the date range to download; quick mode keeps only the last ``quick_years``."""
    first = max(start_year, end_year - quick_years + 1) if quick else start_year
    return date(first, 1, 1), date(end_year, 12, 31)


def fetch_power(
    client: httpx.Client,
    lat: float,
    lon: float,
    start: date,
    end: date,
    cache_dir: Path,
) -> dict[str, Any]:
    """Download (or read from cache) daily NASA POWER data for one point."""
    params = {
        "parameters": ",".join(POWER_PARAMETERS),
        "community": "AG",
        "latitude": lat,
        "longitude": lon,
        "start": start.strftime("%Y%m%d"),
        "end": end.strftime("%Y%m%d"),
        "format": "JSON",
    }
    return cached_get_json(client, POWER_URL, params, cache_dir)


def parse_power(payload: dict[str, Any]) -> tuple[pd.DataFrame, float]:
    """Convert a NASA POWER JSON response into a tidy daily DataFrame.

    Fill values (``header.fill_value``, -999) become NaN so cleaning can handle them.

    Returns:
        The DataFrame (columns ``WEATHER_COLUMNS``) and the site elevation in metres
        reported by POWER.
    """
    fill = float(payload["header"]["fill_value"])
    series = payload["properties"]["parameter"]
    frame = pd.DataFrame(
        {col: pd.Series(series[name], dtype="float64") for name, col in POWER_PARAMETERS.items()}
    )
    frame = frame.replace(fill, np.nan)
    frame.index = pd.to_datetime(frame.index, format="%Y%m%d")
    frame = frame.sort_index().rename_axis("date").reset_index()
    elevation = float(payload["geometry"]["coordinates"][2])
    return frame[WEATHER_COLUMNS], elevation


def clean_weather(df: pd.DataFrame, max_gap_days: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fill short gaps and refuse long ones.

    * Temperature, humidity, wind, radiation: linear interpolation over gaps of at most
      ``max_gap_days`` consecutive days.
    * Precipitation: a missing day is set to 0 (we never invent rain); the count is reported.

    Returns:
        The cleaned copy and a report of how many values were filled per column.

    Raises:
        WeatherQualityError: If a gap longer than ``max_gap_days`` remains.
    """
    out = df.copy()
    report: dict[str, Any] = {"interpolated_values": {}, "precip_missing_set_to_zero": 0}
    for col in WEATHER_COLUMNS[1:]:
        missing = int(out[col].isna().sum())
        if col == "precip_mm":
            out[col] = out[col].fillna(0.0)
            report["precip_missing_set_to_zero"] = missing
            continue
        if missing == 0:
            report["interpolated_values"][col] = 0
            continue
        longest = int(out[col].isna().astype(int).groupby(out[col].notna().cumsum()).sum().max())
        if longest > max_gap_days:
            msg = f"{col}: gap of {longest} days exceeds max_gap_days={max_gap_days}"
            raise WeatherQualityError(msg)
        out[col] = out[col].interpolate(method="linear", limit_direction="both")
        report["interpolated_values"][col] = missing
    return out, report


def saturation_vapour_pressure(t_c: FloatArray) -> FloatArray:
    """FAO-56 eq. 11: saturation vapour pressure e°(T) in kPa."""
    return np.asarray(0.6108 * np.exp(17.27 * t_c / (t_c + 237.3)), dtype=np.float64)


def extraterrestrial_radiation(
    lat_deg: FloatArray, day_of_year: npt.NDArray[np.int_]
) -> FloatArray:
    """FAO-56 eqs. 21-25: daily extraterrestrial radiation Ra in MJ m-2 day-1."""
    phi = np.radians(lat_deg)
    j = day_of_year.astype(np.float64)
    dr = 1 + 0.033 * np.cos(2 * np.pi * j / 365)
    delta = 0.409 * np.sin(2 * np.pi * j / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0))
    ra = (
        (24 * 60 / np.pi)
        * SOLAR_CONSTANT_MJ_M2_MIN
        * dr
        * (ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws))
    )
    return np.asarray(ra, dtype=np.float64)


def et0_penman_monteith(
    *,
    tmax_c: FloatArray,
    tmin_c: FloatArray,
    ea_kpa: FloatArray,
    wind2m_m_s: FloatArray,
    srad_mj_m2_day: FloatArray,
    lat_deg: float,
    elevation_m: float,
    day_of_year: npt.NDArray[np.int_],
) -> FloatArray:
    """FAO-56 eq. 6: daily grass reference evapotranspiration ET0 in mm/day.

    Soil heat flux G is taken as 0 for daily steps (FAO-56 eq. 42).
    """
    t_mean = (tmax_c + tmin_c) / 2
    es = (saturation_vapour_pressure(tmax_c) + saturation_vapour_pressure(tmin_c)) / 2  # eq. 12
    slope = 4098 * saturation_vapour_pressure(t_mean) / (t_mean + 237.3) ** 2  # eq. 13
    pressure = 101.3 * ((293 - 0.0065 * elevation_m) / 293) ** 5.26  # eq. 7
    gamma = 0.000665 * pressure  # eq. 8
    ra = extraterrestrial_radiation(np.full_like(tmax_c, lat_deg), day_of_year)
    rso = (0.75 + 2e-5 * elevation_m) * ra  # eq. 37
    rns = (1 - ALBEDO_REFERENCE_GRASS) * srad_mj_m2_day  # eq. 38
    rel_shortwave = np.clip(srad_mj_m2_day / rso, 0.0, 1.0)
    tk4 = ((tmax_c + 273.16) ** 4 + (tmin_c + 273.16) ** 4) / 2
    rnl = (
        STEFAN_BOLTZMANN_MJ_K4_M2_DAY
        * tk4
        * (0.34 - 0.14 * np.sqrt(ea_kpa))
        * (1.35 * rel_shortwave - 0.35)
    )  # eq. 39
    rn = rns - rnl  # eq. 40
    numerator = 0.408 * slope * rn + gamma * (900 / (t_mean + 273)) * wind2m_m_s * (es - ea_kpa)
    denominator = slope + gamma * (1 + 0.34 * wind2m_m_s)
    return np.asarray(np.maximum(numerator / denominator, 0.0), dtype=np.float64)


def add_et0(df: pd.DataFrame, lat_deg: float, elevation_m: float) -> pd.DataFrame:
    """Return a copy of ``df`` with an ``et0_mm`` column.

    Actual vapour pressure comes from mean relative humidity (FAO-56 eq. 19), the
    option FAO-56 gives when only RH mean is available, which is what POWER provides.
    """
    out = df.copy()
    tmax = out["tmax_c"].to_numpy(dtype=np.float64)
    tmin = out["tmin_c"].to_numpy(dtype=np.float64)
    es = (saturation_vapour_pressure(tmax) + saturation_vapour_pressure(tmin)) / 2
    ea = out["rh_pct"].to_numpy(dtype=np.float64) / 100 * es
    out["et0_mm"] = et0_penman_monteith(
        tmax_c=tmax,
        tmin_c=tmin,
        ea_kpa=ea,
        wind2m_m_s=out["wind2m_m_s"].to_numpy(dtype=np.float64),
        srad_mj_m2_day=out["srad_mj_m2_day"].to_numpy(dtype=np.float64),
        lat_deg=lat_deg,
        elevation_m=elevation_m,
        day_of_year=pd.DatetimeIndex(out["date"]).day_of_year.to_numpy(),
    )
    return out
