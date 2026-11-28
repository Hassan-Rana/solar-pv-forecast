"""PV system: irradiance + weather → AC power, step by step.

    weather (GHI, DNI, DHI, air temperature, wind)
      → sun position for the middle of each hour (Open-Meteo hourly values are averages of the
        preceding hour)
      → plane-of-array irradiance on the tilted panel (Hay–Davies) with reflection losses (IAM)
      → cell temperature (Faiman model, cooled by wind)
      → DC power with the temperature coefficient
      → system losses (soiling, wiring, mismatch) and inverter efficiency, clipped at the
        inverter's AC rating
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .solar import clear_sky_ghi, extraterrestrial, iam_ashrae, poa_irradiance, solar_position


@dataclass(frozen=True)
class Site:
    name: str = "Debrecen rooftop"
    lat: float = 47.5316
    lon: float = 21.6273
    timezone: str = "Europe/Budapest"
    kwp: float = 6.0             # DC nameplate
    inverter_kw: float = 5.0     # AC limit
    tilt: float = 35.0
    azimuth: float = 180.0       # south
    gamma: float = -0.0037       # power temperature coefficient per °C (mono-Si)
    losses: float = 0.12         # soiling, wiring, mismatch, availability
    inverter_eff: float = 0.965
    u0: float = 25.0             # Faiman heat-loss coefficients
    u1: float = 6.84


SITE = Site()


def geometry(index_local: pd.DatetimeIndex, site: Site = SITE) -> pd.DataFrame:
    """Sun position at the middle of each hourly interval (values are preceding-hour averages)."""
    utc = index_local.tz_convert("UTC") if index_local.tz is not None else index_local.tz_localize(site.timezone).tz_convert("UTC")
    mid = (utc - pd.Timedelta(minutes=30)).tz_localize(None)
    pos = solar_position(pd.DatetimeIndex(mid), site.lat, site.lon)
    pos.index = index_local
    pos["dni_extra"] = extraterrestrial(pd.DatetimeIndex(mid))
    pos["ghi_clear"] = clear_sky_ghi(pos["zenith"].values)
    return pos


def ac_power(weather: pd.DataFrame, site: Site = SITE, geo: pd.DataFrame | None = None) -> pd.DataFrame:
    """weather columns: ghi, dni, dhi, temp, wind (W/m², °C, km/h). Returns kW AC and intermediates."""
    geo = geometry(weather.index, site) if geo is None else geo
    poa = poa_irradiance(weather["ghi"].values, weather["dni"].values, weather["dhi"].values,
                         geo["zenith"].values, geo["azimuth"].values, site.tilt, site.azimuth,
                         geo["dni_extra"].values)
    eff_irr = poa["poa_beam"] * iam_ashrae(poa["aoi"]) + poa["poa_diffuse"]
    wind_ms = weather["wind"].values / 3.6 * 0.75          # 10 m wind → roughly panel height
    t_cell = weather["temp"].values + poa["poa"] / (site.u0 + site.u1 * wind_ms)
    dc = site.kwp * eff_irr / 1000.0 * (1 + site.gamma * (t_cell - 25.0)) * (1 - site.losses)
    ac = np.clip(dc * site.inverter_eff, 0, site.inverter_kw)
    return pd.DataFrame({"poa": poa["poa"], "t_cell": t_cell, "dc_kw": np.maximum(dc, 0), "ac_kw": ac},
                        index=weather.index)
