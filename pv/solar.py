"""Solar geometry, clear-sky irradiance and transposition to a tilted panel.

All functions are vectorised over pandas DatetimeIndex values in **UTC**.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def solar_position(times_utc: pd.DatetimeIndex, lat: float, lon: float) -> pd.DataFrame:
    """NOAA solar position algorithm (accuracy ~0.01°), returns zenith and azimuth in degrees."""
    t = pd.DatetimeIndex(times_utc)
    jd = t.to_julian_date().values
    jc = (jd - 2451545.0) / 36525.0
    l0 = np.mod(280.46646 + jc * (36000.76983 + jc * 0.0003032), 360)
    m = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    e = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)
    mr = np.radians(m)
    c = (np.sin(mr) * (1.914602 - jc * (0.004817 + 0.000014 * jc)) + np.sin(2 * mr) * (0.019993 - 0.000101 * jc)
         + np.sin(3 * mr) * 0.000289)
    true_long = l0 + c
    omega = 125.04 - 1934.136 * jc
    app_long = true_long - 0.00569 - 0.00478 * np.sin(np.radians(omega))
    eps0 = 23 + (26 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60) / 60
    eps = np.radians(eps0 + 0.00256 * np.cos(np.radians(omega)))
    decl = np.arcsin(np.sin(eps) * np.sin(np.radians(app_long)))
    y = np.tan(eps / 2) ** 2
    l0r = np.radians(l0)
    eot = 4 * np.degrees(y * np.sin(2 * l0r) - 2 * e * np.sin(mr) + 4 * e * y * np.sin(mr) * np.cos(2 * l0r)
                         - 0.5 * y * y * np.sin(4 * l0r) - 1.25 * e * e * np.sin(2 * mr))
    minutes = t.hour.values * 60 + t.minute.values + t.second.values / 60
    tst = np.mod(minutes + eot + 4 * lon, 1440)
    ha = np.radians(tst / 4 - 180)
    latr = np.radians(lat)
    cos_z = np.sin(latr) * np.sin(decl) + np.cos(latr) * np.cos(decl) * np.cos(ha)
    zen = np.degrees(np.arccos(np.clip(cos_z, -1, 1)))
    az = np.degrees(np.arctan2(np.sin(ha), np.cos(ha) * np.sin(latr) - np.tan(decl) * np.cos(latr))) + 180
    return pd.DataFrame({"zenith": zen, "azimuth": np.mod(az, 360)}, index=t)


def extraterrestrial(times_utc: pd.DatetimeIndex) -> np.ndarray:
    doy = pd.DatetimeIndex(times_utc).dayofyear.values
    return 1361.0 * (1 + 0.033 * np.cos(2 * np.pi * doy / 365.0))


def clear_sky_ghi(zenith_deg: np.ndarray) -> np.ndarray:
    """Haurwitz clear-sky model (W/m²)."""
    cz = np.cos(np.radians(zenith_deg))
    return np.where(cz > 0.01, 1098.0 * cz * np.exp(-0.057 / np.maximum(cz, 0.01)), 0.0)


def poa_irradiance(ghi, dni, dhi, zenith, azimuth, tilt: float, surface_azimuth: float,
                   dni_extra, albedo: float = 0.2) -> dict[str, np.ndarray]:
    """Hay–Davies transposition: beam + anisotropic diffuse (circumsolar + isotropic) + ground."""
    zr, ar = np.radians(zenith), np.radians(azimuth)
    tr, sar = np.radians(tilt), np.radians(surface_azimuth)
    cos_aoi = np.cos(zr) * np.cos(tr) + np.sin(zr) * np.sin(tr) * np.cos(ar - sar)
    cos_z = np.maximum(np.cos(zr), 0.0436)              # limit at 87.5° zenith
    sun_up = zenith < 89.5
    beam = np.where(sun_up, dni * np.maximum(cos_aoi, 0), 0.0)
    ai = np.where(sun_up, np.clip(dni / np.maximum(dni_extra, 1), 0, 1), 0.0)
    rb = np.maximum(cos_aoi, 0) / cos_z
    diffuse = dhi * (ai * rb + (1 - ai) * (1 + np.cos(tr)) / 2)
    ground = ghi * albedo * (1 - np.cos(tr)) / 2
    aoi = np.degrees(np.arccos(np.clip(cos_aoi, -1, 1)))
    return {"poa_beam": beam, "poa_diffuse": diffuse + ground, "poa": beam + diffuse + ground, "aoi": aoi}


def iam_ashrae(aoi_deg: np.ndarray, b0: float = 0.05) -> np.ndarray:
    """Incidence-angle modifier: glass reflects more light at grazing angles."""
    c = np.cos(np.radians(np.clip(aoi_deg, 0, 89.9)))
    return np.clip(1 - b0 * (1 / c - 1), 0, 1)


def erbs_decomposition(ghi, zenith, dni_extra) -> tuple[np.ndarray, np.ndarray]:
    """Split GHI into direct-normal and diffuse parts from the clearness index (Erbs et al., 1982)."""
    cz = np.cos(np.radians(zenith))
    kt = np.where(cz > 0.05, np.clip(ghi / np.maximum(dni_extra * cz, 1), 0, 1), 0.0)
    df = np.where(kt <= 0.22, 1 - 0.09 * kt,
                  np.where(kt <= 0.80, 0.9511 - 0.1604 * kt + 4.388 * kt ** 2 - 16.638 * kt ** 3 + 12.336 * kt ** 4,
                           0.165))
    dhi = ghi * df
    dni = np.where(cz > 0.05, (ghi - dhi) / np.maximum(cz, 0.05), 0.0)
    return np.maximum(dni, 0), dhi
