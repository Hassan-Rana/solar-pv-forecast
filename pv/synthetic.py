"""Synthetic weather + forecasts for tests and offline demos (NOT real data)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .solar import erbs_decomposition
from .system import SITE, Site, geometry


def make_synthetic(start: str = "2024-01-01", end: str = "2025-12-31", seed: int = 0, site: Site = SITE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(f"{start} 01:00", f"{end} 23:00", freq="h", tz=site.timezone)
    geo = geometry(idx, site)
    n = len(idx)
    # daily cloudiness (AR(1)) plus hourly variation
    days = idx.normalize()
    ud = days.unique()
    d = np.zeros(len(ud))
    for i in range(1, len(ud)):
        d[i] = 0.6 * d[i - 1] + rng.normal(0, 1)
    cloud_day = pd.Series(1 / (1 + np.exp(-d)), index=ud).reindex(days).values
    cloud = np.clip(cloud_day + rng.normal(0, 0.12, n), 0, 1)
    ghi = geo["ghi_clear"].values * (1 - 0.75 * cloud ** 2.5)
    dni, dhi = erbs_decomposition(ghi, geo["zenith"].values, geo["dni_extra"].values)
    doy = idx.dayofyear.values
    temp = 11 - 11 * np.cos(2 * np.pi * (doy - 15) / 365) + 5 * np.sin(2 * np.pi * (idx.hour.values - 9) / 24) \
        + rng.normal(0, 1.5, n)
    wind = np.abs(rng.normal(12, 5, n))
    # day-ahead forecast: smoothed, slightly biased version of the truth
    cloud_fc = np.clip(cloud_day * 0.85 + 0.1 + rng.normal(0, 0.15, n), 0, 1)
    ghi_fc = geo["ghi_clear"].values * (1 - 0.75 * cloud_fc ** 2.5) * 1.05
    dni_fc, dhi_fc = erbs_decomposition(ghi_fc, geo["zenith"].values, geo["dni_extra"].values)
    return pd.DataFrame({"ghi": ghi, "dni": dni, "dhi": dhi, "temp": temp, "wind": wind, "cloud": cloud * 100,
                         "fc_ghi": ghi_fc, "fc_dni": dni_fc, "fc_dhi": dhi_fc, "fc_temp": temp + rng.normal(0, 1, n),
                         "fc_wind": wind * 1.1, "fc_cloud": cloud_fc * 100}, index=idx)
