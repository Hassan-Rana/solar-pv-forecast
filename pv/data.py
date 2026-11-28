"""Download hourly data from Open-Meteo (free, no key).

* **Actual weather** – ERA5 reanalysis (Historical Weather API): what really happened.
  Pushed through the PV model, it gives the *actual* output of the simulated rooftop system.
* **Day-ahead forecasts** – Previous Model Runs API, ``*_previous_day1`` variables: for every
  hour, the value that was forecast **one day earlier**. Archived from 2024 onwards.
* **Tomorrow** – the regular Forecast API.
"""
from __future__ import annotations

import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from .system import SITE, Site

RAW = Path(__file__).resolve().parent.parent / "data" / "hourly.csv"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
PREVIOUS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
VARS = {"shortwave_radiation": "ghi", "direct_normal_irradiance": "dni", "diffuse_radiation": "dhi",
        "temperature_2m": "temp", "wind_speed_10m": "wind", "cloud_cover": "cloud"}
START = date(2024, 1, 1)


def _get(url: str, params: dict, retries: int = 6) -> dict:
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=120)
        except (requests.Timeout, requests.ConnectionError):
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 200:
            time.sleep(0.5)
            return r.json()
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(10 * (attempt + 1))
            continue
        raise RuntimeError(f"{url} → {r.status_code}: {r.text[:300]}")
    raise RuntimeError(f"{url} failed after {retries} attempts")


def _frame(payload: dict, rename: dict, tz: str) -> pd.DataFrame:
    h = pd.DataFrame(payload["hourly"])
    h.index = pd.DatetimeIndex(pd.to_datetime(h.pop("time"))).tz_localize(tz, ambiguous="NaT", nonexistent="NaT")
    h = h[h.index.notna()]
    return h.rename(columns=rename)


def _chunks(start: date, end: date, days: int = 92):
    s = start
    while s <= end:
        e = min(end, s + timedelta(days=days - 1))
        yield s, e
        s = e + timedelta(days=1)


def fetch_history(start: date = START, end: date | None = None, site: Site = SITE) -> pd.DataFrame:
    end = end or date.today() - timedelta(days=6)        # ERA5 lags about five days
    actual, forecast = [], []
    for s, e in _chunks(start, end):
        base = {"latitude": site.lat, "longitude": site.lon, "timezone": site.timezone,
                "start_date": s.isoformat(), "end_date": e.isoformat()}
        actual.append(_frame(_get(ARCHIVE_URL, {**base, "hourly": ",".join(VARS)}), VARS, site.timezone))
        prev = {f"{k}_previous_day1": f"fc_{v}" for k, v in VARS.items()}
        forecast.append(_frame(_get(PREVIOUS_URL, {**base, "hourly": ",".join(prev)}), prev, site.timezone))
    df = pd.concat(actual).join(pd.concat(forecast), how="inner")
    return df.dropna()


def save(df: pd.DataFrame, path: Path = RAW) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out.index = out.index.tz_convert("UTC")
    out.index.name = "time_utc"
    out.to_csv(path, float_format="%.2f")
    return path


def load(path: Path = RAW, site: Site = SITE) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m pv fetch")
    df = pd.read_csv(path, index_col="time_utc", parse_dates=True)
    df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index
    df.index = df.index.tz_convert(site.timezone)
    return df


def fetch_tomorrow(site: Site = SITE) -> pd.DataFrame:
    """Hourly forecast for today and tomorrow, with columns named like the day-ahead forecasts."""
    payload = _get(FORECAST_URL, {"latitude": site.lat, "longitude": site.lon, "timezone": site.timezone,
                                  "hourly": ",".join(VARS), "forecast_days": 2})
    return _frame(payload, {k: f"fc_{v}" for k, v in VARS.items()}, site.timezone).dropna()
