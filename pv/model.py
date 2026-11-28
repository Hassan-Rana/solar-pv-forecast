"""Forecasting models and evaluation.

Target: the **actual** AC output of the rooftop system, computed from ERA5 weather.
All methods only see information available the day before.

1. **Physics on the forecast** – the same PV model, fed with the day-ahead weather forecast.
2. **ML correction** – gradient-boosted trees learn the forecast's systematic errors from
   the day-ahead weather, the physics prediction, cloud cover, clear-sky index and sun geometry.
3. **Persistence** – tomorrow's output equals today's at the same hour (the usual naive baseline).
4. **Clear-sky** – the output on a cloudless day, an upper bound that shows the cloud effect.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .solar import erbs_decomposition
from .system import SITE, Site, ac_power, geometry

REPORTS = Path(__file__).resolve().parent.parent / "reports"
MODELS = Path(__file__).resolve().parent.parent / "models"
FEATURES = ["fc_ghi", "fc_dni", "fc_dhi", "fc_temp", "fc_wind", "fc_cloud", "phys_kw", "poa_fc",
            "kt_fc", "ghi_clear", "zenith", "azimuth", "hour_sin", "hour_cos", "doy_sin", "doy_cos",
            "fc_ghi_day", "fc_cloud_day"]


def build_table(df: pd.DataFrame, site: Site = SITE) -> pd.DataFrame:
    """Adds actual output (if the actual weather is present), the physics forecast and features."""
    geo = geometry(df.index, site)
    out = pd.DataFrame(index=df.index)
    if {"ghi", "dni", "dhi", "temp", "wind"} <= set(df.columns):
        out["actual_kw"] = ac_power(df[["ghi", "dni", "dhi", "temp", "wind"]], site, geo)["ac_kw"]
    fc = df[["fc_ghi", "fc_dni", "fc_dhi", "fc_temp", "fc_wind"]].set_axis(["ghi", "dni", "dhi", "temp", "wind"], axis=1)
    phys = ac_power(fc, site, geo)
    out["phys_kw"] = phys["ac_kw"]
    out["poa_fc"] = phys["poa"]
    for c in ["fc_ghi", "fc_dni", "fc_dhi", "fc_temp", "fc_wind", "fc_cloud"]:
        out[c] = df[c]
    out["ghi_clear"] = geo["ghi_clear"]
    out["zenith"], out["azimuth"] = geo["zenith"], geo["azimuth"]
    out["kt_fc"] = np.where(geo["ghi_clear"] > 20, df["fc_ghi"] / geo["ghi_clear"].clip(lower=1), np.nan)
    hour = df.index.hour + df.index.minute / 60
    out["hour_sin"], out["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    doy = df.index.dayofyear
    out["doy_sin"], out["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    day = df.index.normalize()
    out["fc_ghi_day"] = df["fc_ghi"].groupby(day).transform("sum")
    out["fc_cloud_day"] = df["fc_cloud"].groupby(day).transform("mean")
    # clear-sky output (cloudless day at the forecast temperature)
    dni_c, dhi_c = erbs_decomposition(geo["ghi_clear"].values, geo["zenith"].values, geo["dni_extra"].values)
    clear = pd.DataFrame({"ghi": geo["ghi_clear"], "dni": dni_c, "dhi": dhi_c, "temp": df["fc_temp"],
                          "wind": df["fc_wind"]}, index=df.index)
    out["clearsky_kw"] = ac_power(clear, site, geo)["ac_kw"]
    out["daylight"] = geo["zenith"] < 88
    return out


def fit(table: pd.DataFrame, seed: int = 0) -> HistGradientBoostingRegressor:
    d = table[table["daylight"]].dropna(subset=["actual_kw"])
    model = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=800, max_leaf_nodes=31, min_samples_leaf=30,
                                          l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
                                          n_iter_no_change=50, random_state=seed)
    return model.fit(d[FEATURES], d["actual_kw"])


def predict(model, table: pd.DataFrame, site: Site = SITE) -> pd.Series:
    p = pd.Series(0.0, index=table.index)
    day = table["daylight"]
    p[day] = np.clip(model.predict(table.loc[day, FEATURES]), 0, site.inverter_kw)
    return p


def _scores(pred: pd.Series, actual: pd.Series, site: Site) -> dict:
    err = pred - actual
    daily = pd.DataFrame({"p": pred, "a": actual}).groupby(actual.index.normalize()).sum()
    return {"mae_kw": float(err.abs().mean()), "rmse_kw": float(np.sqrt((err ** 2).mean())),
            "nmae_pct": float(100 * err.abs().mean() / site.kwp),
            "daily_energy_mae_kwh": float((daily["p"] - daily["a"]).abs().mean()),
            "bias_kw": float(err.mean())}


@dataclass
class Evaluation:
    test_start: str
    test_end: str
    scores: dict = field(default_factory=dict)
    monthly: pd.DataFrame | None = None
    hourly: pd.DataFrame | None = None


def evaluate(df: pd.DataFrame, test_months: int = 12, site: Site = SITE) -> Evaluation:
    table = build_table(df, site)
    test_start = table.index.max().normalize() - pd.DateOffset(months=test_months)
    train, test = table[table.index < test_start], table[table.index >= test_start].copy()
    model = fit(train)
    test["ml_kw"] = predict(model, test, site)
    test["persistence_kw"] = table["actual_kw"].shift(24).reindex(test.index)   # same hour, previous day
    day = test["daylight"] & test["persistence_kw"].notna()
    t = test[day]
    methods = {"ML correction": "ml_kw", "Physics on forecast": "phys_kw", "Persistence": "persistence_kw",
               "Clear-sky": "clearsky_kw"}
    ev = Evaluation(str(test_start.date()), str(table.index.max().date()))
    ev.scores = {name: _scores(t[col], t["actual_kw"], site) for name, col in methods.items()}
    pers = ev.scores["Persistence"]["rmse_kw"]
    for s in ev.scores.values():
        s["skill_vs_persistence"] = 1 - s["rmse_kw"] / pers
    ev.monthly = (t.assign(month=t.index.strftime("%Y-%m"))
                  .groupby("month")[["actual_kw", "phys_kw", "ml_kw"]].sum().round(1)
                  .rename(columns={"actual_kw": "actual_kwh", "phys_kw": "physics_kwh", "ml_kw": "ml_kwh"}))
    ev.hourly = test[["actual_kw", "phys_kw", "ml_kw", "persistence_kw", "clearsky_kw"]]
    return ev


def save_report(ev: Evaluation, folder: Path = REPORTS) -> None:
    folder.mkdir(exist_ok=True)
    (folder / "metrics.json").write_text(json.dumps({"test_start": ev.test_start, "test_end": ev.test_end,
                                                     "scores": ev.scores}, indent=2))
    rows = ["| Method | MAE (kW) | RMSE (kW) | nMAE (% of kWp) | Daily energy error (kWh) | Bias (kW) | Skill vs persistence |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for name, s in ev.scores.items():
        rows.append(f"| {name} | {s['mae_kw']:.3f} | {s['rmse_kw']:.3f} | {s['nmae_pct']:.1f} | "
                    f"{s['daily_energy_mae_kwh']:.2f} | {s['bias_kw']:+.3f} | {s['skill_vs_persistence']:+.0%} |")
    md = [f"# Evaluation\n\nTest period {ev.test_start} → {ev.test_end}, daylight hours only, "
          f"{SITE.kwp:g} kWp system. Trained only on earlier data.\n", *rows, "", "## Monthly energy (kWh)", "",
          ev.monthly.to_markdown()]
    (folder / "metrics.md").write_text("\n".join(md) + "\n")


def train_final(df: pd.DataFrame, folder: Path = MODELS) -> Path:
    folder.mkdir(exist_ok=True)
    path = folder / "pv_model.joblib"
    joblib.dump(fit(build_table(df)), path)
    return path
