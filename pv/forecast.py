"""Tomorrow's hourly PV forecast from the live weather forecast."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from .data import fetch_tomorrow
from .model import MODELS, build_table, predict
from .system import SITE, Site


def forecast_tomorrow(site: Site = SITE, weather: pd.DataFrame | None = None, model=None) -> pd.DataFrame:
    weather = fetch_tomorrow(site) if weather is None else weather
    model = model or joblib.load(MODELS / "pv_model.joblib")
    table = build_table(weather, site)
    out = pd.DataFrame({"physics_kw": table["phys_kw"], "forecast_kw": predict(model, table, site),
                        "clearsky_kw": table["clearsky_kw"], "cloud_pct": weather["fc_cloud"],
                        "temp_c": weather["fc_temp"]}, index=weather.index)
    tomorrow = (pd.Timestamp.now(tz=site.timezone).normalize() + pd.Timedelta(days=1)).date()
    return out[out.index.date == tomorrow].round(2)


def summary_markdown(fc: pd.DataFrame, issued: str) -> str:
    day = fc.index[0].strftime("%A %d %B %Y")
    total, clear = fc["forecast_kw"].sum(), fc["clearsky_kw"].sum()
    peak = fc["forecast_kw"].idxmax()
    lines = [f"# PV forecast for {day}", "",
             f"Issued {issued}. Rooftop system: {SITE.kwp:g} kWp, {SITE.tilt:g}° tilt, facing south, Debrecen.", "",
             f"* **Expected energy: {total:.1f} kWh** ({100 * total / max(clear, 1e-6):.0f} % of a cloudless day, {clear:.1f} kWh)",
             f"* Peak output about **{fc['forecast_kw'].max():.2f} kW** at {peak.strftime('%H:%M')} "
             f"(hour ending), mean cloud cover {fc['cloud_pct'].mean():.0f} %", "",
             "![tomorrow](tomorrow.svg)", "",
             "| Hour ending | Forecast kW | Physics kW | Clear-sky kW | Cloud % | Temp °C |",
             "|---|---:|---:|---:|---:|---:|"]
    for t, r in fc[fc["clearsky_kw"] > 0].iterrows():
        lines.append(f"| {t.strftime('%H:%M')} | {r.forecast_kw:.2f} | {r.physics_kw:.2f} | {r.clearsky_kw:.2f} | "
                     f"{r.cloud_pct:.0f} | {r.temp_c:.1f} |")
    return "\n".join(lines) + "\n"
