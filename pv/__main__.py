"""python -m pv <command>

  fetch      download ERA5 actual weather + archived day-ahead forecasts → data/hourly.csv
  evaluate   train on all but the last 12 months, test on them → reports/metrics.md
  train      final model on all data → models/pv_model.joblib
  forecast   tomorrow's hourly forecast → reports/latest_forecast.md + reports/tomorrow.svg
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m pv")
    p.add_argument("cmd", choices=["fetch", "evaluate", "train", "forecast"])
    args = p.parse_args(argv)
    from .model import REPORTS
    if args.cmd == "fetch":
        from .data import fetch_history, save
        df = fetch_history()
        print(f"{len(df)} hours, {df.index.min()} → {df.index.max()} saved to {save(df)}")
        return
    if args.cmd == "forecast":
        from .forecast import forecast_tomorrow, summary_markdown
        from .svgplot import bars
        fc = forecast_tomorrow()
        REPORTS.mkdir(exist_ok=True)
        issued = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC")
        (REPORTS / "latest_forecast.md").write_text(summary_markdown(fc, issued))
        sun = fc[fc["clearsky_kw"] > 0]
        (REPORTS / "tomorrow.svg").write_text(bars(
            [t.strftime("%H") for t in sun.index], {"Clear-sky": list(sun["clearsky_kw"]), "Forecast": list(sun["forecast_kw"])},
            {"Clear-sky": "#d9d4c4", "Forecast": "#e0a100"}, f"PV forecast, {fc.index[0]:%d %b %Y} (kW, hour ending)", "kW"))
        print((REPORTS / "latest_forecast.md").read_text())
        return
    from .data import load
    df = load()
    if args.cmd == "evaluate":
        from .model import evaluate, save_report
        from .svgplot import lines
        ev = evaluate(df)
        save_report(ev)
        # chart: a sample week in the test period with mixed weather
        h = ev.hourly
        daily = h["actual_kw"].groupby(h.index.normalize()).sum()
        start = daily.rolling(7).std().idxmax() - pd.Timedelta(days=6)
        wk = h[(h.index >= start) & (h.index < start + pd.Timedelta(days=7))]
        x = np.arange(len(wk)) / 24
        (REPORTS / "sample_week.svg").write_text(lines(
            x, {"Actual": wk["actual_kw"].values, "Physics on forecast": wk["phys_kw"].values, "ML correction": wk["ml_kw"].values},
            {"Actual": "#222222", "Physics on forecast": "#2f6aa8", "ML correction": "#e0a100"},
            f"A changeable week from {start:%d %b %Y}: actual vs day-ahead forecasts", "days", "kW"))
        print((REPORTS / "metrics.md").read_text())
    elif args.cmd == "train":
        from .model import train_final
        print("saved", train_final(df))


if __name__ == "__main__":
    main()
