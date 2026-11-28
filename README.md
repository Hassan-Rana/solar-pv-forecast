# ☀️ Day-ahead solar PV forecast for a Debrecen rooftop

How much electricity will a rooftop solar system produce tomorrow, hour by hour? This project
answers that question for a **6 kWp, south-facing, 35°-tilted system in Debrecen**. It uses a full
physical PV model plus a machine-learning layer that learns the systematic errors of the weather
forecast. A GitHub Actions job refreshes the data, re-evaluates the models and publishes
**tomorrow's forecast every afternoon**.

* 📈 **Tomorrow's forecast:** [`reports/latest_forecast.md`](reports/latest_forecast.md)
* 📊 **Accuracy over the last 12 months:** [`reports/metrics.md`](reports/metrics.md)

![sample week](reports/sample_week.svg)

## How it works

```
day-ahead weather forecast (GHI, DNI, DHI, temperature, wind, cloud cover)
   │
   ├─► physical PV model ────────────────────────────► "physics on forecast"
   │     sun position (NOAA) → tilted-plane irradiance (Hay–Davies) → glass reflection (IAM)
   │     → cell temperature (Faiman) → DC power (−0.37 %/°C) → losses → inverter (5 kW clip)
   │
   └─► + clear-sky index, sun geometry, daily totals ─► gradient-boosted trees ─► "ML correction"
```

**Data (free Open-Meteo APIs).**

* *Actual weather*: ERA5 reanalysis, hourly. Run through the same PV model, it gives the **actual
  output** of the rooftop system, the forecasting target.
* *Day-ahead forecasts*: the Previous Model Runs API stores, for every hour, the value that was
  forecast **one day earlier**. The evaluation therefore uses forecasts exactly as they looked the
  day before, from 2024 onwards.

**Compared methods** (all only use information available the day before):

| Method | Description |
|---|---|
| ML correction | gradient-boosted trees on the forecast weather, the physics prediction, clear-sky index, sun position and daily totals |
| Physics on forecast | the PV model fed directly with the day-ahead weather forecast |
| Persistence | tomorrow = today at the same hour (the standard naive baseline) |
| Clear-sky | output on a cloudless day, which shows how much clouds take away |

**Evaluation**: trained only on data before the last 12 months, tested on those 12 months,
daylight hours only. Metrics: MAE and RMSE in kW, nMAE as a percentage of the 6 kWp capacity,
daily energy error, bias, and skill relative to persistence. The numbers are updated daily in
[`reports/metrics.md`](reports/metrics.md).

## Run it

```bash
pip install -r requirements.txt
python -m pv fetch        # ERA5 + archived day-ahead forecasts since 2024 → data/hourly.csv
python -m pv evaluate     # → reports/metrics.md, reports/sample_week.svg
python -m pv train        # final model → models/
python -m pv forecast     # tomorrow → reports/latest_forecast.md, reports/tomorrow.svg
python -m pytest -q       # 7 tests: sun position, energy balance, no look-ahead, …
```

To model your own roof, change `Site` in [`pv/system.py`](pv/system.py): location, kWp, inverter
size, tilt, azimuth, temperature coefficient and losses.

## Layout

```
pv/solar.py      NOAA solar position, Haurwitz clear sky, Erbs decomposition, Hay–Davies transposition, IAM
pv/system.py     the PV system: irradiance + weather → cell temperature → DC → AC
pv/data.py       Open-Meteo downloads (ERA5, archived day-ahead forecasts, tomorrow's forecast)
pv/model.py      features, gradient boosting, baselines, time-split evaluation
pv/forecast.py   tomorrow's hourly forecast and report
pv/synthetic.py  synthetic weather for the offline tests
.github/workflows/forecast.yml   daily refresh
```

## Limitations

* "Actual" output is **simulated** from ERA5 reanalysis weather, not metered from a real
  inverter. ERA5 is a ~30 km gridded product and smooths local cloud details. If you have inverter
  data, use it as the target instead: the code only needs an `actual_kw` column.
* Snow on the panels, shading and inverter outages are not modelled.

Muhammad Hassan Rana · MSc Data Science, University of Debrecen · background in electrical engineering
