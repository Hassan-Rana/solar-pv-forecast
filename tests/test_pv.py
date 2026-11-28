import numpy as np
import pandas as pd
import pytest

from pv.model import FEATURES, build_table, evaluate
from pv.solar import clear_sky_ghi, erbs_decomposition, poa_irradiance, solar_position
from pv.synthetic import make_synthetic
from pv.system import SITE, ac_power, geometry


def test_solar_position_debrecen_solstice():
    t = pd.DatetimeIndex(["2025-06-21 10:35"])          # solar noon in Debrecen, UTC
    pos = solar_position(t, SITE.lat, SITE.lon)
    assert pos["zenith"].iloc[0] == pytest.approx(SITE.lat - 23.44, abs=0.3)
    assert pos["azimuth"].iloc[0] == pytest.approx(180, abs=3)


def test_clear_sky_and_decomposition():
    assert clear_sky_ghi(np.array([0.0]))[0] == pytest.approx(1098 * np.exp(-0.057), rel=1e-6)
    assert clear_sky_ghi(np.array([95.0]))[0] == 0
    dni, dhi = erbs_decomposition(np.array([800.0]), np.array([30.0]), np.array([1361.0]))
    assert dhi[0] + dni[0] * np.cos(np.radians(30)) == pytest.approx(800, rel=1e-6)


def test_tilted_panel_gets_more_winter_sun_than_flat():
    ghi, dni, dhi = np.array([300.0]), np.array([600.0]), np.array([80.0])
    tilt = poa_irradiance(ghi, dni, dhi, np.array([70.0]), np.array([180.0]), 35, 180, np.array([1400.0]))
    flat = poa_irradiance(ghi, dni, dhi, np.array([70.0]), np.array([180.0]), 0, 180, np.array([1400.0]))
    assert tilt["poa"][0] > flat["poa"][0]


def test_clear_june_day_energy_and_clipping():
    idx = pd.date_range("2025-06-21 01:00", "2025-06-22 00:00", freq="h", tz=SITE.timezone)
    g = geometry(idx)
    dni, dhi = erbs_decomposition(g["ghi_clear"].values, g["zenith"].values, g["dni_extra"].values)
    w = pd.DataFrame({"ghi": g["ghi_clear"], "dni": dni, "dhi": dhi, "temp": 25.0, "wind": 10.0}, index=idx)
    p = ac_power(w)
    assert 30 < p["ac_kw"].sum() < 45                 # a clear June day for 6 kWp
    assert p["ac_kw"].max() <= SITE.inverter_kw
    assert p["ac_kw"].iloc[:3].sum() == 0              # night
    assert p["ac_kw"].idxmax().hour in (12, 13, 14)    # around solar noon (CEST)


def test_hot_cells_produce_less():
    idx = pd.date_range("2025-06-21 13:00", periods=1, freq="h", tz=SITE.timezone)
    base = dict(ghi=800.0, dni=700.0, dhi=150.0, wind=5.0)
    cool = ac_power(pd.DataFrame({**base, "temp": 10.0}, index=idx))["dc_kw"].iloc[0]
    hot = ac_power(pd.DataFrame({**base, "temp": 35.0}, index=idx))["dc_kw"].iloc[0]
    assert hot < cool


def test_features_use_only_forecast_information():
    df = make_synthetic("2024-06-01", "2024-06-10")
    t1 = build_table(df)
    df2 = df.copy()
    df2[["ghi", "dni", "dhi", "temp", "wind", "cloud"]] *= 0.3     # change the *actual* weather only
    t2 = build_table(df2)
    pd.testing.assert_frame_equal(t1[FEATURES], t2[FEATURES])


def test_ml_beats_persistence_on_synthetic_data():
    ev = evaluate(make_synthetic("2024-01-01", "2025-06-30"), test_months=6)
    s = ev.scores
    assert s["ML correction"]["rmse_kw"] < s["Physics on forecast"]["rmse_kw"] < s["Persistence"]["rmse_kw"]
    assert s["Clear-sky"]["bias_kw"] > 0
