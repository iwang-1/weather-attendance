"""Offline tests on synthetic data. The real observations are not bundled."""
import numpy as np
import pandas as pd
import pytest

from weather_attendance import analysis as a


def make_frame(n=40, wet_effect=0.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for group, size in (("big", 230), ("small", 89)):
        dates = pd.date_range("2025-01-06", periods=n, freq="3D")
        for i, d in enumerate(dates):
            precip = float(rng.choice([0.0, 0.0, 0.0, 1.0, 5.0, 10.0]))
            decay = -0.3 * i  # gradual decay unrelated to weather
            noise = rng.normal(0, 2)
            headcount = size * 0.6 + decay + noise + (wet_effect * size if precip >= 0.1 else 0)
            rows.append(
                dict(date=d, group=group, headcount=headcount, precipitation_mm=precip,
                     wind_max_kmh=float(rng.uniform(5, 40)))
            )
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    "mm,label",
    [(0.0, "none"), (0.09, "none"), (0.1, "light"), (2.59, "light"),
     (2.6, "moderate"), (7.59, "moderate"), (7.6, "heavy"), (50, "heavy")],
)
def test_classify_rain_thresholds(mm, label):
    assert a.classify_rain(mm) == label


def test_detrend_removes_linear_decay_per_group():
    out = a.detrend_attendance(make_frame(wet_effect=0.0))
    for _, g in out.groupby("group"):
        assert abs(g["residual"].mean()) < 1e-9
        days = (g["date"] - g["date"].min()).dt.days
        assert abs(np.corrcoef(days, g["residual"])[0, 1]) < 1e-9


def test_residual_pct_uses_group_size():
    out = a.detrend_attendance(make_frame())
    row = out[out["group"] == "big"].iloc[0]
    assert row["residual_pct"] == pytest.approx(100 * row["residual"] / 230)


def test_welch_detects_planted_rain_effect():
    pooled = a.detrend_attendance(make_frame(wet_effect=-0.10))
    res = a.welch_rain_test(pooled, a.LIGHT_RAIN_MM)
    assert res["p"] < 0.01
    assert res["wet_mean_pct"] < res["dry_mean_pct"]


def test_welch_finds_nothing_without_effect():
    pooled = a.detrend_attendance(make_frame(wet_effect=0.0, seed=3))
    assert a.welch_rain_test(pooled, a.LIGHT_RAIN_MM)["p"] > 0.05


def test_threshold_changes_group_sizes():
    pooled = a.detrend_attendance(make_frame())
    any_rain = a.welch_rain_test(pooled, a.LIGHT_RAIN_MM)
    moderate_up = a.welch_rain_test(pooled, a.MODERATE_RAIN_MM)
    assert any_rain["n_wet"] > moderate_up["n_wet"]
    assert any_rain["n_dry"] + any_rain["n_wet"] == len(pooled)


def test_regressions_recover_planted_wind_slope():
    pooled = a.detrend_attendance(make_frame())
    pooled["residual_pct"] = -0.5 * pooled["wind_max_kmh"] + 3  # exact relationship
    assert a.wind_regression(pooled)["slope"] == pytest.approx(-0.5)
    assert a.rain_wind_regression(pooled)["r_squared"] > 0.99


def test_load_data_missing_returns_none(tmp_path):
    assert a.load_data(str(tmp_path)) is None


def test_load_data_rejects_unknown_group(tmp_path):
    pd.DataFrame({"date": ["2025-01-06"], "group": ["huge"], "headcount": [5]}).to_csv(
        tmp_path / "attendance.csv", index=False)
    pd.DataFrame({"date": ["2025-01-06"], "building": ["Building A"], "temp_max_c": [1],
                  "temp_min_c": [0], "precipitation_mm": [0], "wind_max_kmh": [1]}).to_csv(
        tmp_path / "weather.csv", index=False)
    with pytest.raises(ValueError, match="Unknown group"):
        a.load_data(str(tmp_path))


def test_load_data_joins_weather_on_building(tmp_path):
    pd.DataFrame({"date": ["2025-01-06"] * 2, "group": ["big", "small"],
                  "headcount": [100, 40]}).to_csv(tmp_path / "attendance.csv", index=False)
    pd.DataFrame({"date": ["2025-01-06"] * 2, "building": ["Building B", "Building A"],
                  "temp_max_c": [1, 2], "temp_min_c": [0, 0], "precipitation_mm": [9.0, 0.0],
                  "wind_max_kmh": [3, 4]}).to_csv(tmp_path / "weather.csv", index=False)
    df = a.load_data(str(tmp_path))
    assert df.set_index("group")["precipitation_mm"].to_dict() == {"big": 9.0, "small": 0.0}


def test_main_without_data_exits_zero(tmp_path, capsys):
    assert a.main(["--data-dir", str(tmp_path)]) == 0
    assert "not found" in capsys.readouterr().out
