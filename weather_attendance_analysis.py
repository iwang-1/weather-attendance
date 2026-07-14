#!/usr/bin/env python3
"""Does weather affect attendance? -- a statistical analysis.

NOTE: Analysis code reconstructed from the original project report; the
original notebook and observational data are not yet included and will be
added.

This script tests whether local weather (rain, wind) has a statistically
significant effect on attendance at two large twice-weekly group sessions
held in two different buildings:

  * "big" group   -- 230 people, meets Tue/Thu in Building B
  * "small" group --  89 people, meets Mon/Wed in Building A

Attendance headcounts were derived from photographs of each session
(33 sessions photographed; one blurry photo from Feb 6, 2025 was excluded,
leaving 32 usable observations). Daily weather comes from the Open-Meteo
API (https://open-meteo.com/), queried by each building's
latitude/longitude (specific coordinates omitted here).

Methodology, in order (as described in the original report):

  1. Per-group linear regression detrends the gradual attendance decay
     over the multi-month span; all tests use the residuals.
  2. Residuals are converted to a percentage of each group's size so the
     two groups pool into a single set of 32 observations.
  3. Meeting days are classified by precipitation sum per WMO/NWS
     thresholds: none, light (0.1-2.6 mm), moderate (2.6-7.6 mm),
     heavy (>= 7.6 mm). Observed split: 17 none / 9 light / 2 moderate /
     4 heavy.
  4. Welch's t-test, rain vs. no-rain residuals (any rain counts as rain).
  5. Welch's t-test with light rain reclassified as no-rain.
  6. Simple linear regression of residual attendance on max wind speed.
  7. Multiple linear regression of residual attendance on precipitation
     and wind together.

Expected input data
-------------------
The script reads two CSV files from the ``data/`` directory when present.
Only the schema is documented here -- no observations are bundled with the
code (see NOTE above).

``data/attendance.csv`` -- one row per usable session photograph::

    date,group,headcount

  - ``date``:      meeting date, ISO format (YYYY-MM-DD)
  - ``group``:     "big" or "small" (see GROUPS below)
  - ``headcount``: number of attendees counted in that day's photo

``data/weather.csv`` -- one row per (date, building) from Open-Meteo::

    date,building,temp_max_c,temp_min_c,precipitation_mm,wind_max_kmh

  - ``date``:             meeting date, ISO format (YYYY-MM-DD)
  - ``building``:         "Building A" or "Building B"
  - ``temp_max_c``:       daily maximum temperature, degrees Celsius
  - ``temp_min_c``:       daily minimum temperature, degrees Celsius
  - ``precipitation_mm``: daily precipitation sum, millimetres
  - ``wind_max_kmh``:     daily maximum wind speed, km/h

Results reported in the original analysis (for reference):

  * Rain vs. no-rain (all rain counted):  p = 0.025 (significant);
    mean residual +3.9% on dry days vs. -4.4% on wet days
  * Light rain reclassified as no-rain:   p = 0.07 (not significant);
    +1.44% vs. -6.25%
  * Wind (simple linear regression):      p = 0.334 (not significant)
  * Rain + wind (multiple regression):    R^2 = 0.002, p = 0.974 (ns)

Conclusion of the report: no statistically robust evidence that weather
affects attendance; the one significant result was driven by trivially
small (0.1 mm) "rain" days and is likely noise from the small sample.

Usage::

    pip install -r requirements.txt
    python weather_attendance_analysis.py [--data-dir data] [--figures]

If the data files are absent, the script prints the expected schema and
the reported reference results instead of failing.
"""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd
import statsmodels.api as sm
from scipy import stats

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

DATA_DIR = "data"
ATTENDANCE_CSV = "attendance.csv"
WEATHER_CSV = "weather.csv"

# The two observed groups. Building names are anonymized.
GROUPS = {
    "big": {"size": 230, "days": "Tue/Thu", "building": "Building B"},
    "small": {"size": 89, "days": "Mon/Wed", "building": "Building A"},
}

# WMO / NWS precipitation-intensity thresholds (mm per day).
LIGHT_RAIN_MM = 0.1  # light:    0.1 mm <= precip < 2.6 mm
MODERATE_RAIN_MM = 2.6  # moderate: 2.6 mm <= precip < 7.6 mm
HEAVY_RAIN_MM = 7.6  # heavy:    precip >= 7.6 mm

# Results reported in the original analysis, kept here for reference so the
# script can display them next to freshly computed values.
REPORTED = {
    "n_observations": 32,
    "rain_day_counts": {"none": 17, "light": 9, "moderate": 2, "heavy": 4},
    "welch_all_rain": {"p": 0.025, "dry_mean_pct": 3.9, "wet_mean_pct": -4.4},
    "welch_light_as_dry": {"p": 0.07, "dry_mean_pct": 1.44, "wet_mean_pct": -6.25},
    "wind_regression": {"p": 0.334},
    "rain_wind_regression": {"r_squared": 0.002, "p": 0.974},
}


# --------------------------------------------------------------------------
# Data loading (guarded: never raises when the data files are missing)
# --------------------------------------------------------------------------

def load_data(data_dir: str = DATA_DIR) -> pd.DataFrame | None:
    """Load and merge attendance + weather CSVs, or return None if absent.

    Returns one row per usable observation with columns:
    date, group, headcount, building, temp_max_c, temp_min_c,
    precipitation_mm, wind_max_kmh.
    """
    attendance_path = os.path.join(data_dir, ATTENDANCE_CSV)
    weather_path = os.path.join(data_dir, WEATHER_CSV)
    if not (os.path.exists(attendance_path) and os.path.exists(weather_path)):
        return None

    attendance = pd.read_csv(attendance_path, parse_dates=["date"])
    weather = pd.read_csv(weather_path, parse_dates=["date"])

    unknown = set(attendance["group"].unique()) - set(GROUPS)
    if unknown:
        raise ValueError(f"Unknown group label(s) in attendance.csv: {unknown}")

    # Each group meets in a fixed building; join weather on (date, building).
    attendance["building"] = attendance["group"].map(
        lambda g: GROUPS[g]["building"]
    )
    merged = attendance.merge(weather, on=["date", "building"], how="inner")
    return merged.sort_values("date").reset_index(drop=True)


# --------------------------------------------------------------------------
# Step 1-2: detrend attendance decay per group, convert to % of group size
# --------------------------------------------------------------------------

def detrend_attendance(df: pd.DataFrame) -> pd.DataFrame:
    """Remove each group's linear attendance-decay trend.

    Attendance drifts downward over the multi-month span regardless of
    weather, so for each group we fit ``headcount ~ days_since_start``
    with ordinary least squares and keep the residuals. Residuals are then
    expressed as a percentage of the group's size (``residual_pct``) so
    that the 230-person and 89-person groups become comparable and can be
    pooled into one sample.
    """
    parts = []
    for name, group_df in df.groupby("group"):
        group_df = group_df.sort_values("date").copy()
        days = (group_df["date"] - group_df["date"].min()).dt.days.astype(float)
        fit = stats.linregress(days, group_df["headcount"].astype(float))
        trend = fit.intercept + fit.slope * days
        group_df["residual"] = group_df["headcount"] - trend
        group_df["residual_pct"] = 100.0 * group_df["residual"] / GROUPS[name]["size"]
        parts.append(group_df)
    return pd.concat(parts).sort_values("date").reset_index(drop=True)


# --------------------------------------------------------------------------
# Step 3: rain classification (WMO / NWS thresholds)
# --------------------------------------------------------------------------

def classify_rain(precipitation_mm: float) -> str:
    """Classify a day's precipitation sum as none/light/moderate/heavy."""
    if precipitation_mm >= HEAVY_RAIN_MM:
        return "heavy"
    if precipitation_mm >= MODERATE_RAIN_MM:
        return "moderate"
    if precipitation_mm >= LIGHT_RAIN_MM:
        return "light"
    return "none"


# --------------------------------------------------------------------------
# Steps 4-5: Welch's t-tests, rain vs. no-rain
# --------------------------------------------------------------------------

def welch_rain_test(pooled: pd.DataFrame, rain_threshold_mm: float):
    """Welch's t-test of residual attendance on dry vs. rainy days.

    ``rain_threshold_mm`` sets what counts as a rainy day:
      * LIGHT_RAIN_MM    -> any measurable rain counts (the first test)
      * MODERATE_RAIN_MM -> light rain reclassified as no-rain (the rerun)
    """
    is_wet = pooled["precipitation_mm"] >= rain_threshold_mm
    dry = pooled.loc[~is_wet, "residual_pct"]
    wet = pooled.loc[is_wet, "residual_pct"]
    result = stats.ttest_ind(dry, wet, equal_var=False)
    return {
        "dry_mean_pct": dry.mean(),
        "wet_mean_pct": wet.mean(),
        "n_dry": len(dry),
        "n_wet": len(wet),
        "p": result.pvalue,
    }


# --------------------------------------------------------------------------
# Step 6: simple linear regression on wind
# --------------------------------------------------------------------------

def wind_regression(pooled: pd.DataFrame):
    """Regress residual attendance on daily max wind speed."""
    fit = stats.linregress(
        pooled["wind_max_kmh"].astype(float),
        pooled["residual_pct"].astype(float),
    )
    return {"slope": fit.slope, "p": fit.pvalue, "r_squared": fit.rvalue ** 2}


# --------------------------------------------------------------------------
# Step 7: multiple regression on rain + wind
# --------------------------------------------------------------------------

def rain_wind_regression(pooled: pd.DataFrame):
    """OLS of residual attendance on precipitation and wind together.

    Reports the model R^2 and the overall F-statistic p-value.
    """
    predictors = sm.add_constant(
        pooled[["precipitation_mm", "wind_max_kmh"]].astype(float)
    )
    model = sm.OLS(pooled["residual_pct"].astype(float), predictors).fit()
    return {"r_squared": model.rsquared, "p": model.f_pvalue, "model": model}


# --------------------------------------------------------------------------
# Optional figures
# --------------------------------------------------------------------------

def make_figures(pooled: pd.DataFrame, outdir: str = "figures") -> None:
    """Save the report's key plots (skips quietly if matplotlib is absent)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping figures.")
        return

    os.makedirs(outdir, exist_ok=True)

    # Raw attendance with the fitted decay trend, per group.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for ax, (name, group_df) in zip(axes, pooled.groupby("group")):
        group_df = group_df.sort_values("date")
        days = (group_df["date"] - group_df["date"].min()).dt.days.astype(float)
        fit = stats.linregress(days, group_df["headcount"].astype(float))
        ax.scatter(group_df["date"], group_df["headcount"], s=18)
        ax.plot(group_df["date"], fit.intercept + fit.slope * days, lw=1.5)
        ax.set_title(f"{name} group (n={GROUPS[name]['size']})")
        ax.set_ylabel("headcount")
        ax.tick_params(axis="x", rotation=45)
    fig.suptitle("Attendance and fitted linear decay trend")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "attendance_trend.png"), dpi=150)
    plt.close(fig)

    # Pooled detrended residuals, colored by rain category.
    fig, ax = plt.subplots(figsize=(8, 4))
    for category in ["none", "light", "moderate", "heavy"]:
        subset = pooled[pooled["rain_category"] == category]
        ax.scatter(subset["date"], subset["residual_pct"], s=24, label=category)
    ax.axhline(0.0, color="grey", lw=0.8)
    ax.set_ylabel("residual attendance (% of group size)")
    ax.legend(title="rain")
    ax.set_title("Detrended attendance residuals by rain category")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "residuals_by_rain.png"), dpi=150)
    plt.close(fig)

    # Wind vs. residual attendance.
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(pooled["wind_max_kmh"], pooled["residual_pct"], s=24)
    ax.set_xlabel("max wind speed (km/h)")
    ax.set_ylabel("residual attendance (% of group size)")
    ax.set_title("Wind vs. detrended attendance")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "wind_vs_residual.png"), dpi=150)
    plt.close(fig)

    print(f"Figures saved to {outdir}/")


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def print_reported_reference() -> None:
    """Print the results reported in the original analysis."""
    r = REPORTED
    counts = r["rain_day_counts"]
    print("Results reported in the original analysis (reference):")
    print(f"  observations: {r['n_observations']} pooled across both groups")
    print(
        f"  rain split:   {counts['none']} none / {counts['light']} light / "
        f"{counts['moderate']} moderate / {counts['heavy']} heavy"
    )
    w1 = r["welch_all_rain"]
    print(
        f"  Welch's t-test, rain vs. no-rain (all rain):        p = {w1['p']}"
        f"  ({w1['dry_mean_pct']:+.1f}% dry vs. {w1['wet_mean_pct']:+.1f}% wet)"
    )
    w2 = r["welch_light_as_dry"]
    print(
        f"  Welch's t-test, light rain reclassified as no-rain: p = {w2['p']}"
        f"  ({w2['dry_mean_pct']:+.2f}% vs. {w2['wet_mean_pct']:+.2f}%)"
    )
    print(f"  Wind, simple linear regression:                     p = {r['wind_regression']['p']} (ns)")
    rw = r["rain_wind_regression"]
    print(
        f"  Rain + wind, multiple regression:                   R^2 = {rw['r_squared']},"
        f" p = {rw['p']} (ns)"
    )


def run_analysis(data: pd.DataFrame, figures: bool = False) -> None:
    """Run the full pipeline on loaded data and print a results summary."""
    pooled = detrend_attendance(data)
    pooled["rain_category"] = pooled["precipitation_mm"].apply(classify_rain)

    counts = pooled["rain_category"].value_counts()
    print("=" * 72)
    print("Weather vs. attendance -- computed results")
    print("=" * 72)
    print(f"Observations: {len(pooled)} (report: {REPORTED['n_observations']})")
    split = " / ".join(
        f"{counts.get(c, 0)} {c}" for c in ["none", "light", "moderate", "heavy"]
    )
    reported_split = " / ".join(
        f"{n} {c}" for c, n in REPORTED["rain_day_counts"].items()
    )
    print(f"Rain split:   {split}  (report: {reported_split})")
    print()

    w1 = welch_rain_test(pooled, rain_threshold_mm=LIGHT_RAIN_MM)
    print("[1] Welch's t-test, rain vs. no-rain (any rain counts as rain)")
    print(
        f"    dry mean {w1['dry_mean_pct']:+.2f}% (n={w1['n_dry']}), "
        f"wet mean {w1['wet_mean_pct']:+.2f}% (n={w1['n_wet']}), "
        f"p = {w1['p']:.3f}   (report: p = 0.025, +3.9% dry / -4.4% wet)"
    )

    w2 = welch_rain_test(pooled, rain_threshold_mm=MODERATE_RAIN_MM)
    print("[2] Welch's t-test, light rain reclassified as no-rain")
    print(
        f"    dry mean {w2['dry_mean_pct']:+.2f}% (n={w2['n_dry']}), "
        f"wet mean {w2['wet_mean_pct']:+.2f}% (n={w2['n_wet']}), "
        f"p = {w2['p']:.3f}   (report: p = 0.07, +1.44% vs. -6.25%)"
    )

    wind = wind_regression(pooled)
    print("[3] Simple linear regression, wind -> residual attendance")
    print(
        f"    slope {wind['slope']:+.3f} %/(km/h), p = {wind['p']:.3f}"
        f"   (report: p = 0.334, not significant)"
    )

    rain_wind = rain_wind_regression(pooled)
    print("[4] Multiple regression, precipitation + wind -> residual attendance")
    print(
        f"    R^2 = {rain_wind['r_squared']:.3f}, p = {rain_wind['p']:.3f}"
        f"   (report: R^2 = 0.002, p = 0.974, not significant)"
    )
    print()
    print(
        "Conclusion of the original report: no statistically robust evidence\n"
        "that weather affects attendance; the one significant result depended\n"
        "on counting trivially small (0.1 mm) precipitation days as rainy and\n"
        "is likely noise from the small sample."
    )

    if figures:
        make_figures(pooled)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Weather vs. attendance statistical analysis."
    )
    parser.add_argument(
        "--data-dir",
        default=DATA_DIR,
        help=f"directory containing {ATTENDANCE_CSV} and {WEATHER_CSV} "
        f"(default: {DATA_DIR}/)",
    )
    parser.add_argument(
        "--figures",
        action="store_true",
        help="also save plots to figures/ (requires matplotlib)",
    )
    args = parser.parse_args(argv)

    data = load_data(args.data_dir)
    if data is None:
        print(
            f"Data files not found in '{args.data_dir}/'.\n"
            f"Expected: {args.data_dir}/{ATTENDANCE_CSV} and "
            f"{args.data_dir}/{WEATHER_CSV}\n"
            "(schema documented in this script's top docstring).\n"
            "The original observational data are not yet included and will\n"
            "be added.\n"
        )
        print_reported_reference()
        return 0

    run_analysis(data, figures=args.figures)
    return 0


if __name__ == "__main__":
    sys.exit(main())
