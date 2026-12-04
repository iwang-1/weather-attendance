# Attendance vs. Weather

[![CI](https://github.com/iwang-1/attendance-weather-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/iwang-1/attendance-weather-analysis/actions/workflows/ci.yml)

Does bad weather make people skip a regularly scheduled session? This is a small observational study of 32 attendance counts at two recurring sessions against daily weather. The headline finding is a negative one: a rain effect that looks significant (p = 0.025) disappears (p = 0.07) once trivially small 0.1 mm "rain" days are no longer counted as rain.

| Test | Result |
|---|---|
| Rain vs. no rain, any measurable rain counts | p = 0.025 (+3.9% dry vs. −4.4% wet) |
| Same test, light rain (<2.6 mm) counted as dry | p = 0.07, not significant |
| Max wind speed, simple regression | p = 0.334, not significant |
| Rain + wind, multiple regression | R² = 0.002, p = 0.974, not significant |

With 32 observations (17 dry, 9 light, 2 moderate, 4 heavy rain days) there is no robust evidence that weather moves attendance.

## Method

1. Fit a linear decay trend per group and keep the residuals, because attendance drifts down over the term regardless of weather.
2. Express residuals as a percentage of each group's size so the 230-person and 89-person groups pool into one sample.
3. Classify each day by precipitation (WMO/NWS thresholds: light 0.1–2.6 mm, moderate 2.6–7.6 mm, heavy ≥ 7.6 mm).
4. Run Welch's t-tests (rain vs. dry, twice with different rain definitions), a wind regression, and a rain + wind regression.

Headcounts come from photographs of each session (33 photographed, one blurry photo excluded). Weather comes from the [Open-Meteo API](https://open-meteo.com/) by each building's coordinates.

## Run it

```bash
pip install -r requirements.txt pytest
python -m pytest -q tests          # 18 offline tests on synthetic data
python -m weather_attendance       # runs on data/*.csv; add --figures to save plots
```

The tests check the pieces against synthetic data with a known answer: detrending leaves zero-mean, trend-free residuals; the t-test detects a planted rain effect and finds nothing when there is none; the regressions recover a planted slope; CSV loading joins weather by building and rejects unknown groups.

## What is and isn't here

The original observations are not published, so the published p-values above are **not reproduced by the code in this repo**. The analysis code was reconstructed from the original project report, and the tests verify its statistical behaviour on synthetic data only. Without `data/attendance.csv` and `data/weather.csv`, `python -m weather_attendance` prints the expected schema and the reported results instead of failing. Schemas are documented in the docstring at the top of [`weather_attendance/analysis.py`](weather_attendance/analysis.py).

| Path | Description |
|---|---|
| `weather_attendance/analysis.py` | Loading, detrending, rain classification, tests, figures, CLI |
| `tests/` | Offline unit tests |
| `WRITEUP.md` | The original written analysis |

MIT — see [`LICENSE`](LICENSE).
