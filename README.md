# Weather vs. Attendance — A Statistical Analysis

Does bad weather make people skip a regularly scheduled session? A statistical study of 32 attendance observations against local weather — detrending, WMO/NWS rain classification, Welch's t-tests, and regression.

## Files

- [`weather_attendance_analysis.py`](weather_attendance_analysis.py) — the analysis code: per-group detrending, rain classification, Welch's t-tests, wind regression, and rain+wind multiple regression
- [`WRITEUP.md`](WRITEUP.md) — the full written analysis and findings
- [`requirements.txt`](requirements.txt) — Python dependencies

## Summary

**Data:** 32 usable attendance headcounts derived from photographs of two large twice-weekly sessions (33 photographed; one blurry photo from Feb 6, 2025 excluded) — one group of 89 people meeting Mon/Wed and one group of 230 people meeting Tue/Thu, in two different buildings. Weather came from the [Open-Meteo API](https://open-meteo.com/) by each building's latitude/longitude: max/min temperature, precipitation sum, and max wind.

**Method:** linear regression detrends the gradual attendance decay over the multi-month span; attendance is converted to a percentage of group size so both groups can be combined. Rain days classified per WMO/NWS thresholds (light 0.1–2.6 mm, moderate 2.6–7.6 mm, heavy ≥ 7.6 mm; sample split 17 no-rain / 9 light / 2 moderate / 4 heavy). Welch's t-test compares rain vs. no-rain residuals; linear regression tests wind; multiple regression tests rain + wind together.

**Results:** with all rain counted, rain vs. no-rain gives p = 0.025 (significant; residual +3.9% on dry days vs. −4.4% on wet days) — but reclassifying light rain as no-rain gives p = 0.07 (not significant). Wind: p = 0.334 (ns). Rain + wind multiple regression: R² = 0.002, p = 0.974 (ns).

**Conclusion:** no statistically robust evidence that weather affects attendance. The initially significant result was driven by trivially small (0.1 mm) "rain" days and is likely noise from the small sample; the writeup recommends collecting more data.

## Running the analysis

```bash
pip install -r requirements.txt
python weather_attendance_analysis.py            # add --figures to save plots
```

The script reads `data/attendance.csv` and `data/weather.csv` (the CSV schema — column names and units — is documented in the script's top docstring). If the data files are absent, it prints the expected schema and the results reported in the writeup instead of failing.

## Data note

Analysis code reconstructed from the original project report; the original notebook and observational data are not yet included and will be added.

## License

MIT — see [LICENSE](LICENSE).
