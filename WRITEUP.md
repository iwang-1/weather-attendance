# Does Weather Affect Attendance?

This project asks a simple question: do people skip a regularly scheduled session when the weather is bad? I analyzed attendance at two large twice-weekly sessions held in two different buildings — one group of 89 people meeting Mondays/Wednesdays, one group of 230 people meeting Tuesdays/Thursdays — against local weather on each meeting day.

## Data

- **Attendance:** headcounts derived from photographs of each session. 33 sessions were photographed; one (Feb 6, 2025) was too blurry to count, leaving 32 usable headcounts.
- **Weather:** the [Open-Meteo API](https://open-meteo.com/), queried by each building's latitude/longitude for the meeting days. Features: maximum and minimum temperature, precipitation sum, and maximum wind speed.

## Method

1. **Detrending:** attendance naturally decays over a multi-month span regardless of weather, so I fit a linear regression to the attendance trend and worked with the residuals (how far above or below trend each day was).
2. **Combining the two groups:** headcounts were converted to a percentage of each group's size so both series could be pooled.
3. **Rain classification:** meeting days were classified using WMO/NWS precipitation thresholds — light (0.1–2.6 mm), moderate (2.6–7.6 mm), heavy (≥ 7.6 mm) — giving 17 no-rain, 9 light, 2 moderate, and 4 heavy days.
4. **Tests:** Welch's t-test comparing detrended attendance on rain vs. no-rain days; simple linear regression for wind; multiple regression for rain and wind together.

## Results

| Test | Result |
|---|---|
| Rain vs. no-rain (any rain counts as rain) | p = 0.025 — significant; residual attendance averaged +3.9% on dry days vs. −4.4% on wet days |
| Rain vs. no-rain (light rain reclassified as no-rain) | p = 0.07 — not significant |
| Wind (linear regression) | p = 0.334 — not significant |
| Rain + wind (multiple regression) | R² = 0.002, p = 0.974 — not significant |

## Conclusion

There is no statistically robust evidence that weather affects attendance in this dataset. The one significant result depends entirely on counting trivially small (as little as 0.1 mm) precipitation days as "rainy" — reclassify those and the effect disappears. With only 32 observations, the apparent effect is most likely noise from the small sample. A longer observation window with more genuinely rainy days would be needed to detect a real effect, if one exists.

## Notes

The analysis code lives in [`weather_attendance/analysis.py`](weather_attendance/analysis.py). It was reconstructed from the original project report; the original notebook and observational data are not yet included and will be added.
