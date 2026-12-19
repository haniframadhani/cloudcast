# Observation validation — kalimantan_0.18N_117.45E — 20261218T115539Z_5ed74f5

- Source: `station` (`/mnt/data/cloud_coverage_forecast/data/kalimantan_0.18N_117.45E/raw/observations/station_cloud.csv`)
- Target: `cloud_cover` · task `regression`
- Prediction rows: 1032000 · matched with observations: 44520
- Observation rows: 1855 raw, 1855 valid, 1855 used; clipped 0, duplicate timestamps averaged 0
- Distance filter: <= 100.0 km from the site (1855 → 1855 rows)

## `test` (n=44520)
- **Model vs observations**: MAE 20.713 · RMSE 25.691 · bias 17.169 · n 44520
- **Reanalysis vs observations**: MAE 21.329 · RMSE 26.402 · bias 12.170 · n 44520
- Skill of model vs reanalysis (1 − model MAE / reanalysis MAE; positive = model closer to observations): 0.029

| h | model MAE | reanalysis MAE | model bias | reanalysis bias | n |
|---|---|---|---|---|---|
| 1 | 20.48 | 21.33 | 13.07 | 12.17 | 1855 |
| 2 | 20.04 | 21.33 | 13.10 | 12.17 | 1855 |
| 3 | 20.03 | 21.33 | 13.72 | 12.17 | 1855 |
| 4 | 20.06 | 21.33 | 15.08 | 12.17 | 1855 |
| 5 | 19.86 | 21.33 | 15.70 | 12.17 | 1855 |
| 6 | 19.74 | 21.33 | 16.07 | 12.17 | 1855 |
| 7 | 19.77 | 21.33 | 16.17 | 12.17 | 1855 |
| 8 | 20.27 | 21.33 | 16.94 | 12.17 | 1855 |
| 9 | 20.42 | 21.33 | 17.17 | 12.17 | 1855 |
| 10 | 20.54 | 21.33 | 17.30 | 12.17 | 1855 |
| 11 | 20.70 | 21.33 | 17.27 | 12.17 | 1855 |
| 12 | 20.96 | 21.33 | 18.09 | 12.17 | 1855 |
| 13 | 21.00 | 21.33 | 18.07 | 12.17 | 1855 |
| 14 | 20.93 | 21.33 | 17.97 | 12.17 | 1855 |
| 15 | 20.76 | 21.33 | 17.56 | 12.17 | 1855 |
| 16 | 20.98 | 21.33 | 18.18 | 12.17 | 1855 |
| 17 | 21.18 | 21.33 | 18.52 | 12.17 | 1855 |
| 18 | 21.12 | 21.33 | 18.20 | 12.17 | 1855 |
| 19 | 20.99 | 21.33 | 18.27 | 12.17 | 1855 |
| 20 | 21.10 | 21.33 | 18.62 | 12.17 | 1855 |
| 21 | 21.38 | 21.33 | 18.99 | 12.17 | 1855 |
| 22 | 21.43 | 21.33 | 19.17 | 12.17 | 1855 |
| 23 | 21.57 | 21.33 | 19.20 | 12.17 | 1855 |
| 24 | 21.81 | 21.33 | 19.64 | 12.17 | 1855 |

Point metrics are in percent cloud-cover units. Observations are independent of the reanalysis training target; treat matched-row counts as the effective sample size.
