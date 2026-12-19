# Observation validation — kalimantan_0.18N_117.45E — 20261218T115539Z_5ed74f5

- Source: `satellite` (`/mnt/data/cloud_coverage_forecast/data/kalimantan_0.18N_117.45E/raw/observations/satellite_cloud.parquet`)
- Target: `cloud_cover` · task `regression`
- Prediction rows: 1032000 · matched with observations: 578304
- Observation rows: 24096 raw, 24096 valid, 24096 used; clipped 0, duplicate timestamps averaged 0

## `test` (n=578304)
- **Model vs observations**: MAE 14.777 · RMSE 23.777 · bias 7.269 · n 578304
- **Reanalysis vs observations**: MAE 14.284 · RMSE 22.951 · bias 0.804 · n 578304
- Skill of model vs reanalysis (1 − model MAE / reanalysis MAE; positive = model closer to observations): -0.035

| h | model MAE | reanalysis MAE | model bias | reanalysis bias | n |
|---|---|---|---|---|---|
| 1 | 13.45 | 14.28 | 2.84 | 0.80 | 24096 |
| 2 | 13.43 | 14.28 | 3.43 | 0.80 | 24096 |
| 3 | 13.58 | 14.28 | 4.21 | 0.80 | 24096 |
| 4 | 13.73 | 14.28 | 5.11 | 0.80 | 24096 |
| 5 | 13.84 | 14.28 | 5.85 | 0.80 | 24096 |
| 6 | 14.02 | 14.28 | 6.38 | 0.80 | 24096 |
| 7 | 14.17 | 14.28 | 6.53 | 0.80 | 24096 |
| 8 | 14.39 | 14.28 | 6.93 | 0.80 | 24096 |
| 9 | 14.52 | 14.28 | 7.21 | 0.80 | 24096 |
| 10 | 14.60 | 14.28 | 7.45 | 0.80 | 24096 |
| 11 | 14.69 | 14.28 | 7.37 | 0.80 | 24096 |
| 12 | 14.90 | 14.28 | 7.92 | 0.80 | 24096 |
| 13 | 14.97 | 14.28 | 7.97 | 0.80 | 24096 |
| 14 | 15.09 | 14.28 | 8.21 | 0.80 | 24096 |
| 15 | 15.17 | 14.28 | 8.03 | 0.80 | 24096 |
| 16 | 15.35 | 14.28 | 8.09 | 0.80 | 24096 |
| 17 | 15.41 | 14.28 | 8.48 | 0.80 | 24096 |
| 18 | 15.46 | 14.28 | 8.40 | 0.80 | 24096 |
| 19 | 15.50 | 14.28 | 8.44 | 0.80 | 24096 |
| 20 | 15.60 | 14.28 | 8.71 | 0.80 | 24096 |
| 21 | 15.63 | 14.28 | 9.07 | 0.80 | 24096 |
| 22 | 15.67 | 14.28 | 9.19 | 0.80 | 24096 |
| 23 | 15.69 | 14.28 | 9.20 | 0.80 | 24096 |
| 24 | 15.78 | 14.28 | 9.46 | 0.80 | 24096 |

Point metrics are in percent cloud-cover units. Observations are independent of the reanalysis training target; treat matched-row counts as the effective sample size.
