# lightgbm — kalimantan_0.18N_117.45E — 20261215T115627Z_6e3820a

Source: `era5` · device: `cpu` · git: `6e3820a`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`

Validation was used for early stopping/search; **test is the honest hold-out**.

Bias calibration: a per-horizon offset fitted on validation is subtracted at predict time (test is untouched).

## `cloud_cover`
- **val**: MAE 12.788 · RMSE 18.198 · bias +0.000 · n 415872
  - MAE/h: {1: 5.39, 2: 8.06, 3: 9.85, 4: 11.0, 5: 11.68, 6: 12.18, 7: 12.59, 8: 12.89, 9: 13.11, 10: 13.29, 11: 13.52, 12: 13.64, 13: 13.74, 14: 13.81, 15: 13.91, 16: 14.01, 17: 14.13, 18: 14.21, 19: 14.23, 20: 14.29, 21: 14.25, 22: 14.36, 23: 14.36, 24: 14.41}
- **test**: MAE 15.145 · RMSE 21.202 · bias -0.486 · n 616128
  - MAE/h: {1: 5.92, 2: 9.02, 3: 11.14, 4: 12.62, 5: 13.53, 6: 14.45, 7: 14.84, 8: 15.35, 9: 15.58, 10: 15.68, 11: 16.0, 12: 16.3, 13: 16.35, 14: 16.39, 15: 16.49, 16: 16.66, 17: 16.81, 18: 16.81, 19: 16.97, 20: 17.07, 21: 17.22, 22: 17.35, 23: 17.34, 24: 17.61}

### Top features — `cloud_cover`
- cloud_cover_lag_0h: 14365925.374
- cloud_cover_high_roll_mean_3h: 12867416.664
- cloud_cover_high_lag_0h: 11980779.464
- cloud_cover_roll_mean_3h: 7406309.288
- cloud_cover_roll_mean_24h: 7109878.546
- total_column_integrated_water_vapour_now: 5744407.396
- cloud_cover_roll_mean_12h: 5660579.454
- soil_moisture_0_to_7cm_now: 3764107.653
- cloud_cover_roll_mean_6h: 2447012.180
- issue_doy_cos: 1643008.325

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261215T115627Z_6e3820a` for the baseline comparison.