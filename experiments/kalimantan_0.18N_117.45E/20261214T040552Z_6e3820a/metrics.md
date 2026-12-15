# lightgbm — kalimantan_0.18N_117.45E — 20261214T040552Z_6e3820a

Source: `era5` · device: `cpu` · git: `6e3820a`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`

Validation was used for early stopping/search; **test is the honest hold-out**.

## `cloud_cover`
- **val**: MAE 11.067 · RMSE 19.367 · bias +6.436 · n 415872
  - MAE/h: {1: 5.09, 2: 7.32, 3: 8.74, 4: 9.63, 5: 10.15, 6: 10.58, 7: 10.88, 8: 11.1, 9: 11.27, 10: 11.43, 11: 11.58, 12: 11.69, 13: 11.82, 14: 11.89, 15: 12.02, 16: 12.1, 17: 12.15, 18: 12.19, 19: 12.23, 20: 12.29, 21: 12.32, 22: 12.36, 23: 12.37, 24: 12.39}
- **test**: MAE 13.564 · RMSE 22.074 · bias +5.949 · n 616128
  - MAE/h: {1: 5.62, 2: 8.29, 3: 10.07, 4: 11.28, 5: 12.08, 6: 12.87, 7: 13.21, 8: 13.63, 9: 13.89, 10: 14.01, 11: 14.25, 12: 14.52, 13: 14.64, 14: 14.71, 15: 14.82, 16: 14.97, 17: 15.07, 18: 15.08, 19: 15.2, 20: 15.28, 21: 15.41, 22: 15.47, 23: 15.48, 24: 15.67}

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

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261214T040552Z_6e3820a` for the baseline comparison.