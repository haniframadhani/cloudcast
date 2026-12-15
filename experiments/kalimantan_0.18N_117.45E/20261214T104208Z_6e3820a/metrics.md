# lightgbm — kalimantan_0.18N_117.45E — 20261214T104208Z_6e3820a

Source: `era5` · device: `cpu` · git: `6e3820a`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`

Validation was used for early stopping/search; **test is the honest hold-out**.

## `cloud_cover`
- **val**: MAE 12.168 · RMSE 18.066 · bias +0.920 · n 415872
  - MAE/h: {1: 5.18, 2: 7.66, 3: 9.32, 4: 10.32, 5: 10.96, 6: 11.42, 7: 11.77, 8: 12.1, 9: 12.36, 10: 12.55, 11: 12.7, 12: 12.85, 13: 12.96, 14: 13.09, 15: 13.25, 16: 13.31, 17: 13.47, 18: 13.57, 19: 13.67, 20: 13.77, 21: 13.84, 22: 13.92, 23: 13.98, 24: 13.99}
- **test**: MAE 14.552 · RMSE 20.841 · bias +0.979 · n 616128
  - MAE/h: {1: 5.76, 2: 8.86, 3: 10.96, 4: 12.12, 5: 13.06, 6: 13.58, 7: 13.98, 8: 14.44, 9: 14.79, 10: 15.08, 11: 15.24, 12: 15.46, 13: 16.01, 14: 16.06, 15: 16.16, 16: 16.07, 17: 16.01, 18: 16.25, 19: 16.23, 20: 16.38, 21: 16.45, 22: 16.65, 23: 16.77, 24: 16.89}

### Top features — `cloud_cover`
- cloud_cover_lag_0h: 5778689999.788
- cloud_cover_high_lag_0h: 3945081520.613
- cloud_cover_roll_mean_24h: 3815368343.912
- total_column_integrated_water_vapour_now: 3633225948.458
- cloud_cover_roll_mean_12h: 3061983473.427
- cloud_cover_roll_mean_3h: 1424371978.886
- cloud_cover_high_roll_mean_3h: 1212694347.684
- cloud_cover_roll_mean_6h: 875451677.256
- soil_moisture_0_to_7cm_now: 863466816.353
- issue_doy_cos: 578383042.958

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261214T104208Z_6e3820a` for the baseline comparison.