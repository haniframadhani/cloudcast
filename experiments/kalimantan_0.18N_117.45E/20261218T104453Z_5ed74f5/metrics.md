# lightgbm — kalimantan_0.18N_117.45E — 20261218T104453Z_5ed74f5

Source: `era5` · device: `cpu` · git: `5ed74f5`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`
Task: `regression`

Validation was used for early stopping/search; **test is the honest hold-out**.

## `cloud_cover`
- **val**: MAE 11.067 · RMSE 19.522 · bias +6.850 · n 415872
  - MAE/h: {1: 5.08, 2: 7.38, 3: 8.78, 4: 9.62, 5: 10.17, 6: 10.59, 7: 10.88, 8: 11.1, 9: 11.3, 10: 11.45, 11: 11.59, 12: 11.75, 13: 11.8, 14: 11.92, 15: 12.0, 16: 12.07, 17: 12.13, 18: 12.19, 19: 12.23, 20: 12.27, 21: 12.3, 22: 12.33, 23: 12.36, 24: 12.3}
- **test**: MAE 13.558 · RMSE 22.069 · bias +5.979 · n 616128
  - MAE/h: {1: 5.61, 2: 8.37, 3: 10.11, 4: 11.3, 5: 12.12, 6: 12.75, 7: 13.24, 8: 13.44, 9: 13.83, 10: 14.1, 11: 14.22, 12: 14.52, 13: 14.65, 14: 14.72, 15: 14.84, 16: 14.91, 17: 15.13, 18: 15.12, 19: 15.19, 20: 15.34, 21: 15.37, 22: 15.45, 23: 15.51, 24: 15.55}

- Warning: NWP features start at 2023-12-31T00:00:00+00:00 after the train split starts at 1939-12-31T16:00:00+00:00; rows before NWP coverage have NaN NWP features (splits were not changed)

### Top features — `cloud_cover`
- cloud_cover_high_roll_mean_3h: 19898307.058
- cloud_cover_lag_0h: 14938559.505
- cloud_cover_high_lag_0h: 13769484.379
- cloud_cover_roll_mean_24h: 7388719.837
- cloud_cover_roll_mean_3h: 7250042.360
- total_column_integrated_water_vapour_now: 6181728.980
- cloud_cover_roll_mean_12h: 5619886.449
- soil_moisture_0_to_7cm_now: 3689355.944
- cloud_cover_high_roll_mean_6h: 3588650.457
- cloud_cover_roll_mean_6h: 2827755.180

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261218T104453Z_5ed74f5` for the baseline comparison.