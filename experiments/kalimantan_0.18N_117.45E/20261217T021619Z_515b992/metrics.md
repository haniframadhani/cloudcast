# lightgbm — kalimantan_0.18N_117.45E — 20261217T021619Z_515b992

Source: `era5` · device: `cpu` · git: `515b992`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`
Task: `quantile` · quantiles: `[0.1, 0.5, 0.9]`

Validation was used for early stopping/search; **test is the honest hold-out**.

## `cloud_cover`
- **val**: MAE 11.072 · RMSE 19.391 · bias +6.480 · n 415872
  - MAE/h: {1: 5.08, 2: 7.35, 3: 8.73, 4: 9.61, 5: 10.17, 6: 10.58, 7: 10.88, 8: 11.09, 9: 11.28, 10: 11.47, 11: 11.58, 12: 11.72, 13: 11.84, 14: 11.9, 15: 12.01, 16: 12.12, 17: 12.13, 18: 12.18, 19: 12.26, 20: 12.29, 21: 12.33, 22: 12.36, 23: 12.37, 24: 12.4}
  - Probabilistic `cloud_cover` (val): CRPS 7.192 · pinball [q0.1 3.790, q0.5 5.536, q0.9 1.462]
    - 80% coverage 0.876 (target 0.80, ±0.05) · mean width 80% 34.086 · coverage by level [q0.1 0.124, q0.5 0.520, q0.9 1.000]
- **test**: MAE 13.551 · RMSE 22.093 · bias +6.043 · n 616128
  - MAE/h: {1: 5.61, 2: 8.34, 3: 10.1, 4: 11.26, 5: 12.17, 6: 12.83, 7: 13.14, 8: 13.55, 9: 13.88, 10: 13.92, 11: 14.29, 12: 14.39, 13: 14.55, 14: 14.74, 15: 14.87, 16: 14.93, 17: 15.06, 18: 15.09, 19: 15.26, 20: 15.25, 21: 15.38, 22: 15.48, 23: 15.58, 24: 15.56}
  - Probabilistic `cloud_cover` (test): CRPS 8.501 · pinball [q0.1 4.100, q0.5 6.776, q0.9 1.876]
    - 80% coverage 0.862 (target 0.80, ±0.05) · mean width 80% 39.699 · coverage by level [q0.1 0.139, q0.5 0.507, q0.9 1.000]

Calibration plots:
- `plots/val_cloud_cover_quantile_calibration.png`
- `plots/val_cloud_cover_coverage_80_by_horizon.png`
- `plots/test_cloud_cover_quantile_calibration.png`
- `plots/test_cloud_cover_coverage_80_by_horizon.png`

### Top features — `cloud_cover`
- cloud_cover_high_roll_mean_3h: 1818391.144
- cloud_cover_lag_0h: 1538711.499
- cloud_cover_high_lag_0h: 1153748.034
- cloud_cover_roll_mean_24h: 744697.094
- total_column_integrated_water_vapour_now: 709463.247
- cloud_cover_roll_mean_3h: 651095.507
- cloud_cover_roll_mean_12h: 573886.820
- soil_moisture_0_to_7cm_now: 386186.584
- cloud_cover_high_roll_mean_6h: 277356.265
- cloud_cover_roll_mean_6h: 245967.998

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261217T021619Z_515b992` for the baseline comparison.