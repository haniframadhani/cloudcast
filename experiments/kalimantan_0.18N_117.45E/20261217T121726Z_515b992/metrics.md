# gru (gru_quantile) — kalimantan_0.18N_117.45E — 20261217T121726Z_515b992

Source: `era5` · device: `cpu` · threads: 4 · git: `515b992`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`
Window: 48 h · output: `sigmoid` · loss: `pinball`
Task: `quantile` · quantiles: `[0.1, 0.5, 0.9]`

Validation was used for early stopping and LR scheduling; **test is the honest hold-out**.

Training: 25 epoch(s), best epoch 19, best val MAE 11.128, early_stopped=True, 26627 parameters.

## `cloud_cover`
- **val**: MAE 11.128 · RMSE 19.363 · bias +6.175 · n 415872
  - MAE/h: {1: 5.94, 2: 7.72, 3: 8.99, 4: 9.78, 5: 10.28, 6: 10.66, 7: 10.92, 8: 11.14, 9: 11.33, 10: 11.47, 11: 11.58, 12: 11.71, 13: 11.8, 14: 11.9, 15: 11.98, 16: 12.07, 17: 12.12, 18: 12.16, 19: 12.19, 20: 12.21, 21: 12.24, 22: 12.26, 23: 12.31, 24: 12.33}
  - Probabilistic `cloud_cover` (val): CRPS 7.164 · pinball [q0.1 3.775, q0.5 5.564, q0.9 1.407]
    - 80% coverage 0.682 (target 0.80, ±0.05) · mean width 80% 34.729 · coverage by level [q0.1 0.114, q0.5 0.516, q0.9 0.796]
- **test**: MAE 13.390 · RMSE 22.100 · bias +6.403 · n 616128
  - MAE/h: {1: 6.5, 2: 8.71, 3: 10.29, 4: 11.35, 5: 12.09, 6: 12.64, 7: 13.02, 8: 13.36, 9: 13.58, 10: 13.79, 11: 13.96, 12: 14.13, 13: 14.28, 14: 14.43, 15: 14.55, 16: 14.65, 17: 14.72, 18: 14.81, 19: 14.9, 20: 14.97, 21: 15.04, 22: 15.13, 23: 15.19, 24: 15.27}
  - Probabilistic `cloud_cover` (test): CRPS 8.414 · pinball [q0.1 4.132, q0.5 6.695, q0.9 1.794]
    - 80% coverage 0.667 (target 0.80, ±0.05) · mean width 80% 39.787 · coverage by level [q0.1 0.130, q0.5 0.520, q0.9 0.797]

Calibration plots:
- `plots/val_cloud_cover_quantile_calibration.png`
- `plots/val_cloud_cover_coverage_80_by_horizon.png`
- `plots/test_cloud_cover_quantile_calibration.png`
- `plots/test_cloud_cover_coverage_80_by_horizon.png`

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261217T121726Z_515b992` for the baseline comparison.