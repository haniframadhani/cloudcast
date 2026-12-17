# gru (gru_quantile) — kalimantan_0.18N_117.45E — 20261217T120014Z_515b992

Source: `era5` · device: `cpu` · threads: 4 · git: `515b992`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`
Window: 48 h · output: `sigmoid` · loss: `pinball`
Task: `quantile` · quantiles: `[0.1, 0.5, 0.9]`

Validation was used for early stopping and LR scheduling; **test is the honest hold-out**.

Training: 23 epoch(s), best epoch 17, best val MAE 11.193, early_stopped=True, 26627 parameters.

## `cloud_cover`
- **val**: MAE 11.193 · RMSE 19.121 · bias +5.126 · n 415872
  - MAE/h: {1: 5.86, 2: 7.71, 3: 9.0, 4: 9.81, 5: 10.33, 6: 10.71, 7: 10.96, 8: 11.2, 9: 11.37, 10: 11.57, 11: 11.68, 12: 11.81, 13: 11.89, 14: 11.98, 15: 12.06, 16: 12.11, 17: 12.14, 18: 12.2, 19: 12.24, 20: 12.33, 21: 12.36, 22: 12.41, 23: 12.45, 24: 12.45}
  - Probabilistic `cloud_cover` (val): CRPS 7.221 · pinball [q0.1 3.826, q0.5 5.597, q0.9 1.409]
    - 80% coverage 0.634 (target 0.80, ±0.05) · mean width 80% 35.403 · coverage by level [q0.1 0.111, q0.5 0.490, q0.9 0.745]
- **test**: MAE 13.390 · RMSE 21.668 · bias +4.929 · n 616128
  - MAE/h: {1: 6.32, 2: 8.66, 3: 10.3, 4: 11.36, 5: 12.09, 6: 12.62, 7: 13.01, 8: 13.33, 9: 13.54, 10: 13.8, 11: 13.95, 12: 14.12, 13: 14.23, 14: 14.42, 15: 14.55, 16: 14.63, 17: 14.72, 18: 14.84, 19: 14.94, 20: 15.05, 21: 15.11, 22: 15.2, 23: 15.28, 24: 15.3}
  - Probabilistic `cloud_cover` (test): CRPS 8.400 · pinball [q0.1 4.106, q0.5 6.695, q0.9 1.799]
    - 80% coverage 0.632 (target 0.80, ±0.05) · mean width 80% 40.317 · coverage by level [q0.1 0.127, q0.5 0.490, q0.9 0.758]

Calibration plots:
- `plots/val_cloud_cover_quantile_calibration.png`
- `plots/val_cloud_cover_coverage_80_by_horizon.png`
- `plots/test_cloud_cover_quantile_calibration.png`
- `plots/test_cloud_cover_coverage_80_by_horizon.png`

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261217T120014Z_515b992` for the baseline comparison.