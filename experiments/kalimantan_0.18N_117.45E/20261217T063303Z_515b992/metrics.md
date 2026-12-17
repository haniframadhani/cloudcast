# gru (gru_quantile) — kalimantan_0.18N_117.45E — 20261217T063303Z_515b992

Source: `era5` · device: `cpu` · threads: 4 · git: `515b992`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`
Window: 48 h · output: `sigmoid` · loss: `pinball`
Task: `quantile` · quantiles: `[0.1, 0.5, 0.9]`

Validation was used for early stopping and LR scheduling; **test is the honest hold-out**.

Training: 19 epoch(s), best epoch 13, best val MAE 11.174, early_stopped=True, 26627 parameters.

## `cloud_cover`
- **val**: MAE 11.174 · RMSE 19.393 · bias +6.014 · n 415872
  - MAE/h: {1: 6.0, 2: 7.81, 3: 8.99, 4: 9.75, 5: 10.23, 6: 10.61, 7: 10.91, 8: 11.14, 9: 11.31, 10: 11.47, 11: 11.61, 12: 11.72, 13: 11.83, 14: 11.93, 15: 12.02, 16: 12.11, 17: 12.18, 18: 12.24, 19: 12.28, 20: 12.34, 21: 12.38, 22: 12.42, 23: 12.44, 24: 12.47}
  - Probabilistic `cloud_cover` (val): CRPS 7.196 · pinball [q0.1 3.793, q0.5 5.587, q0.9 1.414]
    - 80% coverage 0.670 (target 0.80, ±0.05) · mean width 80% 34.041 · coverage by level [q0.1 0.119, q0.5 0.510, q0.9 0.788]
- **test**: MAE 13.373 · RMSE 22.045 · bias +6.565 · n 616128
  - MAE/h: {1: 6.58, 2: 8.84, 3: 10.35, 4: 11.37, 5: 12.06, 6: 12.57, 7: 12.97, 8: 13.31, 9: 13.54, 10: 13.75, 11: 13.95, 12: 14.08, 13: 14.22, 14: 14.34, 15: 14.46, 16: 14.57, 17: 14.67, 18: 14.78, 19: 14.89, 20: 14.97, 21: 15.05, 22: 15.13, 23: 15.21, 24: 15.27}
  - Probabilistic `cloud_cover` (test): CRPS 8.413 · pinball [q0.1 4.136, q0.5 6.687, q0.9 1.796]
    - 80% coverage 0.657 (target 0.80, ±0.05) · mean width 80% 38.555 · coverage by level [q0.1 0.139, q0.5 0.521, q0.9 0.796]

Calibration plots:
- `plots/val_cloud_cover_quantile_calibration.png`
- `plots/val_cloud_cover_coverage_80_by_horizon.png`
- `plots/test_cloud_cover_quantile_calibration.png`
- `plots/test_cloud_cover_coverage_80_by_horizon.png`

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261217T063303Z_515b992` for the baseline comparison.