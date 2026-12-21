# lstm (lstm_baseline) — kalimantan_0.18N_117.45E — 20261220T235310Z_106fd7b

Source: `era5` · device: `cpu` · threads: 4 · git: `106fd7b`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`
Window: 48 h · output: `sigmoid` · loss: `l1`

Validation was used for early stopping and LR scheduling; **test is the honest hold-out**.

Training: 19 epoch(s), best epoch 13, best val MAE 11.200, early_stopped=True, 35265 parameters.

## `cloud_cover`
- **val**: MAE 11.200 · RMSE 19.612 · bias +6.513 · n 415872
  - MAE/h: {1: 6.5, 2: 8.04, 3: 9.18, 4: 9.88, 5: 10.35, 6: 10.69, 7: 10.94, 8: 11.15, 9: 11.33, 10: 11.48, 11: 11.59, 12: 11.71, 13: 11.81, 14: 11.91, 15: 12.0, 16: 12.08, 17: 12.16, 18: 12.19, 19: 12.22, 20: 12.27, 21: 12.3, 22: 12.31, 23: 12.33, 24: 12.37}
- **test**: MAE 13.516 · RMSE 22.316 · bias +6.743 · n 616128
  - MAE/h: {1: 7.15, 2: 9.1, 3: 10.55, 4: 11.51, 5: 12.22, 6: 12.76, 7: 13.14, 8: 13.48, 9: 13.76, 10: 13.95, 11: 14.09, 12: 14.25, 13: 14.41, 14: 14.5, 15: 14.63, 16: 14.73, 17: 14.8, 18: 14.87, 19: 14.95, 20: 15.01, 21: 15.05, 22: 15.11, 23: 15.17, 24: 15.2}

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261220T235310Z_106fd7b` for the baseline comparison.