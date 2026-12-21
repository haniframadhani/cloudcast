# tcn (tcn_baseline) — kalimantan_0.18N_117.45E — 20261220T231301Z_106fd7b

Source: `era5` · device: `cpu` · threads: 4 · git: `106fd7b`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`
Window: 48 h · output: `sigmoid` · loss: `l1`

Validation was used for early stopping and LR scheduling; **test is the honest hold-out**.

Training: 20 epoch(s), best epoch 14, best val MAE 11.156, early_stopped=True, 108673 parameters.

## `cloud_cover`
- **val**: MAE 11.156 · RMSE 19.417 · bias +6.072 · n 415872
  - MAE/h: {1: 6.07, 2: 7.88, 3: 9.08, 4: 9.8, 5: 10.33, 6: 10.7, 7: 10.97, 8: 11.16, 9: 11.33, 10: 11.45, 11: 11.57, 12: 11.68, 13: 11.78, 14: 11.87, 15: 11.97, 16: 12.04, 17: 12.11, 18: 12.15, 19: 12.2, 20: 12.25, 21: 12.3, 22: 12.32, 23: 12.34, 24: 12.37}
- **test**: MAE 13.413 · RMSE 22.048 · bias +6.584 · n 616128
  - MAE/h: {1: 6.79, 2: 9.01, 3: 10.51, 4: 11.48, 5: 12.2, 6: 12.73, 7: 13.09, 8: 13.36, 9: 13.62, 10: 13.83, 11: 13.99, 12: 14.14, 13: 14.3, 14: 14.4, 15: 14.51, 16: 14.57, 17: 14.67, 18: 14.74, 19: 14.84, 20: 14.9, 21: 14.97, 22: 15.03, 23: 15.09, 24: 15.17}

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261220T231301Z_106fd7b` for the baseline comparison.