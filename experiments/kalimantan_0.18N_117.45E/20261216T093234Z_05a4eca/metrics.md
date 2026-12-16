# lstm (lstm_baseline) — kalimantan_0.18N_117.45E — 20261216T093234Z_05a4eca

Source: `era5` · device: `cpu` · threads: 4 · git: `05a4eca`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`
Window: 48 h · output: `sigmoid` · loss: `l1`

Validation was used for early stopping and LR scheduling; **test is the honest hold-out**.

Training: 21 epoch(s), best epoch 15, best val MAE 11.384, early_stopped=True, 33473 parameters.

## `cloud_cover`
- **val**: MAE 11.384 · RMSE 19.821 · bias +6.715 · n 415872
  - MAE/h: {1: 7.03, 2: 8.33, 3: 9.26, 4: 9.96, 5: 10.44, 6: 10.8, 7: 11.06, 8: 11.27, 9: 11.44, 10: 11.59, 11: 11.71, 12: 11.83, 13: 11.98, 14: 12.08, 15: 12.19, 16: 12.27, 17: 12.37, 18: 12.4, 19: 12.45, 20: 12.49, 21: 12.53, 22: 12.57, 23: 12.58, 24: 12.6}
- **test**: MAE 13.543 · RMSE 22.191 · bias +6.426 · n 616128
  - MAE/h: {1: 7.66, 2: 9.4, 3: 10.65, 4: 11.57, 5: 12.24, 6: 12.72, 7: 13.11, 8: 13.43, 9: 13.68, 10: 13.89, 11: 14.07, 12: 14.2, 13: 14.37, 14: 14.45, 15: 14.58, 16: 14.68, 17: 14.78, 18: 14.85, 19: 14.96, 20: 15.0, 21: 15.08, 22: 15.14, 23: 15.21, 24: 15.28}

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261216T093234Z_05a4eca` for the baseline comparison.