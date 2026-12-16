# lstm (lstm_baseline) — kalimantan_0.18N_117.45E — 20261216T121217Z_05a4eca

Source: `era5` · device: `cpu` · threads: 4 · git: `05a4eca`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`
Window: 48 h · output: `sigmoid` · loss: `l1`

Validation was used for early stopping and LR scheduling; **test is the honest hold-out**.

Training: 24 epoch(s), best epoch 18, best val MAE 11.220, early_stopped=True, 33473 parameters.

## `cloud_cover`
- **val**: MAE 11.220 · RMSE 19.537 · bias +6.125 · n 415872
  - MAE/h: {1: 6.0, 2: 7.75, 3: 8.99, 4: 9.81, 5: 10.31, 6: 10.72, 7: 11.0, 8: 11.24, 9: 11.43, 10: 11.55, 11: 11.69, 12: 11.82, 13: 11.91, 14: 11.97, 15: 12.04, 16: 12.13, 17: 12.18, 18: 12.23, 19: 12.3, 20: 12.37, 21: 12.41, 22: 12.44, 23: 12.49, 24: 12.5}
- **test**: MAE 13.487 · RMSE 22.282 · bias +6.291 · n 616128
  - MAE/h: {1: 6.63, 2: 8.84, 3: 10.4, 4: 11.45, 5: 12.16, 6: 12.71, 7: 13.09, 8: 13.43, 9: 13.71, 10: 13.91, 11: 14.08, 12: 14.24, 13: 14.38, 14: 14.51, 15: 14.64, 16: 14.75, 17: 14.84, 18: 14.93, 19: 15.02, 20: 15.09, 21: 15.15, 22: 15.19, 23: 15.25, 24: 15.3}

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261216T121217Z_05a4eca` for the baseline comparison.