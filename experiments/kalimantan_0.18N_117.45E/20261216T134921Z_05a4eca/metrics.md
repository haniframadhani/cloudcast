# tcn (tcn_baseline) — kalimantan_0.18N_117.45E — 20261216T134921Z_05a4eca

Source: `era5` · device: `cpu` · threads: 4 · git: `05a4eca`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`
Window: 48 h · output: `sigmoid` · loss: `l1`

Validation was used for early stopping and LR scheduling; **test is the honest hold-out**.

Training: 21 epoch(s), best epoch 15, best val MAE 11.138, early_stopped=True, 108225 parameters.

## `cloud_cover`
- **val**: MAE 11.138 · RMSE 19.241 · bias +5.567 · n 415872
  - MAE/h: {1: 5.95, 2: 7.72, 3: 8.91, 4: 9.7, 5: 10.23, 6: 10.65, 7: 10.93, 8: 11.18, 9: 11.33, 10: 11.46, 11: 11.59, 12: 11.69, 13: 11.82, 14: 11.91, 15: 11.99, 16: 12.04, 17: 12.1, 18: 12.16, 19: 12.23, 20: 12.28, 21: 12.31, 22: 12.35, 23: 12.39, 24: 12.39}
- **test**: MAE 13.309 · RMSE 21.866 · bias +6.011 · n 616128
  - MAE/h: {1: 6.73, 2: 8.87, 3: 10.37, 4: 11.41, 5: 12.13, 6: 12.63, 7: 12.99, 8: 13.31, 9: 13.54, 10: 13.72, 11: 13.85, 12: 13.99, 13: 14.13, 14: 14.22, 15: 14.33, 16: 14.45, 17: 14.56, 18: 14.65, 19: 14.74, 20: 14.82, 21: 14.89, 22: 14.97, 23: 15.04, 24: 15.09}

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261216T134921Z_05a4eca` for the baseline comparison.