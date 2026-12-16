# tcn (tcn_baseline) — kalimantan_0.18N_117.45E — 20261216T095656Z_05a4eca

Source: `era5` · device: `cpu` · threads: 4 · git: `05a4eca`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`
Window: 48 h · output: `sigmoid` · loss: `l1`

Validation was used for early stopping and LR scheduling; **test is the honest hold-out**.

Training: 19 epoch(s), best epoch 13, best val MAE 11.253, early_stopped=True, 108225 parameters.

## `cloud_cover`
- **val**: MAE 11.253 · RMSE 19.414 · bias +5.657 · n 415872
  - MAE/h: {1: 5.84, 2: 7.74, 3: 9.01, 4: 9.81, 5: 10.37, 6: 10.77, 7: 11.07, 8: 11.27, 9: 11.46, 10: 11.59, 11: 11.7, 12: 11.81, 13: 11.91, 14: 12.01, 15: 12.1, 16: 12.17, 17: 12.24, 18: 12.31, 19: 12.36, 20: 12.42, 21: 12.47, 22: 12.52, 23: 12.55, 24: 12.55}
- **test**: MAE 13.287 · RMSE 21.989 · bias +6.691 · n 616128
  - MAE/h: {1: 6.49, 2: 8.73, 3: 10.33, 4: 11.35, 5: 12.08, 6: 12.59, 7: 12.96, 8: 13.21, 9: 13.46, 10: 13.65, 11: 13.82, 12: 13.95, 13: 14.1, 14: 14.24, 15: 14.35, 16: 14.47, 17: 14.56, 18: 14.69, 19: 14.77, 20: 14.86, 21: 14.94, 22: 15.02, 23: 15.1, 24: 15.16}

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261216T095656Z_05a4eca` for the baseline comparison.