# transformer (transformer_baseline) — kalimantan_0.18N_117.45E — 20261216T125348Z_05a4eca

Source: `era5` · device: `cpu` · threads: 4 · git: `05a4eca`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`
Window: 48 h · output: `sigmoid` · loss: `l1`

Validation was used for early stopping and LR scheduling; **test is the honest hold-out**.

Training: 25 epoch(s), best epoch 24, best val MAE 11.213, early_stopped=False, 44577 parameters.

## `cloud_cover`
- **val**: MAE 11.213 · RMSE 19.476 · bias +6.204 · n 415872
  - MAE/h: {1: 6.11, 2: 7.84, 3: 9.02, 4: 9.8, 5: 10.32, 6: 10.71, 7: 11.0, 8: 11.22, 9: 11.4, 10: 11.57, 11: 11.68, 12: 11.78, 13: 11.88, 14: 11.94, 15: 12.03, 16: 12.09, 17: 12.15, 18: 12.24, 19: 12.31, 20: 12.35, 21: 12.37, 22: 12.41, 23: 12.43, 24: 12.46}
- **test**: MAE 13.311 · RMSE 21.997 · bias +6.479 · n 616128
  - MAE/h: {1: 6.43, 2: 8.67, 3: 10.22, 4: 11.3, 5: 12.06, 6: 12.59, 7: 12.98, 8: 13.31, 9: 13.55, 10: 13.74, 11: 13.9, 12: 14.06, 13: 14.19, 14: 14.28, 15: 14.39, 16: 14.51, 17: 14.62, 18: 14.73, 19: 14.82, 20: 14.9, 21: 14.97, 22: 15.03, 23: 15.07, 24: 15.13}

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261216T125348Z_05a4eca` for the baseline comparison.