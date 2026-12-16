# gru (gru_baseline) — kalimantan_0.18N_117.45E — 20261216T115910Z_05a4eca

Source: `era5` · device: `cpu` · threads: 4 · git: `05a4eca`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`
Window: 48 h · output: `sigmoid` · loss: `l1`

Validation was used for early stopping and LR scheduling; **test is the honest hold-out**.

Training: 23 epoch(s), best epoch 17, best val MAE 11.145, early_stopped=True, 26497 parameters.

## `cloud_cover`
- **val**: MAE 11.145 · RMSE 19.319 · bias +5.768 · n 415872
  - MAE/h: {1: 5.93, 2: 7.76, 3: 8.97, 4: 9.75, 5: 10.29, 6: 10.69, 7: 10.98, 8: 11.19, 9: 11.36, 10: 11.53, 11: 11.66, 12: 11.77, 13: 11.86, 14: 11.93, 15: 11.98, 16: 12.04, 17: 12.08, 18: 12.14, 19: 12.17, 20: 12.21, 21: 12.26, 22: 12.29, 23: 12.32, 24: 12.34}
- **test**: MAE 13.356 · RMSE 21.941 · bias +5.814 · n 616128
  - MAE/h: {1: 6.53, 2: 8.74, 3: 10.28, 4: 11.35, 5: 12.09, 6: 12.65, 7: 13.03, 8: 13.38, 9: 13.6, 10: 13.8, 11: 13.96, 12: 14.11, 13: 14.25, 14: 14.37, 15: 14.48, 16: 14.57, 17: 14.65, 18: 14.74, 19: 14.83, 20: 14.9, 21: 14.96, 22: 15.03, 23: 15.09, 24: 15.14}

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261216T115910Z_05a4eca` for the baseline comparison.