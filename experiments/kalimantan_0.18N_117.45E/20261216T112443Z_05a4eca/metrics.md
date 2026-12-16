# gru (gru_unbounded) — kalimantan_0.18N_117.45E — 20261216T112443Z_05a4eca

Source: `era5` · device: `cpu` · threads: 4 · git: `05a4eca`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`
Window: 48 h · output: `clip` · loss: `l1`

Validation was used for early stopping and LR scheduling; **test is the honest hold-out**.

Training: 25 epoch(s), best epoch 19, best val MAE 11.727, early_stopped=True, 26497 parameters.

## `cloud_cover`
- **val**: MAE 11.727 · RMSE 19.183 · bias +4.440 · n 415872
  - MAE/h: {1: 8.69, 2: 9.43, 3: 10.05, 4: 10.57, 5: 10.91, 6: 11.16, 7: 11.35, 8: 11.54, 9: 11.71, 10: 11.85, 11: 11.96, 12: 12.06, 13: 12.14, 14: 12.25, 15: 12.34, 16: 12.38, 17: 12.45, 18: 12.54, 19: 12.54, 20: 12.61, 21: 12.65, 22: 12.7, 23: 12.77, 24: 12.79}
- **test**: MAE 13.883 · RMSE 21.998 · bias +5.669 · n 616128
  - MAE/h: {1: 9.58, 2: 10.54, 3: 11.39, 4: 12.15, 5: 12.71, 6: 13.07, 7: 13.35, 8: 13.64, 9: 13.93, 10: 14.14, 11: 14.27, 12: 14.39, 13: 14.48, 14: 14.62, 15: 14.74, 16: 14.77, 17: 14.9, 18: 15.03, 19: 15.04, 20: 15.13, 21: 15.17, 22: 15.29, 23: 15.39, 24: 15.46}

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261216T112443Z_05a4eca` for the baseline comparison.