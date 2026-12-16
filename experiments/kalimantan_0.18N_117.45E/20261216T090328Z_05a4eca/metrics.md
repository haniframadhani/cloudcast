# gru (gru_baseline) — kalimantan_0.18N_117.45E — 20261216T090328Z_05a4eca

Source: `era5` · device: `cpu` · threads: 4 · git: `05a4eca`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`
Window: 48 h · output: `sigmoid` · loss: `l1`

Validation was used for early stopping and LR scheduling; **test is the honest hold-out**.

Training: 21 epoch(s), best epoch 15, best val MAE 11.107, early_stopped=True, 26497 parameters.

## `cloud_cover`
- **val**: MAE 11.107 · RMSE 19.410 · bias +6.122 · n 415872
  - MAE/h: {1: 5.95, 2: 7.77, 3: 8.95, 4: 9.73, 5: 10.25, 6: 10.64, 7: 10.89, 8: 11.1, 9: 11.28, 10: 11.41, 11: 11.54, 12: 11.63, 13: 11.73, 14: 11.83, 15: 11.92, 16: 12.0, 17: 12.08, 18: 12.15, 19: 12.18, 20: 12.23, 21: 12.29, 22: 12.31, 23: 12.35, 24: 12.37}
- **test**: MAE 13.356 · RMSE 22.119 · bias +6.769 · n 616128
  - MAE/h: {1: 6.67, 2: 8.9, 3: 10.41, 4: 11.44, 5: 12.16, 6: 12.66, 7: 13.0, 8: 13.31, 9: 13.54, 10: 13.75, 11: 13.93, 12: 14.05, 13: 14.18, 14: 14.29, 15: 14.41, 16: 14.52, 17: 14.62, 18: 14.73, 19: 14.82, 20: 14.89, 21: 14.97, 22: 15.04, 23: 15.1, 24: 15.17}

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261216T090328Z_05a4eca` for the baseline comparison.