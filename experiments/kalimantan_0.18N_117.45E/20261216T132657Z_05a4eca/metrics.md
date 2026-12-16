# gru (gru_baseline) — kalimantan_0.18N_117.45E — 20261216T132657Z_05a4eca

Source: `era5` · device: `cpu` · threads: 4 · git: `05a4eca`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`
Window: 48 h · output: `sigmoid` · loss: `l1`

Validation was used for early stopping and LR scheduling; **test is the honest hold-out**.

Training: 25 epoch(s), best epoch 19, best val MAE 11.208, early_stopped=True, 26497 parameters.

## `cloud_cover`
- **val**: MAE 11.208 · RMSE 19.532 · bias +6.220 · n 415872
  - MAE/h: {1: 6.05, 2: 7.77, 3: 8.97, 4: 9.79, 5: 10.3, 6: 10.69, 7: 10.97, 8: 11.17, 9: 11.34, 10: 11.48, 11: 11.61, 12: 11.72, 13: 11.84, 14: 11.95, 15: 12.06, 16: 12.16, 17: 12.26, 18: 12.29, 19: 12.34, 20: 12.39, 21: 12.43, 22: 12.45, 23: 12.48, 24: 12.48}
- **test**: MAE 13.482 · RMSE 22.153 · bias +6.502 · n 616128
  - MAE/h: {1: 6.66, 2: 8.88, 3: 10.46, 4: 11.54, 5: 12.27, 6: 12.78, 7: 13.17, 8: 13.48, 9: 13.71, 10: 13.89, 11: 14.05, 12: 14.19, 13: 14.32, 14: 14.45, 15: 14.58, 16: 14.7, 17: 14.8, 18: 14.87, 19: 14.96, 20: 15.04, 21: 15.09, 22: 15.15, 23: 15.23, 24: 15.3}

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261216T132657Z_05a4eca` for the baseline comparison.