# transformer (transformer_baseline) — kalimantan_0.18N_117.45E — 20261216T103959Z_05a4eca

Source: `era5` · device: `cpu` · threads: 4 · git: `05a4eca`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`
Window: 48 h · output: `sigmoid` · loss: `l1`

Validation was used for early stopping and LR scheduling; **test is the honest hold-out**.

Training: 20 epoch(s), best epoch 14, best val MAE 11.260, early_stopped=True, 44577 parameters.

## `cloud_cover`
- **val**: MAE 11.260 · RMSE 19.280 · bias +4.996 · n 415872
  - MAE/h: {1: 6.07, 2: 7.85, 3: 9.07, 4: 9.82, 5: 10.35, 6: 10.74, 7: 11.03, 8: 11.24, 9: 11.43, 10: 11.58, 11: 11.7, 12: 11.82, 13: 11.91, 14: 12.02, 15: 12.09, 16: 12.15, 17: 12.21, 18: 12.26, 19: 12.35, 20: 12.4, 21: 12.46, 22: 12.53, 23: 12.58, 24: 12.58}
- **test**: MAE 13.353 · RMSE 21.927 · bias +5.667 · n 616128
  - MAE/h: {1: 6.73, 2: 8.9, 3: 10.4, 4: 11.41, 5: 12.11, 6: 12.61, 7: 12.97, 8: 13.27, 9: 13.53, 10: 13.73, 11: 13.89, 12: 14.06, 13: 14.2, 14: 14.32, 15: 14.43, 16: 14.54, 17: 14.63, 18: 14.74, 19: 14.81, 20: 14.89, 21: 14.97, 22: 15.03, 23: 15.11, 24: 15.18}

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261216T103959Z_05a4eca` for the baseline comparison.