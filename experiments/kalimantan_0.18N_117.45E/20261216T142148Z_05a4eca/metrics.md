# transformer (transformer_baseline) — kalimantan_0.18N_117.45E — 20261216T142148Z_05a4eca

Source: `era5` · device: `cpu` · threads: 4 · git: `05a4eca`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`
Window: 48 h · output: `sigmoid` · loss: `l1`

Validation was used for early stopping and LR scheduling; **test is the honest hold-out**.

Training: 25 epoch(s), best epoch 19, best val MAE 11.218, early_stopped=True, 44577 parameters.

## `cloud_cover`
- **val**: MAE 11.218 · RMSE 19.553 · bias +6.451 · n 415872
  - MAE/h: {1: 6.23, 2: 7.92, 3: 9.07, 4: 9.86, 5: 10.38, 6: 10.72, 7: 10.99, 8: 11.24, 9: 11.4, 10: 11.54, 11: 11.65, 12: 11.77, 13: 11.87, 14: 11.93, 15: 12.0, 16: 12.06, 17: 12.13, 18: 12.18, 19: 12.25, 20: 12.32, 21: 12.37, 22: 12.42, 23: 12.46, 24: 12.49}
- **test**: MAE 13.354 · RMSE 22.235 · bias +7.109 · n 616128
  - MAE/h: {1: 6.68, 2: 8.85, 3: 10.34, 4: 11.37, 5: 12.11, 6: 12.59, 7: 12.96, 8: 13.3, 9: 13.54, 10: 13.72, 11: 13.85, 12: 14.05, 13: 14.19, 14: 14.32, 15: 14.4, 16: 14.54, 17: 14.67, 18: 14.74, 19: 14.83, 20: 14.96, 21: 15.04, 22: 15.08, 23: 15.13, 24: 15.21}

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261216T142148Z_05a4eca` for the baseline comparison.