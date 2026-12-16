# lstm (lstm_baseline) — kalimantan_0.18N_117.45E — 20261216T134040Z_05a4eca

Source: `era5` · device: `cpu` · threads: 4 · git: `05a4eca`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`
Window: 48 h · output: `sigmoid` · loss: `l1`

Validation was used for early stopping and LR scheduling; **test is the honest hold-out**.

Training: 20 epoch(s), best epoch 14, best val MAE 11.366, early_stopped=True, 33473 parameters.

## `cloud_cover`
- **val**: MAE 11.366 · RMSE 19.892 · bias +6.843 · n 415872
  - MAE/h: {1: 6.57, 2: 8.06, 3: 9.18, 4: 9.94, 5: 10.45, 6: 10.85, 7: 11.12, 8: 11.33, 9: 11.52, 10: 11.65, 11: 11.77, 12: 11.91, 13: 12.02, 14: 12.11, 15: 12.21, 16: 12.29, 17: 12.34, 18: 12.38, 19: 12.42, 20: 12.48, 21: 12.52, 22: 12.54, 23: 12.56, 24: 12.57}
- **test**: MAE 13.517 · RMSE 22.387 · bias +7.161 · n 616128
  - MAE/h: {1: 7.16, 2: 9.12, 3: 10.59, 4: 11.58, 5: 12.27, 6: 12.77, 7: 13.15, 8: 13.44, 9: 13.7, 10: 13.87, 11: 14.05, 12: 14.18, 13: 14.34, 14: 14.45, 15: 14.58, 16: 14.69, 17: 14.78, 18: 14.86, 19: 14.96, 20: 15.04, 21: 15.11, 22: 15.17, 23: 15.25, 24: 15.3}

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261216T134040Z_05a4eca` for the baseline comparison.