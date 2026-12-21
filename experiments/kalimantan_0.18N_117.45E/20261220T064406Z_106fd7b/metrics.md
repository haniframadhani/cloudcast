# tcn (tcn_baseline) — kalimantan_0.18N_117.45E — 20261220T064406Z_106fd7b

Source: `era5` · device: `cpu` · threads: 4 · git: `106fd7b`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`
Window: 48 h · output: `sigmoid` · loss: `l1`

Validation was used for early stopping and LR scheduling; **test is the honest hold-out**.

Training: 21 epoch(s), best epoch 15, best val MAE 11.154, early_stopped=True, 108673 parameters.

## `cloud_cover`
- **val**: MAE 11.154 · RMSE 19.622 · bias +7.003 · n 415872
  - MAE/h: {1: 6.23, 2: 7.95, 3: 9.12, 4: 9.85, 5: 10.39, 6: 10.73, 7: 10.96, 8: 11.19, 9: 11.36, 10: 11.5, 11: 11.57, 12: 11.69, 13: 11.8, 14: 11.84, 15: 11.9, 16: 11.97, 17: 12.05, 18: 12.1, 19: 12.14, 20: 12.19, 21: 12.23, 22: 12.28, 23: 12.31, 24: 12.37}
- **test**: MAE 13.282 · RMSE 22.043 · bias +7.081 · n 616128
  - MAE/h: {1: 6.72, 2: 8.83, 3: 10.34, 4: 11.38, 5: 12.12, 6: 12.58, 7: 12.95, 8: 13.3, 9: 13.56, 10: 13.74, 11: 13.87, 12: 14.0, 13: 14.12, 14: 14.22, 15: 14.31, 16: 14.41, 17: 14.51, 18: 14.61, 19: 14.68, 20: 14.76, 21: 14.81, 22: 14.91, 23: 14.98, 24: 15.05}

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261220T064406Z_106fd7b` for the baseline comparison.