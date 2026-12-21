# tcn (tcn_baseline) — kalimantan_0.18N_117.45E — 20261220T071146Z_106fd7b

Source: `era5` · device: `cpu` · threads: 4 · git: `106fd7b`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`
Window: 48 h · output: `sigmoid` · loss: `l1`

Validation was used for early stopping and LR scheduling; **test is the honest hold-out**.

Training: 20 epoch(s), best epoch 14, best val MAE 11.150, early_stopped=True, 108673 parameters.

## `cloud_cover`
- **val**: MAE 11.150 · RMSE 19.618 · bias +6.704 · n 415872
  - MAE/h: {1: 6.1, 2: 7.81, 3: 8.99, 4: 9.74, 5: 10.27, 6: 10.66, 7: 10.91, 8: 11.15, 9: 11.36, 10: 11.51, 11: 11.62, 12: 11.75, 13: 11.86, 14: 11.94, 15: 11.97, 16: 12.03, 17: 12.08, 18: 12.13, 19: 12.18, 20: 12.24, 21: 12.28, 22: 12.32, 23: 12.34, 24: 12.38}
- **test**: MAE 13.270 · RMSE 22.015 · bias +6.551 · n 616128
  - MAE/h: {1: 6.59, 2: 8.77, 3: 10.29, 4: 11.33, 5: 12.1, 6: 12.6, 7: 12.99, 8: 13.3, 9: 13.54, 10: 13.73, 11: 13.88, 12: 14.0, 13: 14.13, 14: 14.23, 15: 14.33, 16: 14.42, 17: 14.52, 18: 14.6, 19: 14.67, 20: 14.76, 21: 14.83, 22: 14.91, 23: 14.95, 24: 15.02}

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261220T071146Z_106fd7b` for the baseline comparison.