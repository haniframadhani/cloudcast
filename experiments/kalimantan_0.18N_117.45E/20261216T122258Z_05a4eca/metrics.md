# tcn (tcn_baseline) — kalimantan_0.18N_117.45E — 20261216T122258Z_05a4eca

Source: `era5` · device: `cpu` · threads: 4 · git: `05a4eca`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`
Window: 48 h · output: `sigmoid` · loss: `l1`

Validation was used for early stopping and LR scheduling; **test is the honest hold-out**.

Training: 20 epoch(s), best epoch 14, best val MAE 11.159, early_stopped=True, 108225 parameters.

## `cloud_cover`
- **val**: MAE 11.159 · RMSE 19.167 · bias +5.578 · n 415872
  - MAE/h: {1: 5.98, 2: 7.77, 3: 8.98, 4: 9.76, 5: 10.3, 6: 10.69, 7: 10.95, 8: 11.15, 9: 11.31, 10: 11.46, 11: 11.59, 12: 11.69, 13: 11.82, 14: 11.9, 15: 11.98, 16: 12.04, 17: 12.11, 18: 12.17, 19: 12.22, 20: 12.26, 21: 12.37, 22: 12.4, 23: 12.46, 24: 12.45}
- **test**: MAE 13.348 · RMSE 21.803 · bias +6.083 · n 616128
  - MAE/h: {1: 6.61, 2: 8.81, 3: 10.35, 4: 11.41, 5: 12.14, 6: 12.65, 7: 13.03, 8: 13.32, 9: 13.58, 10: 13.75, 11: 13.94, 12: 14.06, 13: 14.2, 14: 14.3, 15: 14.41, 16: 14.48, 17: 14.58, 18: 14.69, 19: 14.79, 20: 14.87, 21: 14.98, 22: 15.06, 23: 15.15, 24: 15.19}

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261216T122258Z_05a4eca` for the baseline comparison.