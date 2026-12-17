# lightgbm — kalimantan_0.18N_117.45E — 20261217T035203Z_515b992

Source: `era5` · device: `cpu` · git: `515b992`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`
Task: `classification` · calibration: `temperature`

Validation was used for early stopping/search; **test is the honest hold-out**.

## `cloud_cover`
- **val**: MAE 14.397 · RMSE 18.370 · bias -3.387 · n 415872
  - MAE/h: {1: 7.71, 2: 10.11, 3: 11.66, 4: 12.64, 5: 13.24, 6: 13.7, 7: 14.07, 8: 14.32, 9: 14.57, 10: 14.76, 11: 14.94, 12: 15.12, 13: 15.27, 14: 15.41, 15: 15.48, 16: 15.61, 17: 15.63, 18: 15.72, 19: 15.79, 20: 15.82, 21: 15.9, 22: 15.96, 23: 16.02, 24: 16.07}
  - Classification `cloud_cover` (val): accuracy 0.714 · macro-F1 0.382 · Brier 0.395 · log loss 0.717 · ECE 0.005
    - confusion rows=['clear', 'partly', 'mostly', 'overcast'] cols=['clear', 'partly', 'mostly', 'overcast']: [[2098, 893, 3467, 5062], [1334, 2386, 8724, 18132], [803, 1204, 19013, 67300], [451, 278, 11425, 273302]]
- **test**: MAE 16.078 · RMSE 20.734 · bias -1.857 · n 616128
  - MAE/h: {1: 8.19, 2: 10.97, 3: 12.74, 4: 13.92, 5: 14.61, 6: 15.15, 7: 15.64, 8: 15.93, 9: 16.17, 10: 16.35, 11: 16.54, 12: 16.84, 13: 17.03, 14: 17.29, 15: 17.35, 16: 17.51, 17: 17.55, 18: 17.65, 19: 17.81, 20: 17.94, 21: 18.07, 22: 18.1, 23: 18.22, 24: 18.3}
  - Classification `cloud_cover` (test): accuracy 0.672 · macro-F1 0.422 · Brier 0.438 · log loss 0.800 · ECE 0.013
    - confusion rows=['clear', 'partly', 'mostly', 'overcast'] cols=['clear', 'partly', 'mostly', 'overcast']: [[12784, 3756, 8188, 13240], [3967, 6411, 15817, 30181], [3415, 3441, 26558, 99378], [2032, 1337, 17399, 368224]]

Calibration plots:
- `plots/val_cloud_cover_reliability_top_label.png`
- `plots/val_cloud_cover_reliability_per_class.png`
- `plots/test_cloud_cover_reliability_top_label.png`
- `plots/test_cloud_cover_reliability_per_class.png`

### Top features — `cloud_cover`
- cloud_cover_lag_0h: 11000461.671
- cloud_cover_high_lag_0h: 9689946.315
- total_column_integrated_water_vapour_now: 7531677.395
- cloud_cover_roll_mean_24h: 6047030.218
- cloud_cover_roll_mean_12h: 5243717.591
- soil_moisture_0_to_7cm_now: 2061536.472
- cloud_cover_high_roll_mean_3h: 1642050.985
- cloud_cover_roll_mean_3h: 1592835.032
- cloud_cover_roll_mean_6h: 1488008.687
- total_column_integrated_water_vapour_lag_1h: 1456547.447

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261217T035203Z_515b992` for the baseline comparison.