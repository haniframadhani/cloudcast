# lightgbm — kalimantan_0.18N_117.45E — 20261214T231717Z_6e3820a

Source: `era5` · device: `cpu` · git: `6e3820a`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`

Validation was used for early stopping/search; **test is the honest hold-out**.

## `cloud_cover`
- **val**: MAE 11.063 · RMSE 19.382 · bias +6.488 · n 415872
  - MAE/h: {1: 5.08, 2: 7.36, 3: 8.75, 4: 9.62, 5: 10.16, 6: 10.57, 7: 10.88, 8: 11.09, 9: 11.27, 10: 11.42, 11: 11.58, 12: 11.73, 13: 11.8, 14: 11.9, 15: 12.02, 16: 12.08, 17: 12.14, 18: 12.16, 19: 12.25, 20: 12.27, 21: 12.32, 22: 12.31, 23: 12.37, 24: 12.39}
- **test**: MAE 13.540 · RMSE 22.088 · bias +6.037 · n 616128
  - MAE/h: {1: 5.61, 2: 8.33, 3: 10.07, 4: 11.25, 5: 12.07, 6: 12.79, 7: 13.16, 8: 13.49, 9: 13.79, 10: 14.0, 11: 14.21, 12: 14.41, 13: 14.63, 14: 14.74, 15: 14.8, 16: 14.89, 17: 14.98, 18: 15.07, 19: 15.24, 20: 15.31, 21: 15.42, 22: 15.52, 23: 15.54, 24: 15.63}

### Top features — `cloud_cover`
- cloud_cover_lag_0h: 22688048.388
- cloud_cover_high_lag_0h: 19242222.461
- cloud_cover_high_roll_mean_3h: 17987410.351
- cloud_cover_roll_mean_24h: 12619729.878
- cloud_cover_roll_mean_3h: 11773857.076
- total_column_integrated_water_vapour_now: 8697934.801
- cloud_cover_roll_mean_12h: 7606396.045
- soil_moisture_0_to_7cm_now: 5536466.176
- cloud_cover_high_roll_mean_6h: 4718407.053
- cloud_cover_roll_mean_6h: 4071170.843

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261214T231717Z_6e3820a` for the baseline comparison.