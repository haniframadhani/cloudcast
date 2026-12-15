# lightgbm — kalimantan_0.18N_117.45E — 20261214T113255Z_6e3820a

Source: `era5` · device: `cpu` · git: `6e3820a`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`

Validation was used for early stopping/search; **test is the honest hold-out**.

## `cloud_cover`
- **val**: MAE 11.067 · RMSE 19.367 · bias +6.436 · n 415872
  - MAE/h: {1: 5.09, 2: 7.32, 3: 8.74, 4: 9.63, 5: 10.15, 6: 10.58, 7: 10.88, 8: 11.1, 9: 11.27, 10: 11.43, 11: 11.58, 12: 11.69, 13: 11.82, 14: 11.89, 15: 12.02, 16: 12.1, 17: 12.15, 18: 12.19, 19: 12.23, 20: 12.29, 21: 12.32, 22: 12.36, 23: 12.37, 24: 12.39}
- **test**: MAE 13.564 · RMSE 22.074 · bias +5.949 · n 616128
  - MAE/h: {1: 5.62, 2: 8.29, 3: 10.07, 4: 11.28, 5: 12.08, 6: 12.87, 7: 13.21, 8: 13.63, 9: 13.89, 10: 14.01, 11: 14.25, 12: 14.52, 13: 14.64, 14: 14.71, 15: 14.82, 16: 14.97, 17: 15.07, 18: 15.08, 19: 15.2, 20: 15.28, 21: 15.41, 22: 15.47, 23: 15.48, 24: 15.67}

## `cloud_cover_low`
- **val**: MAE 14.226 · RMSE 20.559 · bias +0.985 · n 415872
  - MAE/h: {1: 7.97, 2: 10.39, 3: 11.67, 4: 12.53, 5: 13.17, 6: 13.65, 7: 14.05, 8: 14.27, 9: 14.47, 10: 14.7, 11: 14.85, 12: 15.04, 13: 15.15, 14: 15.19, 15: 15.22, 16: 15.33, 17: 15.39, 18: 15.4, 19: 15.47, 20: 15.44, 21: 15.55, 22: 15.55, 23: 15.48, 24: 15.49}
- **test**: MAE 12.822 · RMSE 18.973 · bias +0.556 · n 616128
  - MAE/h: {1: 7.47, 2: 9.83, 3: 10.89, 4: 11.45, 5: 11.9, 6: 12.46, 7: 12.74, 8: 13.01, 9: 13.19, 10: 13.38, 11: 13.28, 12: 13.46, 13: 13.57, 14: 13.58, 15: 13.66, 16: 13.68, 17: 13.73, 18: 13.8, 19: 13.82, 20: 13.76, 21: 13.85, 22: 13.79, 23: 13.75, 24: 13.65}

## `cloud_cover_mid`
- **val**: MAE 18.058 · RMSE 25.159 · bias -5.886 · n 415872
  - MAE/h: {1: 9.53, 2: 12.9, 3: 14.86, 4: 16.02, 5: 16.79, 6: 17.35, 7: 17.78, 8: 18.12, 9: 18.37, 10: 18.6, 11: 18.81, 12: 18.99, 13: 19.16, 14: 19.25, 15: 19.39, 16: 19.47, 17: 19.6, 18: 19.69, 19: 19.68, 20: 19.72, 21: 19.76, 22: 19.82, 23: 19.83, 24: 19.9}
- **test**: MAE 18.326 · RMSE 25.676 · bias -6.093 · n 616128
  - MAE/h: {1: 9.5, 2: 13.02, 3: 15.01, 4: 16.23, 5: 17.18, 6: 17.76, 7: 17.97, 8: 18.3, 9: 18.62, 10: 18.83, 11: 19.04, 12: 19.21, 13: 19.46, 14: 19.58, 15: 19.75, 16: 19.76, 17: 19.98, 18: 19.98, 19: 20.05, 20: 20.13, 21: 20.09, 22: 20.12, 23: 20.09, 24: 20.18}

## `cloud_cover_high`
- **val**: MAE 16.048 · RMSE 26.011 · bias +7.756 · n 415872
  - MAE/h: {1: 6.28, 2: 9.79, 3: 12.13, 4: 13.52, 5: 14.51, 6: 15.22, 7: 15.75, 8: 16.19, 9: 16.53, 10: 16.8, 11: 17.02, 12: 17.24, 13: 17.41, 14: 17.56, 15: 17.62, 16: 17.76, 17: 17.79, 18: 17.82, 19: 17.87, 20: 17.97, 21: 18.02, 22: 18.08, 23: 18.1, 24: 18.2}
- **test**: MAE 18.227 · RMSE 28.040 · bias +6.382 · n 616128
  - MAE/h: {1: 6.56, 2: 10.39, 3: 12.95, 4: 14.82, 5: 16.05, 6: 17.04, 7: 17.87, 8: 18.31, 9: 19.0, 10: 19.17, 11: 19.46, 12: 19.67, 13: 19.83, 14: 19.95, 15: 20.31, 16: 20.23, 17: 20.4, 18: 20.54, 19: 20.76, 20: 20.82, 21: 20.77, 22: 20.83, 23: 20.83, 24: 20.89}

### Top features — `cloud_cover`
- cloud_cover_lag_0h: 14365925.374
- cloud_cover_high_roll_mean_3h: 12867416.664
- cloud_cover_high_lag_0h: 11980779.464
- cloud_cover_roll_mean_3h: 7406309.288
- cloud_cover_roll_mean_24h: 7109878.546
- total_column_integrated_water_vapour_now: 5744407.396
- cloud_cover_roll_mean_12h: 5660579.454
- soil_moisture_0_to_7cm_now: 3764107.653
- cloud_cover_roll_mean_6h: 2447012.180
- issue_doy_cos: 1643008.325

### Top features — `cloud_cover_low`
- cloud_cover_low_lag_0h: 11834332.719
- issue_hour_sin: 5929822.858
- relative_humidity_2m_lag_3h: 4888428.636
- relative_humidity_2m_now: 4145944.396
- relative_humidity_2m_lag_1h: 3587905.840
- cloud_cover_low_lag_12h: 3494026.436
- cloud_cover_low_roll_mean_3h: 3261958.880
- issue_hour_cos: 3161497.022
- cloud_cover_low_roll_mean_12h: 2838223.286
- cloud_cover_low_roll_mean_6h: 2678665.408

### Top features — `cloud_cover_mid`
- cloud_cover_mid_lag_0h: 8969816.711
- cloud_cover_mid_roll_mean_24h: 4309695.061
- total_column_integrated_water_vapour_now: 4029144.107
- cloud_cover_mid_roll_mean_12h: 2676813.066
- cloud_cover_mid_roll_mean_3h: 2588683.388
- issue_hour_cos: 1388788.927
- cloud_cover_mid_roll_mean_6h: 1388195.113
- issue_hour_sin: 1350060.920
- cloud_cover_mid_lag_12h: 736056.165
- total_column_integrated_water_vapour_lag_1h: 619273.654

### Top features — `cloud_cover_high`
- cloud_cover_high_lag_0h: 25013997.648
- cloud_cover_high_roll_mean_3h: 13276751.682
- cloud_cover_high_roll_mean_24h: 6916155.141
- total_column_integrated_water_vapour_now: 3886228.983
- cloud_cover_high_roll_mean_12h: 3518814.737
- cloud_cover_roll_mean_12h: 3166339.382
- cloud_cover_high_roll_mean_6h: 2672956.447
- issue_doy_cos: 2562590.754
- cloud_cover_roll_mean_24h: 1657365.485
- cloud_cover_lag_0h: 1534631.270

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261214T113255Z_6e3820a` for the baseline comparison.