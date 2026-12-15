# ridge — kalimantan_0.18N_117.45E — 20261214T035744Z_6e3820a

Source: `era5` · device: `cpu` · git: `6e3820a`
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`

Validation was used for early stopping/search; **test is the honest hold-out**.

## `cloud_cover`
- **val**: MAE 12.925 · RMSE 18.698 · bias -0.910 · n 415872
  - MAE/h: {1: 5.58, 2: 8.28, 3: 9.93, 4: 10.92, 5: 11.56, 6: 12.01, 7: 12.39, 8: 12.71, 9: 12.99, 10: 13.21, 11: 13.45, 12: 13.71, 13: 13.96, 14: 14.14, 15: 14.3, 16: 14.37, 17: 14.52, 18: 14.65, 19: 14.63, 20: 14.58, 21: 14.56, 22: 14.55, 23: 14.57, 24: 14.61}
- **test**: MAE 14.588 · RMSE 20.757 · bias +0.902 · n 616128
  - MAE/h: {1: 6.21, 2: 9.39, 3: 11.32, 4: 12.54, 5: 13.36, 6: 13.9, 7: 14.32, 8: 14.64, 9: 14.9, 10: 15.1, 11: 15.28, 12: 15.46, 13: 15.6, 14: 15.74, 15: 15.86, 16: 15.96, 17: 16.04, 18: 16.12, 19: 16.2, 20: 16.29, 21: 16.35, 22: 16.43, 23: 16.5, 24: 16.61}

### Top features — `cloud_cover`
- issue_doy_sin: 519.555
- target_doy_sin: 514.846
- target_doy_cos: 312.150
- issue_doy_cos: 300.100
- et0_fao_evapotranspiration_now: 241.377
- total_column_integrated_water_vapour_now: 207.649
- wet_bulb_temperature_2m_now: 207.231
- temperature_2m_now: 178.268
- dew_point_depression: 150.702
- vapour_pressure_deficit_now: 144.037

Next: run `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261214T035744Z_6e3820a` for the baseline comparison.