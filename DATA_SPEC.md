# DATA_SPEC.md

## 0. Scope
One dataset and one trained model per location. The sample CSV is the first site. For another place, download that place's data with the same schema and retrain; never mix locations in one table. Paths are per site: `data/<site_id>/raw|interim|processed`.

## 1. Sample file
`open-meteo-0_18N117_45E29m.csv` (Open-Meteo export)

```
line 1:  latitude,longitude,elevation,utc_offset_seconds,timezone,timezone_abbreviation
line 2:  0.17574692,117.449295,29.0,28800,Asia/Singapore,GMT+8
line 3:  (blank)
line 4+: time,<variable>_<source> (<unit>),...   ← data table, header on line 4
```
- Parse with `pd.read_csv(path, skiprows=3)` for the table and `pd.read_csv(path, nrows=1)` for metadata.
- Timestamps are **local time (UTC+8)**, format `YYYY-MM-DDTHH:MM`.
- Rows: 48 hourly rows (2026-11-18 00:00 → 2026-11-19 23:00) + 3 trailing rows with **date-only** timestamps (daily aggregates). Separate them.
- 505 columns; ~45 fully empty; `NaN` is the missing marker.

## 2. Sources (column suffixes)
| Suffix | Nature | Notes |
|---|---|---|
| `archive_best_match` | Open-Meteo blend of best available models for the time | Changes with model upgrades → non-stationary |
| `ecmwf_ifs` | ECMWF operational model | Recent years only |
| `ecmwf_ifs_analysis_long_window` | IFS analysis | Mostly sparse in sample |
| `era5_seamless` | ERA5/ERA5-Land seamless blend | Mostly sparse in sample |
| `era5` | ERA5 reanalysis (~25 km) | **Default for long training history** |
| `era5_land` | ERA5-Land (~9 km) | Sparse in sample; cloud fields mostly absent |
| `era5_ensemble` | ERA5 ensemble (EDA) | Has `*_spread_*` columns |

Verify availability and coverage dates in the Open-Meteo docs when downloading.

## 3. Tidy naming convention
Raw: `cloud_cover_low_era5 (%)` → variable `cloud_cover_low`, source `era5`, unit `%`.
Parsed frames use plain variable names (e.g. `cloud_cover_low`) with the source recorded in file name/metadata. A parser must handle suffixes with underscores (`ecmwf_ifs_analysis_long_window`, `archive_best_match`) by matching against the known source list, longest first.

## 4. Targets and key variables
| Role | Variables |
|---|---|
| Targets | `cloud_cover`, `cloud_cover_low`, `cloud_cover_mid`, `cloud_cover_high` (%) |
| Humidity/thermo | `temperature_2m`, `relative_humidity_2m`, `dew_point_2m`, `apparent_temperature`, `vapour_pressure_deficit`, `wet_bulb_temperature_2m` |
| Pressure | `pressure_msl`, `surface_pressure` |
| Wind | `wind_speed_10m/100m`, `wind_direction_10m/100m`, `wind_gusts_10m` |
| Moisture/dynamics | `total_column_integrated_water_vapour`, `boundary_layer_height`, `et0_fao_evapotranspiration` |
| Precipitation | `precipitation`, `rain` |
| Radiation (lag-only) | `shortwave_radiation`, `direct_radiation`, `diffuse_radiation`, `direct_normal_irradiance`, `sunshine_duration` |
| Astronomical | `terrestrial_radiation`, `is_day` |
| Soil | `soil_temperature_*`, `soil_moisture_*` (low value for cloud; optional) |

Not all variables exist for every source; the sample shows `era5` has cloud layers (low/mid/high) and humidity, temperature, wind, precipitation, but may lack total `cloud_cover`, pressure and radiation in some columns. **Task T1.4 must produce a per-source availability matrix before we choose the source.**

## 5. Leakage policy
Allowed at the target time `t0+h` (known deterministically): calendar features, solar geometry, `terrestrial_radiation`, `is_day`.
Allowed only at `<= t0`: everything else.
Forbidden at target time: cloud layers, `sunshine_duration`, `shortwave/direct/diffuse_radiation`, `direct_normal_irradiance`, `global_tilted_irradiance`, `weather_code`, `precipitation`, any `*_spread_*`.
Note: `cloud_cover` at hourly resolution in reanalysis is a model diagnostic; radiation is strongly determined by it, which is exactly why it leaks.

## 6. Cleaning rules
1. Parse → drop all-NaN columns → separate hourly/daily.
2. Convert local time to UTC (`utc_offset_seconds` from metadata).
3. Reindex to continuous hourly UTC; record gaps. Interpolate only gaps <= 3 h for continuous variables; never interpolate targets for evaluation.
4. Clip: cloud 0–100, RH 0–100, wind >= 0.
5. Circular variables (wind direction) → sin/cos or u/v.
6. Write parquet with metadata (source, lat, lon, elevation, download date).

## 7. Observed sample values (for sanity tests)
Hourly 2026-11-18 00:00 (local): T 28.4 °C, RH 78 %, dew point 24.1 °C, MSL pressure 1011.5 hPa, cloud 71 % (low 7, mid 7, high 67). Use as parser smoke-test fixtures.

## 8. Download plan (full history)
- Endpoint family: Open-Meteo Historical Weather API (`archive-api.open-meteo.com`), hourly variables, `timezone=UTC` recommended for downloads, `models=era5`.
- Chunk by year, save one parquet per chunk, merge to one file per source/site.
- Log request URL, date, API version. Re-download policy: never overwrite raw; add a new dated file.
- Check Open-Meteo terms for non-commercial/commercial use and fair-use limits.