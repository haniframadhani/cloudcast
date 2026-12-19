# Comparison vs baselines — kalimantan_0.18N_117.45E — 20261218T115539Z_5ed74f5

Model: `gru`. Skill = 1 - MAE_model / MAE_baseline (positive is better). Acceptance: beat persistence and climatology at every horizon >= 3 h on **test**.

## `cloud_cover`
- **val** (h >= 3): model MAE 11.609; persistence skill +0.218 (22/22 h), climatology skill +0.271 (22/22 h), diurnal_persistence skill +0.301 (22/22 h)
- **test** (h >= 3): model MAE 13.847; persistence skill +0.189 (22/22 h), climatology skill +0.254 (22/22 h), diurnal_persistence skill +0.264 (22/22 h)

## `precipitation`
- **val** (h >= 3): model MAE 0.360; persistence skill +nan (0/22 h), climatology skill +nan (0/22 h), diurnal_persistence skill +nan (0/22 h)
- **test** (h >= 3): model MAE 0.306; persistence skill +nan (0/22 h), climatology skill +nan (0/22 h), diurnal_persistence skill +nan (0/22 h)

## `shortwave_radiation`
- **val** (h >= 3): model MAE 38.208; persistence skill +nan (0/22 h), climatology skill +nan (0/22 h), diurnal_persistence skill +nan (0/22 h)
- **test** (h >= 3): model MAE 38.520; persistence skill +nan (0/22 h), climatology skill +nan (0/22 h), diurnal_persistence skill +nan (0/22 h)

Per-horizon rows are in `comparison.json`.