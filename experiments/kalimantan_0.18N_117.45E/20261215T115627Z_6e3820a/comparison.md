# Comparison vs baselines — kalimantan_0.18N_117.45E — 20261215T115627Z_6e3820a

Model: `lightgbm`. Skill = 1 - MAE_model / MAE_baseline (positive is better). Acceptance: beat persistence and climatology at every horizon >= 3 h on **test**.

## `cloud_cover`
- **val** (h >= 3): model MAE 13.339; persistence skill +0.103 (22/22 h), climatology skill +0.162 (22/22 h), diurnal_persistence skill +0.197 (22/22 h)
- **test** (h >= 3): model MAE 15.843; persistence skill +0.074 (22/22 h), climatology skill +0.147 (22/22 h), diurnal_persistence skill +0.158 (22/22 h)

Per-horizon rows are in `comparison.json`.