# Comparison vs baselines — kalimantan_0.18N_117.45E — 20261215T090858Z_6e3820a

Model: `lightgbm`. Skill = 1 - MAE_model / MAE_baseline (positive is better). Acceptance: beat persistence and climatology at every horizon >= 3 h on **test**.

## `cloud_cover`
- **val** (h >= 3): model MAE 11.497; persistence skill +0.227 (22/22 h), climatology skill +0.278 (22/22 h), diurnal_persistence skill +0.308 (22/22 h)
- **test** (h >= 3): model MAE 14.140; persistence skill +0.173 (22/22 h), climatology skill +0.239 (22/22 h), diurnal_persistence skill +0.249 (22/22 h)

Per-horizon rows are in `comparison.json`.