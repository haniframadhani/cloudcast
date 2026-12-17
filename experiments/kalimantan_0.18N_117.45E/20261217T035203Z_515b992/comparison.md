# Comparison vs baselines — kalimantan_0.18N_117.45E — 20261217T035203Z_515b992

Model: `lightgbm`. Skill = 1 - MAE_model / MAE_baseline (positive is better). Acceptance: beat persistence and climatology at every horizon >= 3 h on **test**.

## `cloud_cover`
- **val** (h >= 3): model MAE 14.895; persistence skill -0.003 (15/22 h), climatology skill +0.065 (19/22 h), diurnal_persistence skill +0.104 (22/22 h)
- **test** (h >= 3): model MAE 16.669; persistence skill +0.023 (18/22 h), climatology skill +0.102 (22/22 h), diurnal_persistence skill +0.114 (22/22 h)

Per-horizon rows are in `comparison.json`.