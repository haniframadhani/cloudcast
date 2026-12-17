# Comparison vs baselines — kalimantan_0.18N_117.45E — 20261217T021619Z_515b992

Model: `lightgbm`. Skill = 1 - MAE_model / MAE_baseline (positive is better). Acceptance: beat persistence and climatology at every horizon >= 3 h on **test**.

## `cloud_cover`
- **val** (h >= 3): model MAE 11.513; persistence skill +0.225 (22/22 h), climatology skill +0.277 (22/22 h), diurnal_persistence skill +0.307 (22/22 h)
- **test** (h >= 3): model MAE 14.149; persistence skill +0.172 (22/22 h), climatology skill +0.238 (22/22 h), diurnal_persistence skill +0.248 (22/22 h)

Per-horizon rows are in `comparison.json`.