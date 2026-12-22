# Comparison vs baselines — kalimantan_0.18N_117.45E — 20261221T084129Z_d434b32

Model: `lightgbm`. Skill = 1 - MAE_model / MAE_baseline (positive is better). Acceptance: beat persistence and climatology at every horizon >= 3 h on **test**.

## `cloud_cover`
- **val** (h >= 3): model MAE 12.686; persistence skill +0.291 (166/166 h), climatology skill +0.205 (166/166 h), diurnal_persistence skill +0.307 (22/166 h)
- **test** (h >= 3): model MAE 16.011; persistence skill +0.247 (166/166 h), climatology skill +0.139 (166/166 h), diurnal_persistence skill +0.248 (22/166 h)

Per-horizon rows are in `comparison.json`.