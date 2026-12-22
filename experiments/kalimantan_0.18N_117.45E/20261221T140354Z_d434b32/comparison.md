# Comparison vs baselines — kalimantan_0.18N_117.45E — 20261221T140354Z_d434b32

Model: `dlinear`. Skill = 1 - MAE_model / MAE_baseline (positive is better). Acceptance: beat persistence and climatology at every horizon >= 3 h on **test**.

## `cloud_cover`
- **val** (h >= 3): model MAE 12.979; persistence skill +0.273 (165/166 h), climatology skill +0.187 (166/166 h), diurnal_persistence skill +0.278 (22/166 h)
- **test** (h >= 3): model MAE 16.326; persistence skill +0.231 (164/166 h), climatology skill +0.122 (166/166 h), diurnal_persistence skill +0.211 (22/166 h)

Per-horizon rows are in `comparison.json`.