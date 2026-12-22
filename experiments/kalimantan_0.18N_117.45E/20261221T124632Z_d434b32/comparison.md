# Comparison vs baselines — kalimantan_0.18N_117.45E — 20261221T124632Z_d434b32

Model: `tcn`. Skill = 1 - MAE_model / MAE_baseline (positive is better). Acceptance: beat persistence and climatology at every horizon >= 3 h on **test**.

## `cloud_cover`
- **val** (h >= 3): model MAE 12.761; persistence skill +0.285 (165/166 h), climatology skill +0.201 (166/166 h), diurnal_persistence skill +0.278 (22/166 h)
- **test** (h >= 3): model MAE 16.045; persistence skill +0.245 (165/166 h), climatology skill +0.137 (166/166 h), diurnal_persistence skill +0.242 (22/166 h)

Per-horizon rows are in `comparison.json`.