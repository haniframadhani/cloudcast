# Comparison vs baselines — kalimantan_0.18N_117.45E — 20261221T055537Z_d434b32

Model: `lstm`. Skill = 1 - MAE_model / MAE_baseline (positive is better). Acceptance: beat persistence and climatology at every horizon >= 3 h on **test**.

## `cloud_cover`
- **val** (h >= 3): model MAE 12.959; persistence skill +0.273 (164/166 h), climatology skill +0.188 (166/166 h), diurnal_persistence skill +0.257 (22/166 h)
- **test** (h >= 3): model MAE 16.150; persistence skill +0.238 (162/166 h), climatology skill +0.131 (166/166 h), diurnal_persistence skill +0.189 (22/166 h)

Per-horizon rows are in `comparison.json`.