# Comparison vs baselines — kalimantan_0.18N_117.45E — 20261221T011007Z_106fd7b

Model: `tcn`. Skill = 1 - MAE_model / MAE_baseline (positive is better). Acceptance: beat persistence and climatology at every horizon >= 3 h on **test**.

## `cloud_cover`
- **val** (h >= 3): model MAE 12.761; persistence skill +0.285 (165/166 h), climatology skill +0.201 (166/166 h), diurnal_persistence skill +0.278 (22/166 h)
- **test** (h >= 3): model MAE 15.985; persistence skill +0.246 (165/166 h), climatology skill +0.139 (166/166 h), diurnal_persistence skill +0.242 (22/166 h)

Per-horizon rows are in `comparison.json`.