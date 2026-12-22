# Comparison vs baselines — kalimantan_0.18N_117.45E — 20261221T054236Z_d434b32

Model: `dlinear`. Skill = 1 - MAE_model / MAE_baseline (positive is better). Acceptance: beat persistence and climatology at every horizon >= 3 h on **test**.

## `cloud_cover`
- **val** (h >= 3): model MAE 14.649; persistence skill +0.177 (159/166 h), climatology skill +0.082 (166/166 h), diurnal_persistence skill +0.118 (22/166 h)
- **test** (h >= 3): model MAE 18.822; persistence skill +0.109 (145/166 h), climatology skill -0.012 (0/166 h), diurnal_persistence skill +0.004 (22/166 h)

Per-horizon rows are in `comparison.json`.