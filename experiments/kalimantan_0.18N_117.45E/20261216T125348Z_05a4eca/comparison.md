# Comparison vs baselines — kalimantan_0.18N_117.45E — 20261216T125348Z_05a4eca

Model: `transformer`. Skill = 1 - MAE_model / MAE_baseline (positive is better). Acceptance: beat persistence and climatology at every horizon >= 3 h on **test**.

## `cloud_cover`
- **val** (h >= 3): model MAE 11.598; persistence skill +0.219 (22/22 h), climatology skill +0.272 (22/22 h), diurnal_persistence skill +0.302 (22/22 h)
- **test** (h >= 3): model MAE 13.835; persistence skill +0.190 (22/22 h), climatology skill +0.255 (22/22 h), diurnal_persistence skill +0.265 (22/22 h)

Per-horizon rows are in `comparison.json`.