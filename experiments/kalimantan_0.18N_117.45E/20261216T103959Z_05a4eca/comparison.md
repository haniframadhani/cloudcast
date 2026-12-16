# Comparison vs baselines — kalimantan_0.18N_117.45E — 20261216T103959Z_05a4eca

Model: `transformer`. Skill = 1 - MAE_model / MAE_baseline (positive is better). Acceptance: beat persistence and climatology at every horizon >= 3 h on **test**.

## `cloud_cover`
- **val** (h >= 3): model MAE 11.651; persistence skill +0.216 (22/22 h), climatology skill +0.268 (22/22 h), diurnal_persistence skill +0.299 (22/22 h)
- **test** (h >= 3): model MAE 13.856; persistence skill +0.188 (22/22 h), climatology skill +0.254 (22/22 h), diurnal_persistence skill +0.264 (22/22 h)

Per-horizon rows are in `comparison.json`.