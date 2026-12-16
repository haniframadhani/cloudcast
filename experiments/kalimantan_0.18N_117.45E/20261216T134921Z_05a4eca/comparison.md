# Comparison vs baselines — kalimantan_0.18N_117.45E — 20261216T134921Z_05a4eca

Model: `tcn`. Skill = 1 - MAE_model / MAE_baseline (positive is better). Acceptance: beat persistence and climatology at every horizon >= 3 h on **test**.

## `cloud_cover`
- **val** (h >= 3): model MAE 11.529; persistence skill +0.224 (22/22 h), climatology skill +0.276 (22/22 h), diurnal_persistence skill +0.306 (22/22 h)
- **test** (h >= 3): model MAE 13.810; persistence skill +0.191 (22/22 h), climatology skill +0.256 (22/22 h), diurnal_persistence skill +0.266 (22/22 h)

Per-horizon rows are in `comparison.json`.