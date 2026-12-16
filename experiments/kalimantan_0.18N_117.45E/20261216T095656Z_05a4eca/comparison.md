# Comparison vs baselines — kalimantan_0.18N_117.45E — 20261216T095656Z_05a4eca

Model: `tcn`. Skill = 1 - MAE_model / MAE_baseline (positive is better). Acceptance: beat persistence and climatology at every horizon >= 3 h on **test**.

## `cloud_cover`
- **val** (h >= 3): model MAE 11.659; persistence skill +0.215 (22/22 h), climatology skill +0.268 (22/22 h), diurnal_persistence skill +0.298 (22/22 h)
- **test** (h >= 3): model MAE 13.803; persistence skill +0.191 (22/22 h), climatology skill +0.257 (22/22 h), diurnal_persistence skill +0.267 (22/22 h)

Per-horizon rows are in `comparison.json`.