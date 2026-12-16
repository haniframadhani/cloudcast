# Comparison vs baselines — kalimantan_0.18N_117.45E — 20261216T134040Z_05a4eca

Model: `lstm`. Skill = 1 - MAE_model / MAE_baseline (positive is better). Acceptance: beat persistence and climatology at every horizon >= 3 h on **test**.

## `cloud_cover`
- **val** (h >= 3): model MAE 11.735; persistence skill +0.210 (22/22 h), climatology skill +0.263 (22/22 h), diurnal_persistence skill +0.294 (22/22 h)
- **test** (h >= 3): model MAE 14.006; persistence skill +0.179 (22/22 h), climatology skill +0.246 (22/22 h), diurnal_persistence skill +0.256 (22/22 h)

Per-horizon rows are in `comparison.json`.