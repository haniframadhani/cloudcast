# Comparison vs baselines — kalimantan_0.18N_117.45E — 20261216T093234Z_05a4eca

Model: `lstm`. Skill = 1 - MAE_model / MAE_baseline (positive is better). Acceptance: beat persistence and climatology at every horizon >= 3 h on **test**.

## `cloud_cover`
- **val** (h >= 3): model MAE 11.721; persistence skill +0.211 (22/22 h), climatology skill +0.264 (22/22 h), diurnal_persistence skill +0.295 (22/22 h)
- **test** (h >= 3): model MAE 13.998; persistence skill +0.180 (22/22 h), climatology skill +0.246 (22/22 h), diurnal_persistence skill +0.256 (22/22 h)

Per-horizon rows are in `comparison.json`.