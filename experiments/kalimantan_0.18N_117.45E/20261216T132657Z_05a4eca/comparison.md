# Comparison vs baselines — kalimantan_0.18N_117.45E — 20261216T132657Z_05a4eca

Model: `gru`. Skill = 1 - MAE_model / MAE_baseline (positive is better). Acceptance: beat persistence and climatology at every horizon >= 3 h on **test**.

## `cloud_cover`
- **val** (h >= 3): model MAE 11.599; persistence skill +0.219 (22/22 h), climatology skill +0.272 (22/22 h), diurnal_persistence skill +0.302 (22/22 h)
- **test** (h >= 3): model MAE 14.002; persistence skill +0.180 (22/22 h), climatology skill +0.246 (22/22 h), diurnal_persistence skill +0.256 (22/22 h)

Per-horizon rows are in `comparison.json`.