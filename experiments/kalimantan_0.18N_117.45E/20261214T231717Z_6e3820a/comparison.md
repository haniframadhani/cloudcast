# Comparison vs baselines — kalimantan_0.18N_117.45E — 20261214T231717Z_6e3820a

Model: `lightgbm`. Skill = 1 - MAE_model / MAE_baseline (positive is better). Acceptance: beat persistence and climatology at every horizon >= 3 h on **test**.

## `cloud_cover`
- **val** (h >= 3): model MAE 11.504; persistence skill +0.226 (22/22 h), climatology skill +0.278 (22/22 h), diurnal_persistence skill +0.308 (22/22 h)
- **test** (h >= 3): model MAE 14.137; persistence skill +0.173 (22/22 h), climatology skill +0.239 (22/22 h), diurnal_persistence skill +0.249 (22/22 h)

Per-horizon rows are in `comparison.json`.