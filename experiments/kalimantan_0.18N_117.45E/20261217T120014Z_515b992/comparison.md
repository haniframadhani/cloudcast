# Comparison vs baselines — kalimantan_0.18N_117.45E — 20261217T120014Z_515b992

Model: `gru`. Skill = 1 - MAE_model / MAE_baseline (positive is better). Acceptance: beat persistence and climatology at every horizon >= 3 h on **test**.

## `cloud_cover`
- **val** (h >= 3): model MAE 11.594; persistence skill +0.219 (22/22 h), climatology skill +0.272 (22/22 h), diurnal_persistence skill +0.302 (22/22 h)
- **test** (h >= 3): model MAE 13.927; persistence skill +0.185 (22/22 h), climatology skill +0.250 (22/22 h), diurnal_persistence skill +0.260 (22/22 h)

Per-horizon rows are in `comparison.json`.