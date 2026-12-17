# Comparison vs baselines — kalimantan_0.18N_117.45E — 20261217T063303Z_515b992

Model: `gru`. Skill = 1 - MAE_model / MAE_baseline (positive is better). Acceptance: beat persistence and climatology at every horizon >= 3 h on **test**.

## `cloud_cover`
- **val** (h >= 3): model MAE 11.562; persistence skill +0.222 (22/22 h), climatology skill +0.274 (22/22 h), diurnal_persistence skill +0.304 (22/22 h)
- **test** (h >= 3): model MAE 13.888; persistence skill +0.187 (22/22 h), climatology skill +0.252 (22/22 h), diurnal_persistence skill +0.262 (22/22 h)

Per-horizon rows are in `comparison.json`.