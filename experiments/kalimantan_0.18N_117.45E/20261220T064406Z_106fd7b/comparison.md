# Comparison vs baselines — kalimantan_0.18N_117.45E — 20261220T064406Z_106fd7b

Model: `tcn`. Skill = 1 - MAE_model / MAE_baseline (positive is better). Acceptance: beat persistence and climatology at every horizon >= 3 h on **test**.

## `cloud_cover`
- **val** (h >= 3): model MAE 11.523; persistence skill +0.223 (22/22 h), climatology skill +0.276 (22/22 h), diurnal_persistence skill +0.307 (22/22 h)
- **test** (h >= 3): model MAE 13.783; persistence skill +0.192 (22/22 h), climatology skill +0.258 (22/22 h), diurnal_persistence skill +0.268 (22/22 h)

Per-horizon rows are in `comparison.json`.