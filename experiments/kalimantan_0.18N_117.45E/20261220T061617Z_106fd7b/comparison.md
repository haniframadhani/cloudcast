# Comparison vs baselines — kalimantan_0.18N_117.45E — 20261220T061617Z_106fd7b

Model: `tcn`. Skill = 1 - MAE_model / MAE_baseline (positive is better). Acceptance: beat persistence and climatology at every horizon >= 3 h on **test**.

## `cloud_cover`
- **val** (h >= 3): model MAE 11.536; persistence skill +0.223 (22/22 h), climatology skill +0.276 (22/22 h), diurnal_persistence skill +0.306 (22/22 h)
- **test** (h >= 3): model MAE 13.915; persistence skill +0.184 (22/22 h), climatology skill +0.251 (22/22 h), diurnal_persistence skill +0.261 (22/22 h)

Per-horizon rows are in `comparison.json`.