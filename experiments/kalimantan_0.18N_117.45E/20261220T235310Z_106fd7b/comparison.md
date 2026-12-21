# Comparison vs baselines — kalimantan_0.18N_117.45E — 20261220T235310Z_106fd7b

Model: `lstm`. Skill = 1 - MAE_model / MAE_baseline (positive is better). Acceptance: beat persistence and climatology at every horizon >= 3 h on **test**.

## `cloud_cover`
- **val** (h >= 3): model MAE 11.557; persistence skill +0.221 (22/22 h), climatology skill +0.274 (22/22 h), diurnal_persistence skill +0.305 (22/22 h)
- **test** (h >= 3): model MAE 14.006; persistence skill +0.179 (22/22 h), climatology skill +0.246 (22/22 h), diurnal_persistence skill +0.256 (22/22 h)

Per-horizon rows are in `comparison.json`.