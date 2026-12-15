# Comparison vs baselines — kalimantan_0.18N_117.45E — 20261214T104208Z_6e3820a

Model: `lightgbm`. Skill = 1 - MAE_model / MAE_baseline (positive is better). Acceptance: beat persistence and climatology at every horizon >= 3 h on **test**.

## `cloud_cover`
- **val** (h >= 3): model MAE 12.690; persistence skill +0.148 (22/22 h), climatology skill +0.203 (22/22 h), diurnal_persistence skill +0.236 (22/22 h)
- **test** (h >= 3): model MAE 15.210; persistence skill +0.110 (22/22 h), climatology skill +0.181 (22/22 h), diurnal_persistence skill +0.192 (22/22 h)

Per-horizon rows are in `comparison.json`.