# Comparison vs baselines — kalimantan_0.18N_117.45E — 20261214T035744Z_6e3820a

Model: `ridge`. Skill = 1 - MAE_model / MAE_baseline (positive is better). Acceptance: beat persistence and climatology at every horizon >= 3 h on **test**.

## `cloud_cover`
- **val** (h >= 3): model MAE 13.470; persistence skill +0.096 (22/22 h), climatology skill +0.154 (22/22 h), diurnal_persistence skill +0.189 (22/22 h)
- **test** (h >= 3): model MAE 15.205; persistence skill +0.109 (21/22 h), climatology skill +0.181 (22/22 h), diurnal_persistence skill +0.192 (22/22 h)

Per-horizon rows are in `comparison.json`.