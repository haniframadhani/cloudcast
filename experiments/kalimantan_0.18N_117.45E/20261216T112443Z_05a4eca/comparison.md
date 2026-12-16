# Comparison vs baselines — kalimantan_0.18N_117.45E — 20261216T112443Z_05a4eca

Model: `gru`. Skill = 1 - MAE_model / MAE_baseline (positive is better). Acceptance: beat persistence and climatology at every horizon >= 3 h on **test**.

## `cloud_cover`
- **val** (h >= 3): model MAE 11.969; persistence skill +0.192 (21/22 h), climatology skill +0.248 (22/22 h), diurnal_persistence skill +0.280 (22/22 h)
- **test** (h >= 3): model MAE 14.230; persistence skill +0.164 (21/22 h), climatology skill +0.234 (22/22 h), diurnal_persistence skill +0.244 (22/22 h)

Per-horizon rows are in `comparison.json`.