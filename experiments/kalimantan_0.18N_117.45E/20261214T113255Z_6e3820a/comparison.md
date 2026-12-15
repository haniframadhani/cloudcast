# Comparison vs baselines — kalimantan_0.18N_117.45E — 20261214T113255Z_6e3820a

Model: `lightgbm`. Skill = 1 - MAE_model / MAE_baseline (positive is better). Acceptance: beat persistence and climatology at every horizon >= 3 h on **test**.

## `cloud_cover`
- **val** (h >= 3): model MAE 11.509; persistence skill +0.226 (22/22 h), climatology skill +0.277 (22/22 h), diurnal_persistence skill +0.307 (22/22 h)
- **test** (h >= 3): model MAE 14.164; persistence skill +0.172 (22/22 h), climatology skill +0.237 (22/22 h), diurnal_persistence skill +0.247 (22/22 h)

## `cloud_cover_high`
- **val** (h >= 3): model MAE 16.777; persistence skill +0.201 (22/22 h), climatology skill +0.283 (22/22 h), diurnal_persistence skill +0.289 (22/22 h)
- **test** (h >= 3): model MAE 19.113; persistence skill +0.145 (22/22 h), climatology skill +0.251 (22/22 h), diurnal_persistence skill +0.241 (22/22 h)

## `cloud_cover_low`
- **val** (h >= 3): model MAE 14.684; persistence skill +0.333 (22/22 h), climatology skill +0.302 (22/22 h), diurnal_persistence skill +0.269 (22/22 h)
- **test** (h >= 3): model MAE 13.201; persistence skill +0.327 (22/22 h), climatology skill +0.392 (22/22 h), diurnal_persistence skill +0.241 (22/22 h)

## `cloud_cover_mid`
- **val** (h >= 3): model MAE 18.680; persistence skill +0.230 (22/22 h), climatology skill +0.111 (22/22 h), diurnal_persistence skill +0.279 (22/22 h)
- **test** (h >= 3): model MAE 18.968; persistence skill +0.223 (22/22 h), climatology skill +0.130 (22/22 h), diurnal_persistence skill +0.262 (22/22 h)

Per-horizon rows are in `comparison.json`.