---
name: leakage-check
description: Checklist to run before adding or changing features, splits or targets in the cloud-cover pipeline.
compatibility: opencode
---

# Leakage check

- Read first: `DATA_SPEC.md` §5, `EVALUATION.md`, AGENTS.md rules 1–4.
- Confirm every feature at time `t` uses only information available at or
  before issue time `t0`. Only deterministic calendar features, solar
  geometry, `terrestrial_radiation` and `is_day` may use target time `t0+h`.
- Forbidden at target time: cloud layers, `sunshine_duration`,
  `shortwave/direct/diffuse_radiation`, `direct_normal_irradiance`,
  `global_tilted_irradiance`, `weather_code`, `precipitation`, any
  `*_spread_*`. Radiation, sunshine and `weather_code` may appear only
  lagged at `<= t0`.
- Confirm features come from one source per training table; never mix
  columns from different sources unless the experiment explicitly says so.
- Confirm the split is chronological, never shuffled, with purge gap
  `>= max horizon + max lag` hours. Fit scalers/encoders on train only.
- Confirm targets are only `cloud_cover`, `cloud_cover_low`,
  `cloud_cover_mid`, `cloud_cover_high` (%) per `DATA_SPEC.md` §4; clip
  predictions to [0, 100].
- Confirm metrics compare against persistence, climatology and
  diurnal-persistence on the same split, per horizon (`EVALUATION.md`).
- Add or update leakage tests per `TASKS.md` T3.5: assert no feature
  timestamp `> t0`; assert forbidden columns absent from the feature set.
- Stop and ask the human before changing target, split or metrics
  (AGENTS.md rule 12).
- Do not report accuracy from the 2-day sample; schema checks only.
