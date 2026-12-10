# RESULTS_SPEC.md — how run results are stored and how to read them

Every training run writes the same small set of files. Implemented in `src/cloudcast/reporting.py` (`RunRecorder`). Humans see the same files in the notebook.

## 1. Reading order for agents (fastest first)
1. `experiments/<site_id>/LEADERBOARD.md` — best runs and the latest runs (including failed ones).
2. `experiments/<site_id>/<run_id>/RESULTS.md` — one short report: verdict, headline table, checks, per-horizon MAE, warnings.
3. `experiments/<site_id>/<run_id>/summary.json` — everything, machine-readable.
4. `metrics_by_horizon.csv`, `metrics_slices.csv`, `train_log.jsonl` — only for deeper questions.

**Do not** open: notebook outputs, `predictions.parquet`, model weights, `.cache/`, `data/`. **Do not** re-run training to "see" a result. If a run is missing, `status.json` says `running` or `failed` (with `error_type`, `error_message`, `traceback_tail`); report that to the human instead of guessing. Never quote a number that is not in these files.

## 2. Folder layout
```
experiments/<site_id>/
├─ index.csv           one row per run, rebuilt automatically
├─ LEADERBOARD.md      ranking by validation MAE (1–24 h)
└─ <run_id>/           <UTC timestamp>_<run_name>, e.g. 20261210T101500Z_lgbm_baseline
   ├─ status.json
   ├─ summary.json
   ├─ RESULTS.md
   ├─ metrics_by_horizon.csv
   ├─ metrics_slices.csv
   ├─ train_log.jsonl            (neural networks only)
   ├─ config.resolved.yaml
   └─ plots/*.png
```

## 3. `status.json`
`schema_version`, `run_id`, `site_id`, `status` (`running` | `completed` | `failed`), `started_at_utc`; when finished also `finished_at_utc`, `verdict`; when failed also `error_type`, `error_message`, `traceback_tail`, `command`.

## 4. `summary.json` (schema_version 1)
| Key | Content |
|---|---|
| `run_id`, `status`, `final` | `final: true` means the test split was scored (allowed once per model family) |
| `started_at_utc`, `finished_at_utc`, `duration_s` | timing |
| `command`, `seed` | exact command to reproduce |
| `site` | site id, lat, lon, elevation, timezone |
| `environment` | OS, Python, `device` (requested/name/backend/label/fallback_reason), library versions, git hash |
| `config` | path and SHA-256 of the config; resolved copy in `config.resolved.yaml` |
| `data` | files, rows, start/end, source (e.g. `era5`), target, horizons, n_features |
| `splits` | train/val/test date ranges and row counts |
| `models` | list of `{name, kind: baseline\|candidate, params}` |
| `headline.primary` | `{split: val, metric: mae, horizon_group: "1-24", unit}` |
| `headline.best_model` | candidate with the lowest validation MAE (1–24 h), or null |
| `headline.models.<name>.val` / `.test` | `mae_1_24h`, `rmse_1_24h`, `bias_1_24h`, `skill_vs_persistence`, `skill_vs_climatology` (`.test` only when `final`) |
| `checks.<candidate>` | `beats_persistence_h3plus`, `beats_climatology_h3plus`, `beats_blend_1_24h`, `interval_coverage_ok` (true/false/null), `blend_margin_1_24h` |
| `verdict` | `pass` \| `fail` \| `inconclusive` \| `baseline_only` (rules in §6) |
| `training` | epochs_logged, best_epoch, best_val_loss, last_train_loss, last_val_loss, gap_val_minus_train, nan_detected, plus anything the trainer adds (early_stopped, ...) |
| `warnings` | list of strings; read these |
| `notes` | free text from the human or trainer |
| `artifacts`, `files` | relative paths inside the run folder |

`null` means "not available / not evaluated", never zero. NaN is never written.

## 4a. Units and conventions
Cloud cover is in percent (0–100); MAE/RMSE/bias are in percentage points; skill = `1 − MAE_model / MAE_baseline` (positive = better than the baseline). Horizons are hours ahead of the issue time. All timestamps are UTC (`...Z`).

## 5. Tidy metric tables
`metrics_by_horizon.csv` columns: `model, split, horizon_h, horizon_group, metric, value`
- Per-horizon rows have `horizon_h` set (1, 2, 3 ...). Aggregate rows have `horizon_group` set (e.g. `1-24`) and empty `horizon_h`.
- `split` ∈ `train`, `val`, `test` (`test` only in final runs).
- Standard `metric` names: `mae`, `rmse`, `bias`, `coverage_80`, `pinball_q10`, `pinball_q50`, `pinball_q90`, `brier`, `accuracy`, `skill_vs_blend_ci_low` (lower bound of the block-bootstrap CI of skill vs the baseline blend, aggregate row `1-24`).
- Baseline model names are fixed: `persistence`, `climatology`, `diurnal_persistence`.

`metrics_slices.csv` columns: `model, split, slice_type, slice_value, horizon_group, metric, value` with `slice_type` ∈ `hour_local`, `month`, `regime` (clear/overcast), `year`.

`train_log.jsonl`: one JSON object per epoch, at least `epoch`, `train_loss`, `val_loss`, optionally `lr`, `seconds`.

## 6. Verdict rules (from EVALUATION.md §9, validation split)
- Required checks: beats persistence at every horizon >= 3 h; beats climatology at every horizon >= 3 h; beats the best-baseline blend over 1–24 h with the bootstrap CI above 0 (needs `skill_vs_blend_ci_low`).
- Optional check: 80 % interval coverage within ±5 pp (only if quantiles exist).
- `fail`: any evaluated check is false. `pass`: all required checks true and no optional check false. `inconclusive`: nothing failed but a required check could not be evaluated (e.g. no CI yet). `baseline_only`: the run had no candidate model.

## 7. Rules for code that writes results
- Always go through `RunRecorder`; use it as a context manager so crashes become `failed` runs.
- Baselines and the candidate must be scored on the same split and horizons.
- Test metrics are rejected unless `RunRecorder(..., final=True)`.
- Keep `RESULTS.md` short (target < 80 lines). Put bulk data in CSV files, not in Markdown.
- Never overwrite a run folder; each run gets a new `run_id`.