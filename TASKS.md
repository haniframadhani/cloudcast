# TASKS.md

> Agents write code, configs and tests only. **Training, evaluation on real data, export and inference are run by the human** (AGENTS.md rule 11). Tasks below that say "train", "run" or "compare" mean: implement it, then hand the human the exact command and wait for the reported results. Tests that really train/predict are marked `needs_run` and are excluded from the default `pytest` run.

Legend: `[ ]` todo · `[~]` in progress · `[x]` done · **(H)** needs human decision. Update after every task.

## Current state (handoff — 2026-12-15)

**Phase 4 is done; Phase 5 has not started — begin at T5.1 (see "Next move" under Phase 5).**

- **Working tree**: all Phase 4 code, configs, tests and docs are uncommitted as of 2026-12-15. Every Phase 4 run records `git_hash: 6e3820a` (the Phase 3 commit) because of that; commit Phase 4 before starting Phase 5 so later run hashes are meaningful.
- **Artifacts**: runs live in `experiments/<site_id>/<run_id>/` (`config.yaml`, `git_hash.txt`, `metrics.json`, `metrics.md`, `notes.md`, `predictions.parquet`, plus `comparison.json/md` after `evaluate --run`); ablations in `experiments/<site_id>/<run_id>_ablations/`; bundles in `models/<site_id>/<run_id>/<target>/h_XX/`. `models/` and `data/` are git-ignored. Experiment records are tracked **except `predictions.parquet`** (git-ignored: 134 MB of per-row output; the tracked metadata/comparison files are ~8 MB). Nothing is deleted from disk. `evaluate --run` needs `predictions.parquet`, so re-running a comparison requires re-training or keeping the local file.
- **Phase 4 results** (all human-run, example site, `era5`, target `cloud_cover`, test 2024-01-01 → 2026-12-05, h=1–24, acceptance rule is h≥3):
  - Best point model: raw LightGBM L1 — baseline `20261214T040552Z_6e3820a` test MAE 13.564 (bias +5.95), search-long `20261215T090858Z_6e3820a` 13.540; tied within noise, prefer the simpler baseline. Ridge `20261214T035744Z_6e3820a` 14.588.
  - All-target run `20261214T113255Z_6e3820a`: test MAE `cloud_cover` 13.564, `_low` 12.822, `_mid` 18.326, `_high` 18.227; every target beats persistence, climatology and diurnal persistence at 22/22 horizons ≥3 h.
  - Ruled out for the point model: L2 (`configs/lgbm_l2.yaml`, `20261214T104208Z_6e3820a`, MAE 14.552, bias +0.98 — bias fixed, MAE worse); per-horizon validation bias calibration (`configs/lgbm_calibrated.yaml`, `20261215T115627Z_6e3820a`, MAE 15.145, bias −0.49 — keep `calibrate_bias: false`); more boosting rounds (1200 vs 3000 identical: tuning is exhausted).
  - Ablation (validation only, `20261215T040849Z_6e3820a_ablations`): drop `moisture` +0.170 MAE, `pressure` +0.018, `radiation` −0.001; full drop-one-at-a-time not run.
  - Detailed notes are under T4.1–T4.7 below.
- **Reusable for Phase 5**: `features/` package (`load_interim`, `build_issue_features`, `build_direct_dataset`), `models/split.py::chronological_split` (192 h purge), `models/baselines.py`, `utils/metrics.py`, `utils/device.py::get_device`, `utils/repro.py`, the `train.py` experiment-record writer, and the checksummed bundle pattern in `models/tabular_bundle.py`. There is no `export`/`promote`/`list-models`/`predict` yet (Phase 8; CLI exits 2).
- **Environment**: check with `python -m cloudcast setup-check` (do not assume another machine; machine facts belong only in the git-ignored `LOCAL_ENVIRONMENT.md`). Phase 5 needs the PyTorch extra (`.[dl]`) and, for ONNX export, `.[inference]`.

## Phase 0 — Setup (M0)
- [x] T0.1 Create repo skeleton from `AGENTS.md` §3, `pyproject.toml`, `ruff`, `pytest` config, Typer CLI entry `python -m cloudcast` (no Makefile; CLI has `setup-check` plus registered model commands that stop with exit 2)
- [x] T0.2 Copy sample CSV to `data/raw/openmeteo_sample.csv` (read-only) — sha256 `817bb94d…0f82`, byte-identical to the original download, `chmod 444`; verified 505 columns, 48 hourly + 2 daily rows. Site facts stay inside the file (docs never hard-code them).
- [x] T0.3 Config system (`configs/*.yaml`), seeding util, logging util, `get_device()` helper (`auto|cpu|gpu`, ROCm-aware, safe CPU fallback, logs choice) — `src/cloudcast/utils/{config,seeding,logging,device}.py` + tests
- [x] T0.5 **(H)** Record GPU model + ROCm version; check PyTorch ROCm support; write install steps in README — resolved: GPU is AMD Radeon Vega iGPU (Picasso/Raven 2), ROCm not installed, card absent from the ROCm supported-GPU matrix → CPU path, `device: auto` → `cpu`. Machine facts now live only in the git-ignored `LOCAL_ENVIRONMENT.md` (AGENTS.md rule 13); README keeps generic CPU/ROCm install steps
- [x] T0.4 CI: lint + tests on Ubuntu, Windows, macOS (CPU) — `.github/workflows/ci.yml`: ruff job (3.11) + test matrix {ubuntu, windows, macos} × {3.11, 3.14}, CPU only; `tzdata` added for Windows zoneinfo. Inert until the repo is under git
- [x] T0.6 `configs/sites/<site_id>.yaml` schema + loader; first site config from the sample CSV metadata — one example config under `configs/sites/`, `load_site()`; dates are the 2-day sample window until T2.1
- [x] T0.7 `setup-check` command (OS, Python, torch build, ROCm/HIP availability, onnxruntime, lightgbm) — also reports resolved device and site configs
- [x] T0.8 Install docs: CPU install for Linux/Windows/macOS; ROCm install notes for Linux AMD GPU — README "Install" + "Hardware of this machine" sections

## Phase 1 — Data parsing & sample EDA (M0)
- [x] T1.1 `src/cloudcast/data/parse_openmeteo_csv.py`: read 2-line metadata header + data table; returns metadata dict + DataFrame; handles `NaN` and `(undefined)`/empty units
- [x] T1.2 Split hourly (`YYYY-MM-DDTHH:MM`) from daily (date-only); the sample has a *second* daily header + 2 daily rows, so the parser reads blocks, drops the repeated `time` row, and drops columns that belong only to the other block
- [x] T1.3 `parse_column()`: `variable_source (unit)` → `Column(variable, source, unit)`; longest-source-first match (underscores in source names), non-greedy variable
- [x] T1.4 `drop_empty_columns()` + `availability()`; per-source cloud availability: `era5` 48/48, `era5_land` 0/0 (no clouds), others 48/48
- [x] T1.5 `to_utc_index()` (site-local → UTC) + `validate_hourly_index()`; sample = 48 hourly, monotonic, unique, 1 h steps, 2026-11-17 16:00Z → 2026-11-19 15:00Z
- [x] T1.6 Unit tests: `tests/test_parse_openmeteo_csv.py` (22 tests) + tiny fixture `tests/fixtures/openmeteo_tiny.csv`; sample smoke test skips when the CSV is absent
- [x] T1.7 `notebooks/01_sample_eda.ipynb` — diurnal cloud layers, layer correlation, source agreement; run with `jupyter lab notebooks/01_sample_eda.ipynb` (human executes)
  - Note: `era5_seamless` == `era5` exactly over the sample window; `archive_best_match`/`ecmwf_ifs` agree (r≈1.0) but differ from `era5` by ~30 pp mean

## Phase 2 — Full-history data (M1)
- [x] T2.1 **(H)** Confirm source (`era5` default), variables, start year (later sites reuse the same pipeline) — resolved 2026-12-10 (human): source `era5`, variables `ml_core` preset, **earliest available → latest available**; site config now 1940-01-01 → 2026-12-05 (last ~5 days excluded, archive API fills them late)
- [x] T2.2 Variable allow-list in `configs/data.yaml` (cloud layers, T, RH, dew point, pressure, wind, precip, boundary layer height, water vapour, radiation for lag-only use) — `hourly: ml_core` preset in `configs/variables.yaml` (32 variables, exactly the downloaded set); radiation/sunshine/weather_code are lag-only by `DATA_SPEC.md` §5
- [x] T2.3 `download.py`: Open-Meteo Historical Weather API, hourly, chunked by year, retry/backoff, cache to `data/<site_id>/raw/api/` — `src/cloudcast/data/download.py` + `python -m cloudcast download --site <site_id>` (site config + `configs/variables.yaml` presets; `--start-date/--end-date/--chunk-days/--no-cache/--dry-run`; existing files are skipped, never overwritten). Tests in `tests/test_download.py` use a fake client; the legacy `fetch_open_meteo.py` was removed. Verified against current Open-Meteo archive API docs (2026-12-12).
  - Note 2026-12-12: `download --dry-run` plans 87 yearly requests for 1940-01-01 → 2026-12-05 with 32 `ml_core` variables and `era5`; no request is made. The 2026-12-11 full-history fetch (762,024 rows × 34 columns, git-ignored) remains the raw input.
- [x] T2.4 `clean.py`: build continuous hourly UTC index, report gaps, clip ranges, write parquet to `data/interim/` — `src/cloudcast/data/clean.py` + `python -m cloudcast clean --site <site_id>`, tests in `tests/test_clean.py`
  - Real run: 762,024 rows, 32 columns, **0 missing hours**, 0 duplicates, 0 clipped values (era5 is already in range). Output `data/<site_id>/interim/era5_hourly.parquet` (46 MB) + `era5_hourly.json`, both git-ignored.
- [x] T2.5 Data-quality report (missingness by year, range checks, source changes, cloud-cover distribution) — `src/cloudcast/data/quality.py` + `python -m cloudcast quality --site <site_id>` writes `<source>_quality.md` and `<source>_quality.json` next to the interim parquet; tests in `tests/test_quality.py`.
  - Real run (2026-12-12): `data/<site_id>/interim/era5_quality.md`. 762,024 rows, 0 missing hours, 0 duplicates, 0 clipped values; only one raw source/chunk, so no source switching. 6 leading UTC hours are all-NaN (local 1940-01-01 00:00–05:00); `boundary_layer_height` and `total_column_integrated_water_vapour` miss 4,374 h (182 days) in 2024; 13–15 NaNs near the start for precipitation/weather_code/radiation/gusts. Cloud cover p50 = 97 %, mean 84.9 %, strongly U-shaped. Historic offsets place the first local row on 1939-12-31 (+07:20 before 1941); see PLANNING.md §10.
- [x] T2.6 Notebook `02_full_eda.ipynb`: seasonality, diurnal cycle by month, autocorrelation (ACF) by lag, U-shaped distribution of cloud %, ENSO/monsoon effects — thin plotting runner over `src/cloudcast/data/eda.py` (tests in `tests/test_eda.py`); notebook JSON only, cells not executed by the agent. Human runs `jupyter lab notebooks/02_full_eda.ipynb` after `clean`/`quality`; external ENSO/MJO indices are deferred to T7.4.
  - Reusable-helper check on the full ERA5 table (2026-12-12): ACF of `cloud_cover` = 0.91 at 1 h, 0.39 at 24 h, 0.18 at 168 h; class shares clear 3.4 %, partly 7.6 %, mostly 20.9 %, overcast 68.1 %. These are descriptive statistics, not model results.

## Phase 3 — Splits, baselines, harness (M2)
- [x] T3.1 `split.py`: chronological train/val/test + purge gap; walk-forward folds
  - `src/cloudcast/models/split.py`: `chronological_split()` uses the last complete UTC calendar years (`test_years`/`val_years` from `configs/train.yaml`) and drops `purge_gap_h` (default 192 h = max horizon + max lag) at both boundaries; `walk_forward_folds()` yields expanding-window yearly folds (oldest first) for model selection. Timezone-aware indexes are normalised to UTC; an incomplete history raises instead of silently returning an empty split. Tests `tests/test_split.py`.
- [x] T3.2 `metrics.py`: MAE, RMSE, bias, skill scores, Brier/accuracy for classes, pinball loss, per-horizon aggregation
  - `src/cloudcast/utils/metrics.py`: `mae`, `rmse`, `bias`, `skill_score` (vs a baseline), class `classification_accuracy`, `multiclass_brier`, `pinball`, `empirical_coverage`, `per_horizon_report` (columns `h_1..h_24`) and `slice_report` (local hour, season, month, UTC year). NaN pairs are dropped pairwise. Tests `tests/test_metrics.py`.
- [x] T3.3 Baselines: persistence, climatology (hour×month), diurnal-persistence (same hour yesterday)
  - `src/cloudcast/models/baselines.py`: `persistence` reads `y(t0)`, `diurnal_persistence` reads `y(t0+h-24)` (h ≤ 24 only), `climatology` fits mean by (local hour, month) on train only; predictions clipped to 0–100. A causality guard rejects reads past `t0`. Tests `tests/test_baselines.py`.
- [x] T3.4 `evaluate.py`: report per horizon + slices (hour, month, season)
  - `src/cloudcast/evaluate.py` + `python -m cloudcast evaluate --site <site_id>`: builds the split, evaluates all three baselines per target on val and test, and writes `experiments/<site_id>/baselines/metrics.json` + `metrics.md` (per-horizon MAE/RMSE/bias/n and hour/season/month/year slices). **Human runs it** (AGENTS.md rule 11); no agent-side metrics. Tests `tests/test_evaluate.py` on synthetic data.
- [x] T3.5 Leakage tests: assert no feature timestamp > t0; assert forbidden columns not in feature set
  - `tests/test_split_leakage.py`: split and walk-forward windows keep the full purge gap, persistence reads only `y(t0)`, lag features never read after `t0`, and forbidden target-time columns (`cloud_cover*`, radiation, weather code, precipitation, `*_spread*`) are rejected by `cloudcast.utils.leakage` (also covered by `tests/test_leakage.py`).

## Phase 4 — Feature engineering & tabular models (M3)
**Status: done (2026-12-15)** — T4.1–T4.7 and T4.6a complete; all experiments are human-run and recorded below.
- [x] T4.1 Calendar + solar features (`pvlib` or own solar position)
  - `src/cloudcast/features/calendar.py` + `solar.py`: sin/cos of local hour, day-of-year and month, plus NOAA solar zenith/elevation/cos-zenith, `is_day` and terrestrial radiation derived only from the site config. **Resolved (human, 2026-12-14): one fixed UTC offset from the site config** for calendar features (not per-timestamp historic zoneinfo offsets, which only affect plotting/summaries). No `pvlib` dependency. Tests `tests/test_features_calendar.py`.
- [x] T4.2 Lag/rolling features with strict causality
  - `src/cloudcast/features/lags.py`: `lag_frame`/`rolling_frame` (mean/std/min/max over `rolling_windows_h`) and `build_issue_features`, which only reads data at or before `t0` and tags every column with a feature group. Overview columns are per source; no same-timestamp target-adjacent columns. Tests `tests/test_features_lags.py`, leakage covered in `tests/test_split_leakage.py`.
- [x] T4.3 Direct multi-horizon dataset builder (rows = issue time × horizon)
  - `src/cloudcast/features/dataset.py`: `build_direct_dataset()` emits one row per (issue time, horizon), keeps a target-time whitelist (calendar + solar geometry only) and never reads target-time weather. `issue_index_for_targets()` aligns each split. `src/cloudcast/features/build.py` persists `data/<site_id>/processed/features_<source>.parquet` (+ `.json`). Tests `tests/test_features_dataset.py`, `tests/test_features_build.py`.
- [x] T4.4 Ridge baseline
  - `src/cloudcast/models/linear.py` + `configs/ridge_baseline.yaml`: per-horizon Ridge with a train-only scaler encoded in `scaler.json`; numpy-only reload, no sklearn at inference. Run with `python -m cloudcast train --site <site_id> --config configs/ridge_baseline.yaml` (human). Tests `tests/test_models_linear.py`.
- [x] T4.5 LightGBM (hyper-parameter search on validation only) — implement + config; **human runs the training/search**
  - `src/cloudcast/models/gbm.py` + `configs/lgbm_baseline.yaml`: per-horizon LightGBM, early stopping on validation, optional deterministic random search over `search.param_grid` on validation horizons only (test is never read). Native `.txt` model. The config sets `targets: [cloud_cover]`; use `targets: []` for all layers. **Human runs** the command.
  - Note 2026-12-14 (human-run, example site, `era5`, primary target `cloud_cover`, h=3–24, test 2024-01-01 → 2026-12-05): Ridge run `20261214T035744Z_6e3820a` test MAE 14.588, LightGBM run `20261214T040552Z_6e3820a` test MAE 13.564. Mean skill vs persistence on test +0.109 (Ridge) and +0.172 (LightGBM); LightGBM beats persistence, climatology and diurnal persistence at all 22 evaluated horizons, Ridge loses to persistence at h=1–3. LightGBM test bias is +5.95 pp (forecasts run high) and its RMSE (22.07) is above Ridge (20.76) despite the lower MAE.
  - Note 2026-12-15 (follow-up runs, same site/split): L2 objective `20261214T104208Z_6e3820a` test MAE 14.552, RMSE 20.841, bias +0.98 — squared loss fixes the bias but costs ~1 pp MAE vs L1 (13.564), so L1 stays the better point model. All-target run `20261214T113255Z_6e3820a`: test MAE 13.564 (`cloud_cover`), 12.822 (`low`), 18.326 (`mid`), 18.227 (`high`); every target beats persistence/climatology/diurnal persistence at 22/22 horizons ≥3 h; test biases +5.95/+0.56/−6.09/+6.38. Search run `20261214T231717Z_6e3820a` picked `learning_rate 0.03`, `min_data_in_leaf 200`, `feature_fraction 0.7` and changed val MAE 11.067 → 11.063 and test 13.564 → 13.540 (noise-level), but its `best_iteration` hits the 1200-round cap at h=1–6, so the round limit is binding and a larger `num_boost_round` is the next check. Ablation `20261215T040849Z_6e3820a_ablations` (validation only): full 11.067; drop `moisture` 11.237 (+0.170, the only material group), drop `pressure` 11.085 (+0.018), drop `radiation` 11.066 (−0.001, no signal). Full drop-one-at-a-time was not run.
  - Note 2026-12-15: round-cap check `20261215T090858Z_6e3820a` (same search, `num_boost_round` 3000) kept the same params, val 11.055, test 13.540 — identical to the 1200-round search. `best_iteration` still reaches the cap at h=1/3/4 but per-horizon test MAE moves by ≤0.03 pp, so the model is at its plateau and further round increases are not worth it. Hyper-parameter tuning on this feature set is exhausted; the remaining gap is the +6 pp bias (median vs mean) and the feature set, not the search.
  - Note 2026-12-15: bias calibration `20261215T115627Z_6e3820a` (`configs/lgbm_calibrated.yaml`, per-horizon validation offset subtracted at predict) fixed the bias on test (+5.95 → −0.49 pp) but **cost MAE**: test 13.564 → 15.145, RMSE 22.074 → 21.202, skill vs persistence +0.172 → +0.074 (still 22/22 horizons ≥3 h). The offsets grow from +1.42 pp at h=1 to +7.75 at h=24. This is the expected L1/median effect on a U-shaped target: subtracting the bias moves forecasts off the MAE-optimal median, and it loses to the plain L2 run (test MAE 14.552, RMSE 20.841). Keep `calibrate_bias: false` for the point model; calibration stays an opt-in utility for consumers that need unbiased output.
- [x] T4.6 Feature importance / SHAP; ablations (drop humidity, drop pressure, etc.)
  - Importance is computed with `importance_type` (`gain`/`split`) and summed across horizons. Optional SHAP (`shap_max_rows`) runs TreeSHAP on the first horizon's validation rows and is written to `shap_importance` (needs `pip install shap`). `python -m cloudcast ablate --site <site_id> --config configs/lgbm_baseline.yaml` drops one feature group at a time and reports validation MAE to `experiments/<site_id>/<run>_ablations/` (validate-only; never test).
- [x] T4.6a Save/load LightGBM models in native format with scaler + feature list; test that a reloaded model gives identical predictions
  - `src/cloudcast/models/tabular_bundle.py` saves the native model file, `scaler.json`, the exact feature order and `bundle.json` with a SHA-256 per file; `load()` verifies site id and checksums. Tests `tests/test_tabular_bundle.py` (stub bundle, default) and a real reload-identical test marked `needs_run` in `tests/test_models_gbm.py` (human/CI only).
- [x] T4.7 Experiment log entry + comparison table vs baselines
  - `src/cloudcast/train.py` writes `experiments/<site_id>/<run_id>/` (`config.yaml`, `git_hash.txt`, `metrics.json`, `metrics.md`, `predictions.parquet`, `notes.md`) and bundles under `models/<site_id>/<run_id>/`. `src/cloudcast/compare.py` + `python -m cloudcast evaluate --site <site_id> --run <run_id>` writes `comparison.json`/`comparison.md` with per-horizon skill vs persistence/climatology/diurnal-persistence. **All train/evaluate commands are human-run** (AGENTS.md rule 11); metrics are pasted back by the human. Tests `tests/test_train.py`, `tests/test_compare.py`.

## Phase 5 — Deep learning (M4)
**Next move (from 2026-12-15): start at T5.1.**
- Read the Phase 4 notes above and `PLANNING.md` §5–§6 first. Reuse exactly the same splits (`chronological_split`, purge gap derived from `configs/features.yaml` = 192 h), the same interim table/source, horizons/targets from `configs/features.yaml`, `utils/metrics.py`, and the `experiments/<site_id>/<run_id>/` record shape so DL results are comparable with Phase 4.
- T5.1: build a windowed sequence module (e.g. `features/windows.py`): input windows ending at issue time `t0` (≤168 h), multi-horizon targets `t0+1..+24`; normalisation statistics fitted on the train split only and stored in the bundle; target-time inputs remain deterministic calendar/solar geometry only (`DATA_SPEC.md` §5; run the `leakage-check` skill before adding features). A natural design is one window tensor per issue time with the horizon as an output dimension (contrast with Phase 4's per-horizon tabular models).
- T5.2: GRU/LSTM encoder → multi-horizon head in `models/`; select the device only via `utils/device.py::get_device(cfg)`; CPU must always work; optional AMD GPU via ROCm on Linux.
- T5.5/T5.5a: training loop (early stopping, LR schedule, gradient clipping, thread count), checkpoint `best`/`last` with `--resume`, export `weights.safetensors`. Follow AGENTS.md rules 10/11: no pickle, weights git-ignored, **the human runs every real train/evaluate/export**; agent writes code/configs/tests (stub-based by default, real fits under `@pytest.mark.needs_run`) and hands over exact commands.
- T5.6: comparison script across models under identical splits/metrics, ≥3 seeds with mean ± std; validate against the Phase 4 LightGBM baseline. T5.7: bounded output (sigmoid ×100) vs clip.
- Still open before/while doing T5.6: the Phase 4 bias result shows L1/median forecasts run ~+6 pp high on the U-shaped target; decide (ask the human) whether Phase 5 reports MAE only or MAE + bias/RMSE and whether an unbiased variant is required (see `PLANNING.md` §10).
- [ ] T5.1 Windowed dataset (PyTorch `Dataset`), normalization fitted on train
- [ ] T5.2 GRU/LSTM encoder → multi-horizon head
- [ ] T5.3 TCN
- [ ] T5.4 Small Transformer/N-HiTS-style variant (CPU-sized, optional)
- [ ] T5.5 Training loop: early stopping, LR schedule, gradient clipping, device + thread count from config; benchmark CPU vs AMD GPU speed
- [ ] T5.5a Checkpointing: save `best` and `last` (weights, optimizer, epoch, RNG) every epoch; `--resume` support; export `weights.safetensors`
- [ ] T5.5b Test (`needs_run`, human only): weights trained on GPU load and give matching outputs on CPU
- [ ] T5.6 (human runs the experiments; agent builds the comparison/report script) Compare all models under identical split and metrics; multiple seeds (>=3) with mean ± std
- [ ] T5.7 Bounded output (sigmoid ×100) vs unbounded + clip

## Phase 6 — Probabilistic forecasting (M5)
- [ ] T6.1 Quantile regression (10/50/90) with LightGBM and NN
- [ ] T6.2 Alternative: classification into clear/partly/mostly/overcast bins with calibrated probabilities
- [ ] T6.3 Calibration plots, coverage of 80% interval, CRPS (approx. from quantiles)

## Phase 7 — Extensions (optional)
- [ ] T7.1 **(H)** Post-process NWP forecasts using Historical Forecast / Previous Runs data
- [ ] T7.2 ~~Multi-site model~~ dropped by policy: one model per location
- [ ] T7.3 Validate against satellite or station cloud observations
- [ ] T7.4 Add external climate indices (ENSO, MJO)
- [ ] T7.5 Multi-task learning (cloud layers + precipitation + radiation)

## Phase 8 — Packaging (M6)
- [ ] T8.1 `predict` CLI: fetch latest data → forecast next 24–72 h, using only the exported bundle
- [ ] T8.1f Model registry: `models/<site_id>/<version>/`, `latest.json`, `list-models`, `promote` (only if validation metric beats current, unless `--force`)
- [ ] T8.1g Load-time checks: SHA-256 of files, site match, library-version warning; clear error if no model exists ("run `train` first")
- [ ] T8.1h Test (`needs_run`, human/CI only): train → save → delete in-memory model → `predict` from disk reproduces the same forecast without any training code path
- [ ] T8.1i `.gitignore` for `models/` and `experiments/*/checkpoints/`; README note on sharing weights (Git LFS / release assets)
- [ ] T8.1j **(H)** Retrain policy: manual only, or scheduled (e.g. monthly with new data) plus drift alert?
- [ ] T8.1a Bundle format + loader: weights/ONNX, scaler, feature order, horizons, site metadata, training range, library versions
- [ ] T8.1b ONNX export of GRU/TCN + parity test (PyTorch vs onnxruntime within tolerance); LightGBM native export
- [ ] T8.1c Inference guard: refuse if input lat/lon does not match the bundle's site
- [ ] T8.1d Cross-OS test (`needs_run`, human/CI only): train a tiny model on Linux, run inference on Windows and macOS (CI)
- [ ] T8.1e `new-site` recipe: copy site config → download → train → evaluate → export; document in README
- [ ] T8.2 Model card (data, limits, metrics, intended use)
- [ ] T8.3 README with quick start; final report with plots
- [ ] T8.4 **(H)** Optional service (FastAPI) / scheduled job

## Parking lot
- Do we need cloud *type* or only cover?
- Is forecasting a modelled variable acceptable, or is observation validation required?
