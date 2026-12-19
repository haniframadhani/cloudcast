# TASKS.md

> Agents write code, configs and tests only. **Training, evaluation on real data, export and inference are run by the human** (AGENTS.md rule 11). Tasks below that say "train", "run" or "compare" mean: implement it, then hand the human the exact command and wait for the reported results. Tests that really train/predict are marked `needs_run` and are excluded from the default `pytest` run.

Legend: `[ ]` todo · `[~]` in progress · `[x]` done · **(H)** needs human decision. Update after every task.

## Current state (handoff — 2026-12-18)

**Phases 4 and 5 are done (code, tests and human-run experiment grids). Phase 6 code and human-run results are recorded (quantile 80% coverage acceptance still fails). Phase 7 optional extensions (T7.1 NWP post-processing, T7.3 observation validation, T7.4 climate indices, T7.5 multi-task learning) are implemented, their human-run experiments are recorded, and Phase 7 is closed (2026-12-19). T7.1 showed no measurable gain under the current split, T7.3 validated against satellite and station observations, T7.4 showed no measurable gain, and T7.5 has a single seed only. T7.2 is dropped by policy. Phase 8 is not started.**

- **Git state**: Phase 7 code, configs, tests, docs and experiment metadata are committed on top of the Phase 6 commit `5ed74f5` (close-out 2026-12-19). The Phase 7 human-run experiments ran before that commit, so their `git_hash` is `5ed74f5`; Phase 4 runs record `6e3820a`, Phase 5 `05a4eca`, Phase 6 `515b992`. All training/download/validation commands are human-run (AGENTS.md rule 11). Phase 8 is not started.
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
**Status: done (2026-12-17) — code, default tests and the 3-seed × 4-architecture experiment grid are complete (all runs human-run).**
- 3-seed results (human-run, same site/split, 48 h window, L1 loss, sigmoid output, CPU; mean ± sample std; every bounded architecture beats persistence, climatology and diurnal persistence at 22/22 test horizons ≥3 h):

  | model | seeds | test MAE all h | test MAE h≥3 | test RMSE | test bias | skill vs persistence h≥3 | Δ vs LightGBM h≥3 |
  |---|---|---|---|---|---|---|---|
  | tcn_baseline | 3 | **13.315 ± 0.031** | **13.825 ± 0.032** | **21.657 ± 0.082** | +6.261 | **0.190** | **−0.340** |
  | transformer_baseline | 3 | 13.339 ± 0.024 | 13.851 ± 0.014 | 21.820 ± 0.160 | +6.418 | 0.189 | −0.314 |
  | gru_baseline | 3 | 13.398 ± 0.073 | 13.913 ± 0.077 | 21.837 ± 0.115 | +6.362 | 0.185 | −0.251 |
  | lstm_baseline | 3 | 13.516 ± 0.028 | 14.005 ± 0.006 | 22.073 ± 0.090 | +6.626 | 0.179 | −0.159 |
  | lightgbm (Phase 4 baseline) | 1 | 13.564 | 14.164 | 22.074 | +5.949 | 0.172 | — |

  - Validation: GRU 11.153 ± 0.051, TCN 11.183 ± 0.061, Transformer 11.230 ± 0.026, LSTM 11.324 ± 0.090 (all below the LightGBM val 11.535, but the DL val→test gap is ~2.2 pp, so the val advantage does not fully transfer).
  - **Architecture ranking is not separable**: TCN vs Transformer differ by 0.026 MAE at h≥3 against seed stds of 0.032/0.014; TCN vs GRU 0.088; GRU vs LSTM 0.092. Only LSTM is consistently last (0.18 behind TCN). Treat TCN/Transformer/GRU as tied and choose on cost: GRU 16 min, Transformer 27 min, TCN 31 min per CPU run.
  - LightGBM remains better at h=1–2 (test h=1 5.69 vs 6.6–7.2 DL, h=2 8.52 vs 8.8–9.1), so a per-horizon hybrid would gain only ~0.05 MAE overall — not worth the extra production path.
  - Transformer seed 1 hit the epoch cap (`early_stopped=False`, best epoch 24/25); all other runs early-stopped. Raising `max_epochs` is the only untested lever, expected gain ≲0.03 MAE.
  - Bounded vs unbounded (seed 0 only, `gru_unbounded` `20261216T112443Z_05a4eca`): sigmoid 13.356 vs clip 13.883 test MAE and 22/22 vs 21/22 horizons — **keep `output: sigmoid`**; the clip variant is not being extended to 3 seeds.
  - Run IDs — GRU seed 0/1/2: `20261216T090328Z`, `20261216T115910Z`, `20261216T132657Z`; LSTM: `20261216T093234Z`, `20261216T121217Z`, `20261216T134040Z`; TCN: `20261216T095656Z`, `20261216T122258Z`, `20261216T134921Z`; Transformer: `20261216T103959Z`, `20261216T125348Z`, `20261216T142148Z` (all `_05a4eca`). The duplicate GRU seed-0 run `20261216T110708Z_05a4eca` was removed from the experiment tree, so `compare-models` now reports 3 seeds for all four groups; its orphan model bundle was also removed on 2026-12-19.
  - Still open: GPU benchmark (no GPU visible) and ONNX/onnxruntime export (Phase 8).
- Code: `src/cloudcast/features/windows.py` (causal windows ending at `t0`, deterministic target-time calendar/solar features, train-only `WindowScaler`/`WindowedDataset`), `src/cloudcast/models/sequence.py` + `sequence_params.py` (GRU, LSTM, causal TCN, small Transformer; multi-horizon head; sigmoid×100/`clip`; masked L1/Huber/MSE), `models/checkpoint.py` (safetensors weights + optimizer, JSON metadata/RNG, no pickle), `models/sequence_bundle.py` (checksummed `weights.safetensors` + `scaler.json` + `bundle.json`), `train_sequence.py` (chronological split with 192 h purge, early stopping, Plateau/Cosine LR, gradient clipping, `num_threads`, `best`/`last` checkpoints, `--resume`, experiment record + `train_log.jsonl`), `compare_models.py` (multi-seed mean±sample std, deltas/skill vs Phase 4 LightGBM baseline), `benchmark.py` (synthetic CPU/GPU step timing).
- Configs: `configs/gru_baseline.yaml`, `gru_unbounded.yaml` (`output: clip`), `lstm_baseline.yaml`, `tcn_baseline.yaml`, `transformer_baseline.yaml`; `configs/train.yaml` has `num_threads: 4`; `pyproject.toml` `.[dl]` adds `safetensors`. Weights/checkpoints/bundles stay git-ignored (`.gitignore`: `experiments/*/*/checkpoints/`, `models/*/*/`).
- CLI: `train` dispatches sequence configs and adds `--seed`/`--resume` (rejected for tabular configs); `compare-models`, `benchmark`; `evaluate --run` reuses Phase 4 comparison. Default `pytest` passes without torch/safetensors; real forward/training/bundle/GPU→CPU tests are `@pytest.mark.needs_run` (19 tests, skipped by default).
- Evaluation decision: `PLANNING.md` §10 resolved — report MAE + RMSE + bias in the Phase 4 record shape; L1 default loss; no separate unbiased model required.
- **Decision (2026-12-17): close Phase 5.** The 3-seed grid answers the architecture question: TCN, Transformer and GRU are tied within seed noise (13.315/13.339/13.398 test MAE, stds 0.014–0.077) and LSTM is last. No further architecture search is justified; remaining tuning levers are worth ≲0.03 MAE (Transformer epoch cap, longer windows) while the dominant error is the +6.3 pp bias and the target's intrinsic spread.
- **Preferred model families:** LightGBM for the point forecast at h=1–2 and as the cheap baseline; TCN as the DL reference for h≥3. Deep learning buys ~0.34 MAE at h≥3 and ~0.67 overall over the Phase 4 LightGBM run at 15–30 min CPU training versus seconds, so the DL path is optional unless Phase 6 probabilistic work needs a sequence model.
- **Optional follow-ups (human-run, only if wanted):** raise `max_epochs` to 40 for `configs/transformer_baseline.yaml` (seed 1 hit the cap) and rerun 3 seeds; or test `window_h: 168` for TCN. Both are cheap but expected to move MAE by less than the seed std.
  ```sh
  # Only if pursuing the epoch-cap question:
  python -m cloudcast train --site <site_id> --config configs/transformer_baseline.yaml --device auto --seed 0
  python -m cloudcast train --site <site_id> --config configs/transformer_baseline.yaml --device auto --seed 1
  python -m cloudcast train --site <site_id> --config configs/transformer_baseline.yaml --device auto --seed 2
  python -m cloudcast evaluate --site <site_id> --run <run_id>
  python -m cloudcast compare-models --site <site_id>
  ```
  Note: `compare-models` still pools the 6 Phase 4 LightGBM runs (all seed 0), so its LightGBM `std` is across configurations, not seeds; read that row as one baseline. Phase 5 groups now each have 3 seeds and no warnings.
  Result files: `experiments/<site_id>/model_comparison.md`, each run's `metrics.md`, and `comparison.md`.
- **Paired block bootstrap (human-run; tests EVALUATION.md §7):** run on the best-seed runs from each architecture to see whether the 3-seed gaps are real on the test period. `--run-a` minus `--run-b`; negative diff = A better.
  ```sh
  # TCN vs GRU (seed 2, the leaders' held-out seeds), and TCN vs the LightGBM point model:
  python -m cloudcast compare-runs --site <site_id> \
    --run-a 20261216T134921Z_05a4eca --run-b 20261216T132657Z_05a4eca
  python -m cloudcast compare-runs --site <site_id> \
    --run-a 20261216T134921Z_05a4eca --run-b 20261214T040552Z_6e3820a
  ```
  Result files: `experiments/<site_id>/bootstrap/<run_a>__vs__<run_b>/bootstrap.md` (+ `.json`). Needs each run's local `predictions.parquet` (git-ignored); ~2 s per pair, same split/target default `test`/`cloud_cover`, 7-day blocks, 1000 resamples, seed 0.
- [x] T5.1 Windowed dataset (PyTorch `Dataset`), normalization fitted on train
  - `src/cloudcast/features/windows.py` + `tests/test_features_windows.py`; causal channel builder, target-time geometry whitelist, train-only `WindowScaler` stored in bundle, masks for in-split finite labels.
- [x] T5.2 GRU/LSTM encoder → multi-horizon head
  - `src/cloudcast/models/sequence.py` (`gru`/`lstm` via shared `SequenceForecaster`), config defaults/validation in `sequence_params.py`, configs `gru_baseline.yaml`, `gru_unbounded.yaml`, `lstm_baseline.yaml`; `tests/test_sequence_models.py` (`needs_run` real forward), `tests/test_sequence_params.py`.
- [x] T5.3 TCN
  - Causal dilated Conv1d stack (`TCNEncoder`/`TCNBlock`, left-padded only) in `sequence.py` + `configs/tcn_baseline.yaml`.
- [x] T5.4 Small Transformer/N-HiTS-style variant (CPU-sized, optional)
  - Small encoder-only Transformer with sinusoidal positions (`d_model=48`, `nhead=4`, 2 layers) in `sequence.py` + `configs/transformer_baseline.yaml`.
- [x] T5.5 Training loop: early stopping, LR schedule, gradient clipping, device + thread count from config; benchmark CPU vs AMD GPU speed
  - `src/cloudcast/train_sequence.py` (device only via `get_device`, `torch.set_num_threads`, Plateau/Cosine, early stopping, gradient clip, `--resume`), `src/cloudcast/benchmark.py` + CLI `benchmark` (synthetic steps; writes `experiments/<site_id>/benchmarks/<run_id>/benchmark.{json,md}`), tests `tests/test_train_sequence.py`, `tests/test_benchmark.py`.
- [x] T5.5a Checkpointing: save `best` and `last` (weights, optimizer, epoch, RNG) every epoch; `--resume` support; export `weights.safetensors`
  - `src/cloudcast/models/checkpoint.py` (safetensors weights/optimizer, JSON metadata + RNG + SHA-256, no pickle), `src/cloudcast/models/sequence_bundle.py` (`weights.safetensors`, `scaler.json`, `bundle.json` checksums/site check), bundle written under `models/<site_id>/<run_id>/sequence/`; tests `tests/test_checkpoint.py`, `tests/test_sequence_bundle.py`, resume test in `tests/test_train_sequence.py`.
- [x] T5.5b Test (`needs_run`, human only): weights trained on GPU load and give matching outputs on CPU
  - `tests/test_checkpoint.py::test_gpu_checkpoint_loads_on_cpu_with_matching_outputs` and `tests/test_sequence_bundle.py::test_gpu_saved_bundle_loads_on_cpu_with_matching_outputs` (skip when no CUDA/ROCm device is visible; run with `pytest -m needs_run`).
- [x] T5.6 (human runs the experiments; agent builds the comparison/report script) Compare all models under identical split and metrics; multiple seeds (>=3) with mean ± std
  - `src/cloudcast/compare_models.py` + CLI `compare-models` writes `experiments/<site_id>/model_comparison.{json,md}`; groups by `experiment_name`/`model`, mean ± sample std per horizon and aggregates (`all_h`, `h_ge_3`), deltas/skill vs Phase 4 LightGBM baseline (or `--baseline-run`), compatibility checks; tests `tests/test_compare_models.py`. **Done: 3 seeds for all four bounded architectures; TCN/Transformer/GRU statistically tied, LSTM last.**
- [x] T5.7 Bounded output (sigmoid ×100) vs unbounded + clip
  - `output: sigmoid` vs `output: clip` in config; `SequenceForecaster.forward`/`predict_percent` + bundle clip to [0,100]; `configs/gru_baseline.yaml` vs `configs/gru_unbounded.yaml`; tests in `test_sequence_models.py`, `test_sequence_bundle.py`, `test_config_deep.py`. **Done (seed 0, 1 seed by design): sigmoid GRU test MAE 13.356 vs clip 13.883, 22/22 vs 21/22 horizons ≥3 h — keep `output: sigmoid`.**
- [x] T5.8 Paired block-bootstrap confidence intervals on model differences (EVALUATION.md §7)
  - `src/cloudcast/utils/bootstrap.py` + CLI `compare-runs`: pairs two runs' `predictions.parquet` on `(issue_time, target_time, horizon_h)`, resamples calendar-aligned 7-day *issue-time* blocks (keeps auto-correlation and cross-horizon correlation), reports `diff = MAE_A − MAE_B`, percentile CI, P(A better) and a two-sided bootstrap p-value for `all_h` and `accepted` (the h≥`horizon_min` subset) plus per horizon; writes `experiments/<site_id>/bootstrap/<run_a>__vs__<run_b>/bootstrap.{json,md}`. Skill differences vs a fixed baseline scale linearly (`/ MAE_baseline`). Tests `tests/test_bootstrap.py` (14) + CLI test; ~1.7 s on 616k rows. **Human runs the comparisons; results pending.**

## Phase 6 — Probabilistic forecasting (M5)
**Status (2026-12-17): human-run results are in for all three Phase 6 families, including GRU quantile seeds 0/1/2; acceptance gaps remain.** Results below are human-reported from `experiments/<site_id>/<run_id>/`; no agent-run metrics.
- **Human-run results** (site `kalimantan_0.18N_117.45E`, commit `515b992`, target `cloud_cover`, test n=616128, val n=415872):
  | run(s) | config | val MAE / CRPS | test MAE / RMSE / bias | test probabilistic | baseline check (test h≥3) |
  |---|---|---|---|---|---|
  | `20261217T021619Z_515b992` | `lgbm_quantile.yaml` | 11.072 / 7.192 | 13.551 / 22.093 / +6.043 | CRPS 8.501; 80% cov 0.862 (+6.2 pp, outside ±5 pp); q10/50/90 coverage 0.139/0.507/1.000; width 39.70 | beats persistence/climatology/diurnal 22/22 h (skill +0.172/+0.238/+0.248) |
  | `20261217T035203Z_515b992` | `lgbm_classification.yaml` | 14.397 / — | 16.078 / 20.734 / −1.857 | accuracy 0.672, macro-F1 0.422, Brier 0.438, log loss 0.800, ECE 0.013; 80% cov n/a | beats climatology/diurnal 22/22 h, persistence 18/22 h (skill +0.023/+0.102/+0.114) |
  | `20261217T063303Z_515b992` (seed 0), `20261217T120014Z_515b992` (seed 1), `20261217T121726Z_515b992` (seed 2) | `gru_quantile.yaml` | val MAE 11.174 / 11.193 / 11.128 | **13.384 ± 0.010** / **21.937 ± 0.235** / **+5.966 ± 0.902** (mean ± sample std, 3 seeds) | CRPS **8.409 ± 0.007**; 80% cov **0.652 ± 0.018** (range 0.632–0.667, all outside ±5 pp); q90 coverage 0.758–0.797; width **39.55 ± 0.90** | all 3 seeds beat persistence/climatology/diurnal 22/22 h at test h≥3 (skill ≈ +0.185/+0.251/+0.261) |
  - **Coverage acceptance fails for both quantile models.** LightGBM over-covers because q0.9 saturates at the 100% cap (coverage q0.9 = 1.000); GRU under-covers consistently across all 3 seeds (80% coverage 0.632–0.667; q0.9 coverage 0.758–0.797 vs nominal 0.90). Both have CRPS ≈ 8.4–8.5 and similar widths, so the issue is tail/level calibration, not overall sharpness. GRU 3-seed test MAE (13.384 ± 0.010) is ~0.17 better than LightGBM quantile (13.551); paired bootstrap/compare-models has not been run for the Phase 6 runs yet.
  - **Classification** is well temperature-calibrated (ECE 0.013, val 0.005) but accuracy is dominated by the overcast majority (clear F1 is poor; confusion matrix in `metrics.md`); the expected-value `y_pred` loses to persistence on 4/22 test horizons ≥3 h. `calibration: temperature` vs `none` has not been compared head-to-head yet.
  - All runs wrote `plots/` with no warnings (`warnings: []`); `evaluate --run` comparison records exist next to each run's metrics.
  - **`compare-models` (human-run, updated 2026-12-17):** `experiments/kalimantan_0.18N_117.45E/model_comparison.{md,json}` now includes Phase 6 groups. Test `cloud_cover` h≥3: `gru_quantile` 13.910 ± 0.020 (3 seeds), `gru_baseline` 13.913 ± 0.077 (3), `lgbm_quantile` 14.149 (1), `lgbm_classification` 16.669 (1), `tcn_baseline` 13.825 ± 0.032 (3), `transformer_baseline` 13.851 ± 0.014 (3). Warnings flag 1-run groups (`lgbm_quantile`, `lgbm_classification`, `ridge`, `gru_unbounded`) against the ≥3-seed guidance; the `lightgbm` row still pools 6 configs, not seeds. GRU quantile's point MAE matches GRU baseline and trails TCN by ~0.085 at h≥3 while adding quantiles/CRPS.
  - **Paired block bootstrap (human-run):** `bootstrap/20261217T063303Z_515b992__vs__20261217T021619Z_515b992/bootstrap.{json,md}` (GRU quantile seed 0 vs LightGBM quantile, 154 7-day blocks, 1000 resamples): all h diff −0.178 (−0.342..−0.015), P(A better) 0.984, p=0.032; h≥3 diff −0.261 (−0.436..−0.084), P(A better) 0.998, p=0.004. Per horizon, GRU is worse at h=1–3 (significantly: h1 +0.972, h2 +0.504, h3 +0.257) and better from h=6 onward (h=5 CI includes 0; h=6–24 diffs −0.25 to −0.41), so the aggregate h≥3 win is long-horizon driven while LightGBM wins the first 3 h.
  - The failed GRU attempt `20261217T054513Z_515b992` was fixed by persisting `best_val_loss`/`best_val_score`/`selection_metric` in `checkpoint.py`; that fix is still uncommitted on top of `515b992` (all successful GRU runs used it). Commit it before the next run so the hash matches the code.
  - Note: tabular configs do not accept `--seed`; set `seed:` in the YAML instead (CLI rejects `--seed` for tabular). GRU accepts `--seed 1`/`--seed 2`.
- **Still pending for Phase 6 closure:** a quantile calibration fix or validation-only recalibration to bring 80% coverage within ±5 pp, and (optional) classification calibration `none` vs `temperature` comparison and per-class analysis. Code/configs/tests are committed as `515b992`; default `pytest` and `ruff` pass; real-training tests are `@pytest.mark.needs_run`.
- [x] T6.1 Quantile regression (10/50/90) with LightGBM and NN
  - `src/cloudcast/models/gbm.py`: `QuantileGbmModel` / `fit_quantile_lightgbm` — one native LightGBM booster per `(target, horizon, quantile)` with `objective=quantile`, `alpha=<level>`, `metric=quantile`, early stopping on validation; per-booster `best_iterations` recorded. Predictions are sorted across quantiles, clipped to [0, 100]; q0.5 is also `y_pred`.
  - `src/cloudcast/models/sequence.py` + `train_sequence.py`: `loss: pinball` with the 10/50/90 output head `(batch, targets, horizons, Q)`; sorted/clipped percent predictions, masked pinball loss, checkpoint selection on validation pinball (`val_loss`), MAE still reported from q0.5. Median quantile drives the point metrics in both paths.
  - Configs: `configs/lgbm_quantile.yaml`, `configs/gru_quantile.yaml` (multi-seed with `--seed`). Bundles: tabular `lightgbm_quantile`, sequence bundle records `quantile_levels` and reloads legacy point bundles with `quantile_levels == ()`.
  - Prediction frames keep the point columns and add `y_q10`, `y_q50`, `y_q90`. Tests: `tests/test_probabilistic_config.py`, `tests/test_probabilistic_models.py`, `tests/test_probabilistic_train.py`, quantile cases in `tests/test_sequence_models.py`, `tests/test_train_sequence.py`, `tests/test_sequence_bundle.py`; real fits are `needs_run` (human/CI only).
- [x] T6.2 Alternative: classification into clear/partly/mostly/overcast bins with calibrated probabilities
  - `src/cloudcast/models/gbm.py`: `GbmClassifierModel` / `fit_lightgbm_classifier` — LightGBM multiclass over the existing `CLASS_BINS`/`CLASS_LABELS` (clear/partly/mostly/overcast), early stopping on validation multi-logloss.
  - `src/cloudcast/utils/calibration.py`: validation-only temperature scaling (`calibration: none|temperature`) fitted by minimizing validation log loss (deterministic grid + local refine); test is never used to fit it. `y_pred` is the expected cloud cover from class midpoints; frames add `y_prob_<label>` and `y_class_pred`.
  - Config: `configs/lgbm_classification.yaml`; bundle kind `lightgbm_classifier` with labels/temperature/calibration metadata. Tests: `tests/test_calibration.py`, `tests/test_probabilistic_metrics.py`, `tests/test_probabilistic_train.py`, `tests/test_probabilistic_models.py` (includes classifier bundle save/load).
- [x] T6.3 Calibration plots, coverage of 80% interval, CRPS (approx. from quantiles)
  - `src/cloudcast/utils/metrics.py` + `src/cloudcast/probabilistic.py`: every target/split gets a `probabilistic` block under `target_metrics.<target>.<split>` — quantile: pinball q10/50/90, approximate CRPS from quantiles, `coverage_by_level`, `coverage_80` (acceptance target 0.80 ± 0.05), `mean_width_80`, per-horizon summaries; classification: accuracy, macro-F1, multiclass Brier, log loss, ECE, confusion matrix, reliability curves per class and top-label, per-horizon summaries. Human-readable lines are added to `metrics.md`; `train` prints CRPS/coverage or accuracy/Brier/ECE.
  - `src/cloudcast/utils/plots.py`: headless matplotlib (`Agg`) writes quantile calibration, 80% coverage by horizon, and classification reliability plots to `experiments/<site_id>/<run_id>/plots/`; plot paths are listed in `metrics.json` (`plots`) and `metrics.md`. If matplotlib is missing the run still succeeds and records a warning (matplotlib is in the `.[dev]` extra, but check with `setup-check` / install it to get plots).
  - Tests: `tests/test_probabilistic.py` (plot-write test skips when matplotlib is absent), `tests/test_probabilistic_metrics.py`, `tests/test_probabilistic_train.py`.
- **Human-run Phase 6 commands** (install `.[ml]` for LightGBM and `.[dl]` for the GRU; matplotlib from `.[dev]` for plots):
  ```sh
  python -m cloudcast train --site <site_id> --config configs/lgbm_quantile.yaml --device auto
  python -m cloudcast train --site <site_id> --config configs/lgbm_classification.yaml --device auto
  python -m cloudcast train --site <site_id> --config configs/gru_quantile.yaml --device auto --seed 0
  # optional: --seed 1 / --seed 2 for GRU multi-seed, and same quantile config on all layers with targets: []
  python -m cloudcast evaluate --site <site_id> --run <run_id>
  ```
  Paste back: each run's `experiments/<site_id>/<run_id>/metrics.md` and the `probabilistic` blocks from `metrics.json` (plus `plots/` file list or the missing-matplotlib warning). Compare against the Phase 4 LightGBM / Phase 5 sequence baselines on the same split. No quantile/classification results are recorded until the human reports them.

## Phase 7 — Extensions (optional)
**Status (2026-12-19): Phase 7 is closed.** Code, configs, default tests, CLI commands and the human-run experiments for T7.1, T7.3, T7.4 and T7.5 (seed 0) are recorded; T7.2 is dropped by policy. T7.1 is a negative/inconclusive result under the current split because NWP coverage starts after train/val; T7.4 shows no measurable gain; T7.5 has one seed only.
- [x] T7.1 **(H)** Post-process NWP forecasts using Historical Forecast / Previous Runs data
  - Implemented in `src/cloudcast/data/nwp.py`, `configs/nwp.yaml` and `configs/lgbm_nwp.yaml`; CLI `download-nwp` (with `--dry-run`) and `clean-nwp`. Raw immutable JSON chunks go under `data/<site_id>/raw/nwp/`; the cleaned interim table `data/<site_id>/interim/nwp_hourly.parquet` has columns `nwp_{variable}_lead_{N}d` (Open-Meteo Previous Runs `{variable}_previous_day{N}`). Config default uses the Previous Runs endpoint, `best_match`, leads 1–7 days, start 2024-01-01. Horizon features select the smallest configured lead with `24*N >= horizon_h` (issued at `valid_time - 24*N`) and join causally by `(issue_time, horizon_h)`; `nwp_*` feature columns are added per horizon when `use_nwp: true`. Missing interim data with `use_nwp: true` raises an error. Metrics/config records include `nwp`, `nwp_horizon_features` and a warning when NWP coverage starts after the train split (splits unchanged; NaN before coverage).
  - Human-run commands:
    ```sh
    python -m cloudcast download-nwp --site <site_id> --dry-run    # inspect plan
    python -m cloudcast download-nwp --site <site_id>
    python -m cloudcast clean-nwp --site <site_id>
    python -m cloudcast train --site <site_id> --config configs/lgbm_nwp.yaml --device auto
    python -m cloudcast evaluate --site <site_id> --run <run_id>
    ```
    Paste back: each run's `metrics.md` / `metrics.json` (including `nwp` metadata, `nwp_horizon_features`, any coverage warning and per-horizon metrics) and `comparison.md`.
  - Result (human-run, closed 2026-12-19): `20261218T104453Z_5ed74f5` (`configs/lgbm_nwp.yaml`) test MAE **13.558** (val 11.067); comparison test h≥3 MAE 14.155, beating persistence/climatology/diurnal persistence at 22/22 horizons. Paired bootstrap vs the Phase 4 LightGBM baseline `20261214T040552Z_6e3820a`: diff **−0.006** (95% CI −0.051…+0.036, p=0.72) → no measurable gain. The run also includes climate features, and its NWP features start at 2023-12-31, after the train split; all train/val NWP rows are NaN, so LightGBM cannot learn from them. Closed as no-gain; a 2024+ post-processing split is future work and would require a split change.
- [ ] T7.2 ~~Multi-site model~~ dropped by policy: one model per location
- [x] T7.3 Validate against satellite or station cloud observations
  - Implemented in `src/cloudcast/validate_observations.py`, `configs/observations.yaml` and CLI `validate-observations`. Generic CSV/parquet observations with configurable time/cloud/latitude/longitude columns, percent or fraction cloud units (converted to percent), optional haversine distance filter using site coordinates, and optional nearest-time tolerance join. Reports point metrics vs observations, reanalysis model vs observations, and probabilistic metrics (reusing the probabilistic block with observations as truth) per split; writes `experiments/<site_id>/<run_id>/observation_validation_<source>.{json,md}`. Place observation files at the configured paths (`data/<site_id>/raw/observations/station_cloud.csv` / `satellite_cloud.parquet` by default) before running.
  - Human-run command (after a run has `predictions.parquet`):
    ```sh
    python -m cloudcast validate-observations --site <site_id> --run <run_id> \
      --source station --target cloud_cover
    ```
    Paste back: `experiments/<site_id>/<run_id>/observation_validation_<source>.md` and `.json`.
  - Result (human-run, closed 2026-12-19): satellite proxy (`satellite_cloud.parquet`, NASA POWER SYN1DEG, 2024-01-01 → 2026-09-30) on `20261218T115539Z_5ed74f5`: test n=578,304, model MAE **14.777** vs reanalysis **14.284** (skill −0.035). Station (`station_cloud.csv`, NOAA ISD 96607 Temindung/Samarinda, ~80 km, 3-hourly SYNOP, 2024-01-01 → 2025-03-07, exact-time join): test n=44,520, model MAE **20.713** vs reanalysis **21.329** (skill +0.029); both run cloudier than the station (matched means 89.0/84.0 vs 71.8). Caveats: regional station, oktas×12.5 approximation, only part of the test split.
- [x] T7.4 Add external climate indices (ENSO, MJO)
  - Implemented in `src/cloudcast/data/climate.py`, `configs/climate.yaml` and feature group `climate` (enabled in `configs/features.yaml`); CLI `download-climate` (`--source` repeatable) and `build-climate`. Raw immutable files go under `data/<site_id>/raw/climate/`; the interim `climate_indices.parquet` records `valid_time` and `available_from`. ONI is assigned to the season's middle month and only available after season end + `release_lag_days` (default 45); MJO RMM is available at `valid_time + release_lag_days` (default 1). Features are merged backward-only by `available_from` (optionally age-limited by `max_age_days`) so no record is visible before release; missing config/interim skips climate features silently. Columns: `enso_oni`, `enso_oni_anom`, `mjo_rmm1`, `mjo_rmm2`, `mjo_amplitude`, `mjo_phase_sin`, `mjo_phase_cos`; `metrics.json` records `climate_features` when used. The climate group is wired into tabular issue features and sequence windows.
  - Human-run commands:
    ```sh
    python -m cloudcast download-climate --site <site_id>
    python -m cloudcast build-climate --site <site_id>
    python -m cloudcast train --site <site_id> --config configs/lgbm_baseline.yaml --device auto
    python -m cloudcast evaluate --site <site_id> --run <run_id>
    ```
    Paste back: `metrics.md` / `metrics.json` (including `climate_features`) and `comparison.md`; compare on the same split against the non-climate baseline.
  - Result (human-run, closed 2026-12-19): climate features are in `20261218T104453Z_5ed74f5`; the paired bootstrap against the non-climate Phase 4 baseline `20261214T040552Z_6e3820a` gives diff −0.006 (95% CI −0.051…+0.036, p=0.72) → no measurable gain. (The same run's NWP features are unusable, so this is effectively the climate-only comparison.)
- [x] T7.5 Multi-task learning (cloud layers + precipitation + radiation)
  - Implemented in sequence config/training (`src/cloudcast/models/sequence.py`, `models/sequence_bundle.py`, `train_sequence.py`, `utils/config.py`) with `configs/gru_multitask.yaml`. Separate `auxiliary_targets` list (allowed subset `AUXILIARY_TARGETS`, excludes temperature) with per-target `target_ranges` and positive `target_weights`; per-target sigmoid mapped into each range, weighted masked loss, checkpoint selection MAE on primary cloud targets only, and per-target metrics recorded under `target_metrics` (plus `primary_targets`, `auxiliary_targets`, `target_ranges`, `target_weights` in metrics/config/fingerprint/bundle metadata). Default single-target runs and legacy bundles are unchanged. The sample config uses `targets: [cloud_cover]` and `auxiliary_targets: [precipitation, shortwave_radiation]`.
  - Human-run commands:
    ```sh
    python -m cloudcast train --site <site_id> --config configs/gru_multitask.yaml --device auto --seed 0
    # optional: --seed 1 / --seed 2
    python -m cloudcast evaluate --site <site_id> --run <run_id>
    ```
    Paste back: each run's `metrics.md` / `metrics.json` (`primary_targets`, `auxiliary_targets`, `target_ranges`, `target_weights`, per-target `target_metrics`), bundle at `models/<site_id>/<run_id>/sequence/`, and `comparison.md`.
  - Result (human-run, closed 2026-12-19): seed 0 `20261218T115539Z_5ed74f5` cloud test MAE **13.365** (RMSE 22.166, bias +6.608; val 11.249); comparison test h≥3 MAE 13.847, beats all three baselines at 22/22 horizons. Auxiliary targets: precipitation test MAE 0.306 (RMSE 0.834, bias −0.291), shortwave_radiation 37.938 (RMSE 73.879, bias +2.797). Compared with `gru_baseline` 3-seed mean 13.398 ± 0.073 this is within noise; seeds 1–2 were not run, so treat the multi-task result as provisional.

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
