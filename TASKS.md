# TASKS.md

> Agents write code, configs and tests only. **Training, evaluation on real data, export and inference are run by the human** (AGENTS.md rule 11). Tasks below that say "train", "run" or "compare" mean: implement it, then hand the human the exact command and wait for the reported results. Tests that really train/predict are marked `needs_run` and are excluded from the default `pytest` run.

Legend: `[ ]` todo · `[~]` in progress · `[x]` done · **(H)** needs human decision. Update after every task.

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
- [ ] T4.1 Calendar + solar features (`pvlib` or own solar position)
- [ ] T4.2 Lag/rolling features with strict causality
- [ ] T4.3 Direct multi-horizon dataset builder (rows = issue time × horizon)
- [ ] T4.4 Ridge baseline
- [ ] T4.5 LightGBM (hyper-parameter search on validation only) — implement + config; **human runs the training/search**
- [ ] T4.6 Feature importance / SHAP; ablations (drop humidity, drop pressure, etc.)
- [ ] T4.6a Save/load LightGBM models in native format with scaler + feature list; test that a reloaded model gives identical predictions
- [ ] T4.7 Experiment log entry + comparison table vs baselines

## Phase 5 — Deep learning (M4)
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
