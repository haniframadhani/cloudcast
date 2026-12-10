# TASKS.md

> Agents write code, configs and tests only. **Training, evaluation on real data, export and inference are run by the human** (AGENTS.md rule 11). Tasks below that say "train", "run" or "compare" mean: implement it, then hand the human the exact command and wait for the reported results. Tests that really train/predict are marked `needs_run` and are excluded from the default `pytest` run.

Legend: `[ ]` todo · `[~]` in progress · `[x]` done · **(H)** needs human decision. Update after every task.

## Phase 0 — Setup (M0)
- [x] T0.1 Create repo skeleton from `AGENTS.md` §3, `pyproject.toml`, `ruff`, `pytest` config, Typer CLI entry `python -m cloudcast` (no Makefile; CLI has `setup-check` plus registered model commands that stop with exit 2)
- [x] T0.2 Copy sample CSV to `data/raw/open-meteo-0_18N117_45E29m.csv` (read-only) — copied from `~/Downloads/open-meteo-0.18N117.45E29m.csv` (sha256 `817bb94d…0f82`, byte-identical) and `chmod 444`; verified 505 columns, 48 hourly + 3 daily rows, 45 all-NaN columns, metadata 0.17574692 / 117.449295 / 29.0 m / UTC+8 (matches `DATA_SPEC.md` §1)
- [x] T0.3 Config system (`configs/*.yaml`), seeding util, logging util, `get_device()` helper (`auto|cpu|gpu`, ROCm-aware, safe CPU fallback, logs choice) — `src/cloudcast/utils/{config,seeding,logging,device}.py` + tests
- [x] T0.5 **(H)** Record GPU model + ROCm version; check PyTorch ROCm support; write install steps in README — resolved: GPU is AMD Radeon Vega iGPU (Picasso/Raven 2), ROCm not installed, card absent from the ROCm supported-GPU matrix → CPU path, `device: auto` → `cpu`. Machine facts now live only in the git-ignored `LOCAL_ENVIRONMENT.md` (AGENTS.md rule 13); README keeps generic CPU/ROCm install steps
- [x] T0.4 CI: lint + tests on Ubuntu, Windows, macOS (CPU) — `.github/workflows/ci.yml`: ruff job (3.11) + test matrix {ubuntu, windows, macos} × {3.11, 3.14}, CPU only; `tzdata` added for Windows zoneinfo. Inert until the repo is under git
- [x] T0.6 `configs/sites/<site_id>.yaml` schema + loader; first site config from the sample CSV metadata (0.1757, 117.4493, 29 m, Asia/Singapore) — `configs/sites/kalimantan_0.18N_117.45E.yaml`, `load_site()`; dates are the 2-day sample window until T2.1
- [x] T0.7 `setup-check` command (OS, Python, torch build, ROCm/HIP availability, onnxruntime, lightgbm) — also reports resolved device and site configs
- [x] T0.8 Install docs: CPU install for Linux/Windows/macOS; ROCm install notes for Linux AMD GPU — README "Install" + "Hardware of this machine" sections

## Phase 1 — Data parsing & sample EDA (M0)
- [ ] T1.1 `parse_openmeteo_csv.py`: read 3-line metadata header (lat, lon, elevation, utc_offset, tz) + data table
  - Acceptance: returns metadata dict + DataFrame; handles `NaN` strings
- [ ] T1.2 Split hourly rows (`YYYY-MM-DDTHH:MM`) from daily rows (date-only) into separate frames
- [ ] T1.3 Column-name parser: `variable_source (unit)` → tidy long/wide per source; source list: `archive_best_match`, `ecmwf_ifs`, `ecmwf_ifs_analysis_long_window`, `era5_seamless`, `era5`, `era5_land`, `era5_ensemble`
- [ ] T1.4 Drop all-NaN columns; report per-source availability of cloud-cover columns
- [ ] T1.5 Convert time from local (UTC+8) to UTC; assert 48 hourly, monotonic, unique
- [ ] T1.6 Unit tests with a tiny fixture from the sample
- [ ] T1.7 Notebook `01_sample_eda.ipynb`: diurnal cloud pattern, correlation of cloud layers, agreement between sources (era5 vs ifs vs best_match)

## Phase 2 — Full-history data (M1)
- [ ] T2.1 **(H)** Confirm source (`era5` default), variables, start year (first site: 0.1757, 117.4493; later sites reuse the same pipeline)
- [ ] T2.2 Variable allow-list in `configs/data.yaml` (cloud layers, T, RH, dew point, pressure, wind, precip, boundary layer height, water vapour, radiation for lag-only use)
- [~] T2.3 (first version: `download_openmeteo.py` + `configs/variables.yaml` + site config, tested offline; still to wire into `python -m cloudcast download`) `download.py`: Open-Meteo Historical Weather API, hourly, chunked by year, retry/backoff, cache to `data/raw/api/`
  - Verify current API docs/limits before bulk download
- [ ] T2.4 `clean.py`: build continuous hourly UTC index, report gaps, clip ranges, write parquet to `data/interim/`
- [ ] T2.5 Data-quality report (missingness by year, range checks, source changes, cloud-cover distribution)
- [ ] T2.6 Notebook `02_full_eda.ipynb`: seasonality, diurnal cycle by month, autocorrelation (ACF) by lag, U-shaped distribution of cloud %, ENSO/monsoon effects

## Phase 3 — Splits, baselines, harness (M2)
- [ ] T3.1 `split.py`: chronological train/val/test + purge gap; walk-forward folds
  - Default: test = last 2 full years, val = 2 years before, rest = train
- [ ] T3.2 `metrics.py`: MAE, RMSE, bias, skill scores, Brier/accuracy for classes, pinball loss, per-horizon aggregation
- [ ] T3.3 Baselines: persistence, climatology (hour×month), diurnal-persistence (same hour yesterday)
- [ ] T3.4 `evaluate.py`: report per horizon + slices (hour, month, season)
- [ ] T3.5 Leakage tests: assert no feature timestamp > t0; assert forbidden columns not in feature set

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