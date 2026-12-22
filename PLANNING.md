# PLANNING.md

## 1. Goal
Build a reproducible pipeline that forecasts **cloud cover** at a point location from Open-Meteo historical data, starting with hourly horizons (1–72 h), comparing classical baselines, gradient boosting, and deep sequence models.

Success = a model that **beats persistence and climatology by a meaningful margin** on a chronological hold-out set, at the horizons we care about (see §7).

## 2. What we learned from the sample CSV
(See `DATA_SPEC.md` for details.)
- Site: whatever lat/lon/elevation/tz the site config says (site facts live only in `configs/sites/<site_id>.yaml`; one example config ships with the repo). The sample is from an equatorial location, so cloud cover is dominated by a strong diurnal cycle and convective/monsoon variability.
- Period: 2026-11-18 00:00 → 23:00 hourly (48 hourly rows, i.e. 2 days) plus a few trailing date-only daily rows.
- 505 columns = `time` + 7 sources × ~72 variables: `archive_best_match`, `ecmwf_ifs`, `ecmwf_ifs_analysis_long_window`, `era5_seamless`, `era5`, `era5_land`, `era5_ensemble`. About 45 columns are entirely empty and many `*_spread_*` columns are sparse.
- Cloud targets available: `cloud_cover`, `cloud_cover_low`, `cloud_cover_mid`, `cloud_cover_high` (%).
- **Important:** all of this is model/reanalysis output, **not station or satellite observations**. We are learning to forecast a *modelled* cloud field.

## 3. Problem formulation
| Item | Default |
|---|---|
| Task | Multi-horizon regression of cloud cover (%), plus optional classification into cloud classes |
| Targets | `cloud_cover` (primary); `cloud_cover_low/mid/high` (secondary, multi-output) |
| Issue times | Every hour (rolling origin) |
| Horizons | +1 … +24 h first, extend to +72 h |
| Input window | Last 24–168 h of weather variables from a single source |
| Output | Point forecast + uncertainty (quantiles 10/50/90) in phase 3 |
| Location | **One model per location.** Each model is trained only on that site's data; a new place = download that place's data and retrain with the same code |

### DECISIONs needing your input (defaults in bold)
1. **Forecast type:** (a) *Autoregressive from past observations only* — uses history up to `t0` to predict `t0+h` (simple, fully supported by this data) vs (b) *Post-processing of NWP forecasts* — needs archived forecasts per lead time (Open-Meteo Historical Forecast / Previous Runs APIs). **Start with (a)**, evaluate (b) later.
2. **Primary data source for the long history:** **`era5`** (consistent, long record) vs `archive_best_match` (blend of models; changes over time → non-stationary).
3. **Horizon & resolution:** **hourly, 1–24 h default; 7-day (1–168 h) for the Streamlit GUI selected 2026-12-21 (T8.6).** The human chose to train/export a dedicated 1–168 h model (option a: `configs/tcn_7day.yaml`, `horizons_h: "1..168"`), not a recursive roll-forward. This changes the derived split purge gap to `max horizon + max lag = 168 + 168 = 336 h` for those runs only; the human-run 7-day train/evaluate/export completed on 2026-12-21 (TCN `20261221T011007Z_106fd7b`). Additional 7-day configs: DLinear, LSTM, GRU and LightGBM (`configs/*_7day.yaml`).
4. **Target definition:** raw % vs oktas/classes. **Raw %, with class metrics derived.**
5. ~~Locations~~ **Resolved: one trained model per location.** The first site is whichever `configs/sites/<site_id>.yaml` you train; site facts come only from that file. No shared multi-site model; other places are handled by retraining on their own data (see §6b).
6. ~~Hardware / OS~~ **Resolved: CPU always works; AMD GPU (ROCm, Linux) optional for PyTorch models. Training and inference must run on any OS (Linux, Windows, macOS).** Developer machine is Linux.
7. ~~Deliverable~~ **Resolved (2026-12-21): CLI plus a local Streamlit inference GUI.** `train`, `evaluate`, `export`, `promote`, `list-models` and `predict` remain the core CLI; TASKS.md T8.5 adds an optional local browser GUI for human-run inference (site/model selection without `promote`, newest data refresh, site-timezone tables/graphs), implemented as `src/cloudcast/gui.py` + `gui_app.py` with the optional `.[gui]` extra. No FastAPI/hosted service or scheduled job is added (T8.4). T8.6 7-day support is decided (option a: train a 1–168 h model), implemented at the config/split/compare/GUI-warning level, and human-checked with a trained/exported 1–168 h TCN (`20261221T011007Z_106fd7b`) and a 168-row `predict` run.

## 4. Data plan
1. Parse the sample CSV into a clean tidy table (one source, hourly, UTC) → proves the schema handling.
2. Write a downloader for Open-Meteo (Historical Weather API) for the chosen source and variables, chunked by year, cached as parquet. Respect rate limits and verify current API limits/docs before bulk download.
3. Validate: hourly continuity, ranges, missingness, duplicate timestamps, and DST behaviour of the site timezone (check with `zoneinfo`; some zones have none).
4. Store in `data/<site_id>/interim/<source>_hourly.parquet` (plus a JSON quality report).

Expected full-history size: ~86 years × 8,760 h ≈ 750k rows per site for ERA5 — small. Training is cheap; the bottleneck is experimentation discipline, not compute.

## 5. Features (all causal)
- **Target history:** lags (1,2,3,6,12,24,48,72,168 h), rolling mean/std/min/max (3,6,12,24 h) of cloud cover and layers.
- **Thermo/humidity:** temperature, dew point, relative humidity, dew-point depression, vapour pressure deficit, total column water vapour (if present), pressure tendency (3,6 h).
- **Dynamics:** wind speed/direction (as u,v components), gusts, boundary-layer height.
- **Calendar:** sin/cos of local hour, day-of-year, month.
- **Astronomical (deterministic, safe at any lead time):** solar zenith/elevation, `terrestrial_radiation`, `is_day`.
- **Slow climate drivers (optional):** ENSO/MJO indices, if we add external data.
- **Excluded as target-time inputs:** `sunshine_duration`, `shortwave/direct/diffuse_radiation`, `weather_code`, precipitation at the target time (they leak cloud information). They may appear only as *lagged* history (<= t0).

## 6. Modelling roadmap (CPU default, optional AMD GPU)
| Stage | Models | Purpose |
|---|---|---|
| 0 | Persistence, climatology (hour×month), diurnal-persistence | Floor to beat |
| 1 | Ridge / ElasticNet on lag features (scikit-learn) | Linear reference |
| 2 | **LightGBM**, direct multi-horizon (horizon as a feature, or one model per horizon) | Main model; fast on CPU |
| 3 | Small **GRU** (1–2 layers, 64–128 units) and **TCN**, PyTorch CPU build | Sequence deep learning |
| 4 | Small Transformer or DLinear (trend/seasonal decomposition + linear projection; optional, kept small) | Long-context comparison |
| 5 | Probabilistic outputs: LightGBM quantile objective; NN with pinball loss | Uncertainty |

Hardware notes: `device: auto|cpu|gpu` in config (ROCm PyTorch exposes AMD GPUs through the `torch.cuda` API). LightGBM stays on CPU. PyTorch models use the AMD GPU if ROCm is installed and supports the card, else CPU. Input windows <= 168 h, models under ~1M parameters, early stopping. Expected cost: LightGBM in minutes; GRU/TCN tens of minutes on CPU, faster on GPU. Large TFT/foundation models are out of scope.

## 6a. OS & hardware portability
| Concern | Decision |
|---|---|
| AMD GPU | PyTorch **ROCm** build, Linux only for practical purposes. Check the ROCm support matrix for your exact card; unsupported card → CPU fallback |
| Windows / macOS | CPU PyTorch build is the guaranteed path (Apple Silicon may optionally use `mps`). AMD GPU support outside Linux is limited/experimental, so never rely on it |
| Device selection | `device: auto` = GPU if available else CPU; `cpu` forces CPU. Chosen device is logged in every run |
| Cross-OS training | Pure-Python deps, `pathlib`, no bash-only tooling. Entry point is a Python CLI (`python -m cloudcast ...`); a Makefile is optional convenience only |
| Cross-OS inference | Export neural nets to **ONNX** and run with `onnxruntime` (CPU). LightGBM uses its native model file. Inference must not require PyTorch |
| Data/model files | Parquet + YAML/JSON + ONNX/LightGBM files: all portable. Models trained on Linux must load on Windows/macOS |
| CI | Tests on Ubuntu, Windows, macOS (CPU only) |

## 6b. One location per model
- Each site has `configs/sites/<site_id>.yaml` (lat, lon, elevation, timezone, source, date range). **No coordinates or timezones are hard-coded.** The current site is just the first config.
- Data, experiments and models are namespaced by `site_id`: `data/<site_id>/`, `experiments/<site_id>/`, `models/<site_id>/<version>/`.
- **Model bundle** = weights (or ONNX / LightGBM file), normalization stats, feature list and order, horizons, target definition, training date range, library versions, site metadata.
- Inference **refuses to run** if the input data's lat/lon does not match the bundle's site (small tolerance), preventing use on the wrong place.
- **New-place workflow:** copy a site config → set lat/lon/tz → `download` → `train` → `evaluate` → `export`. Same code, no edits.

## 6c. Saving weights & inference without retraining
Training is a one-off step per site; inference only **loads** saved weights.

| Item | Decision |
|---|---|
| Location of weights | `models/<site_id>/<version>/`, one folder per trained version; each place has its own folder and its own weights, never shared |
| Version id | UTC timestamp + short git hash, e.g. `20261204T101500Z_a1b2c3d` |
| `latest` pointer | `models/<site_id>/latest.json` (plain file naming the active version; no symlinks, because Windows handles them poorly) |
| Bundle contents | `bundle.json` (site metadata, target, horizons, feature list/order, training date range, library versions, git hash, SHA-256 of each file), `scaler.json`, `config.yaml`, `metrics.json`, plus the model files below |
| LightGBM | native model files (`lgbm_*.txt`) |
| Neural networks | `weights.safetensors` (safe, portable, no pickle) for retraining/fine-tuning, and `model.onnx` for inference |
| Training checkpoints | `experiments/<site_id>/<run_id>/checkpoints/best` and `last` (weights + optimizer + epoch + RNG state) so interrupted training can **resume** |
| GPU → CPU | Weights are saved device-independent; loading always uses `map_location="cpu"` first, so a model trained on the AMD GPU loads on any CPU-only OS |
| Integrity | On load, verify SHA-256 and site match; fail with a clear message if missing or corrupt |
| When to retrain | **Manual only (resolved 2026-12-21):** the human runs `train` on demand; no scheduler or drift alert. `predict` **never** trains. If no model exists for the site, it stops and tells the user to run `train` |
| Promotion | A new version becomes active only after `promote` (default: only if it beats the current one on the validation metric) |
| Git | Weights are **not** committed to normal git (`.gitignore`); share via Git LFS, release assets or a shared folder. Bundles are small (single site) |

Loss notes: MAE/Huber for point forecasts; pinball loss for quantiles; consider BCE-style loss on `y/100` with sigmoid output to respect bounds.

## 7. Evaluation (summary — see `EVALUATION.md`)
Chronological split (train / validation / test) with a purge gap; walk-forward CV for model selection. Metrics per horizon: MAE, RMSE, bias, skill vs persistence and vs climatology; class accuracy / Brier score for clear/partly/overcast; calibration for quantiles. Slice by hour-of-day, month, wet vs dry season.

## 8. Risks & mitigations
| Risk | Mitigation |
|---|---|
| Learning a reanalysis cloud scheme, not real cloud | Be explicit in reports; later validate against satellite (e.g. Himawari) or station data |
| Leakage via same-time radiation/sunshine variables | Feature allow-list in config; leakage unit tests |
| Non-stationarity from model upgrades (best_match) | Use ERA5 for training; check by-year error drift |
| Cloud cover is hard to predict beyond ~12–24 h in the tropics | Report skill by horizon; set expectations honestly |
| Overfitting to 2-day sample | Sample is schema-only; no accuracy claims |
| API rate limits / large downloads | Chunk by year, cache, retry with backoff |

## 9. Milestones
- **M0** Repo skeleton + sample CSV parser + tests
- **M1** Full-history download for one site + EDA report
- **M2** Baselines + evaluation harness
- **M3** LightGBM multi-horizon beating baselines
- **M4** Deep sequence models + comparison table — **done 2026-12-17**: GRU/LSTM/TCN/Transformer at 3 seeds each; TCN, Transformer and GRU tied within seed noise, LSTM last; see `TASKS.md` Phase 5.
- **M5** Probabilistic forecasts + calibration
- **M6** Packaging (CLI/API), docs, final report

## 10. Open questions log
Add new questions here with date and who answered.
- [ ] See DECISIONs in §3.
- [ ] 2026-12-10: which training date range to use for the first site? **Resolved 2026-12-10 (human): earliest available → latest available, not "today".** Site config now 1940-01-01 → 2026-12-05 (last ~5 days excluded because the archive API fills them late and may return NaN).
- [x] 2026-12-10: a stray root-level site YAML did not match the example site config under `configs/sites/`. Is it a second site to keep, or a stale copy? **Resolved 2026-12-10 (human: "remove everything duplicate or unused"): stale copy, deleted.** A new second site starts from the example site config under `configs/sites/` (see the `new-site` skill).
- [x] 2026-12-10: the sample CSV was missing from the checkout; found in `~/Downloads` and copied to the read-only path in `data/raw/` (T0.2 done).
- [x] 2026-12-11: hour-of-day features when a site's historic zone offset differs from its current one (some zones changed offset in the past; the downloader's `time_local` reflects the historic offset): use the historic offset (zoneinfo per timestamp) or one fixed offset from the site config? Affects T4.1; decide before building calendar features.
  - Note 2026-12-12: T2.5/T2.6 use `zoneinfo` historic offsets for display and calendar-year summaries. This puts the first ERA5 row of the example site on local 1939-12-31 (+07:20 before 1941), i.e. one boundary row in the previous local year; all modelling still uses UTC.
  - **Resolved 2026-12-14 (human): use one fixed UTC offset taken from the site config.** `features/calendar.py` converts `time_utc + fixed_offset` for hour/day-of-year/month; historic zoneinfo offsets stay in display/summary code only. Rationale: the calendar feature of a lead-time forecast should be a deterministic function of the timestamp, and a fixed offset keeps it consistent across the whole history. Solar geometry uses longitude directly, so it is unaffected.
- [x] 2026-12-15: Phase 5 evaluation — should the sequence models be optimized and reported for MAE only (L1, as Phase 4), or also checked for bias / RMSE? Phase 4 showed L1 median forecasts run ~+6 pp high on the U-shaped cloud-cover target while L2 is near-unbiased but ~1 pp worse in MAE, and post-hoc bias calibration lost 1.58 pp MAE. Decide before the T5.6 comparison table.
  - **Resolved 2026-12-16 (human): report MAE + RMSE + bias in the same record shape as Phase 4; no separate unbiased variant required.** Sequence models default to L1 loss (configurable `l1`/`huber`/`mse`), and the multi-model comparison reports all three metrics plus skill scores against the same baselines.
- [x] 2026-12-21: T8.6 7-day forecast horizon for the GUI — option (a) train/export a 1–168 h model, or (b) documented roll-forward from a 24 h model? **Resolved 2026-12-21 (human): train a 1–168 h model (option a).** Implemented a per-model `horizons_h` override (`"1..168"`), `configs/tcn_7day.yaml`, long-horizon evaluation that limits `diurnal_persistence` to h <= 24, matching-baseline recomputation in `compare`/`compare-models` (without overwriting the shared baseline report), and a GUI warning for bundles with horizons < 168 h. The 1–168 h purge gap is 336 h; human-run training/evaluation/export completed on 2026-12-21 (TCN `20261221T011007Z_106fd7b`: val MAE 12.720, test MAE 15.915) and the exported bundle served a 168-row `predict`. Existing 1–24 h bundles are not extrapolated to 7 days.
- [x] 2026-12-21: T8.5 local Streamlit GUI — optional `.[gui]` extra, all exported versions selectable without `promote`, newest-tail data refresh with immutable raw files and climate snapshot refresh when the bundle uses climate, site-timezone display and per-local-day tables/graphs. Code and stub/default tests are implemented; Phase 8 (including T8.5) was closed at the user's instruction on 2026-12-21.
