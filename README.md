<p align="center">
  <img src="banner.webp" alt="cloudcast banner: Open-Meteo history flows through cleaning, feature engineering, model training, packaging, and prediction to a site-local forecast viewer" width="100%" />
</p>

<h1 align="center">cloudcast</h1>

<p align="center">
  Point-location cloud-cover forecasting from Open-Meteo hourly history, with leakage-safe features, chronological evaluation, portable model bundles, and a local Streamlit forecast viewer.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat&amp;logo=python&amp;logoColor=white" alt="Python 3.11 or newer" />
  <img src="https://img.shields.io/badge/PyTorch-CPU%20%7C%20ROCm-EE4C2C?style=flat&amp;logo=pytorch&amp;logoColor=white" alt="PyTorch on CPU or ROCm" />
  <img src="https://img.shields.io/badge/LightGBM-4.3%2B-02569B?style=flat" alt="LightGBM 4.3 or newer" />
  <img src="https://img.shields.io/badge/Streamlit-1.65%2B-FF4B4B?style=flat&amp;logo=streamlit&amp;logoColor=white" alt="Streamlit 1.65 or newer" />
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> · <a href="#commands">Commands</a>
</p>

## What cloudcast does

cloudcast trains a separate model for one location and forecasts total, low, mid, and high cloud cover in percent. It covers the whole path from an immutable Open-Meteo download to a portable model bundle and a site-local forecast.

- **One model per location.** Every site fact — latitude, longitude, elevation, timezone, source, and date range — lives only in `configs/sites/<site_id>.yaml`. Models are never trained on several sites or reused for another site.
- **Leakage-safe by construction.** Features use only information available at or before the forecast issue time `t0`; same-timestamp target-adjacent variables are forbidden. Splits are chronological with a derived purge gap, and scalers are fitted on train only.
- **Point, probabilistic, and classification models.** Use Ridge or LightGBM for per-horizon point forecasts, LightGBM quantile regression or a GRU pinball model for 10/50/90 quantiles, and LightGBM multiclass models for clear/partly/mostly/overcast probabilities.
- **Tabular and sequence families.** Train Ridge, LightGBM, GRU, LSTM, causal TCN, a small Transformer, or DLinear (trend/seasonal decomposition + linear projection). Optional multi-task learning adds auxiliary targets such as precipitation and shortwave radiation.
- **Portable packages and torch-free inference.** Export writes a manifest, model card, checksums, native LightGBM/Ridge files, safetensors weights, and an ONNX graph. `predict` verifies the bundle and never trains.
- **Local viewer with 7-day support.** The optional Streamlit app selects any exported version, refreshes the newest data tail, and renders one table and chart per site-local day. Bundles with a 1–168 h head cover a full 7 days; short bundles are never extrapolated.
- **Evidence-first evaluation.** Evaluation compares every run with persistence, climatology, diurnal persistence, and a blended baseline on the same chronological split, with per-horizon metrics and block-bootstrap comparisons.

The core deliverable is a Python CLI plus an optional local browser app. No hosted service, scheduler, or drift monitor is included.

## Quick Start

### Prerequisites

- Python 3.11 or newer.
- `pip` and a normal virtual environment.
- Network access to Open-Meteo for downloads.
- Optional: CPU PyTorch, or a ROCm PyTorch build for sequence models on an AMD GPU.

### Install

From the repository root:

```sh
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev,ml,download]"
python -m cloudcast setup-check
```

`setup-check` prints the OS, Python, package, torch build, ONNX Runtime/LightGBM/scikit-learn versions, the resolved device, and the available site configs. It never trains, predicts, or loads weights.

For sequence models, install the deep-learning and inference extras:

```sh
pip install -e ".[dev,ml,dl,inference,download]"
```

Use the CPU PyTorch wheel (`pip install torch --index-url https://download.pytorch.org/whl/cpu`) or the ROCm wheel that matches your installed ROCm version. CPU is the default on Linux, Windows, and macOS.

### First forecast

The repository ships one example site config under `configs/sites/`. Use its file stem as `<site_id>`:

```sh
python -m cloudcast download --site <site_id>
python -m cloudcast clean --site <site_id>
python -m cloudcast features --site <site_id>
python -m cloudcast train --site <site_id> --config configs/lgbm_baseline.yaml --device auto
python -m cloudcast evaluate --site <site_id> --run <run_id>
python -m cloudcast export --site <site_id> --run <run_id>
python -m cloudcast predict --site <site_id> --model models/<site_id>/<run_id>
```

`train` prints the run directory and its `run_id`; that id is also the exported version id. The first run writes:

| Output | Location |
|---|---|
| Raw downloads | `data/<site_id>/raw/api/` |
| Cleaned hourly parquet | `data/<site_id>/interim/` |
| Model-ready features | `data/<site_id>/processed/features_<source>.parquet` |
| Run record | `experiments/<site_id>/<run_id>/` |
| Exported bundle | `models/<site_id>/<run_id>/` |
| Forecast files | `forecasts/<site_id>/<run_id>/forecast.csv`, `.json`, `.md` |

Raw data, interim data, features, model weights, and forecasts are git-ignored. The tracked experiment record contains the config, git hash, metrics, and notes; `evaluate --run` adds the baseline comparison.

Training, evaluation, export, promotion, prediction, and the GUI are operator-run in this repository. Automated agents write code, configs, and tests, then hand the commands to a human.

### Optional extras

| Extra | Adds | Use |
|---|---|---|
| `.[ml]` | scikit-learn, LightGBM | Tabular models and baselines |
| `.[dl]` | PyTorch, safetensors | Sequence-model training |
| `.[inference]` | ONNX, ONNX Runtime, ONNX Script, safetensors | Sequence export and torch-free prediction |
| `.[gui]` | Streamlit | Local forecast viewer |
| `.[download]` | Open-Meteo client, request cache, retries | Downloader |
| `.[explain]` | SHAP | Optional feature explanations |
| `.[dev]` | pytest, ruff, matplotlib | Tests, linting, calibration plots |

## How the pipeline works

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontSize': '14px'}}}%%
flowchart TD
    A[Site config<br/>configs/sites/&lt;site_id&gt;.yaml] --> B[Download and clean<br/>Open-Meteo history to hourly parquet]
    B --> C[Build features<br/>calendar, solar, lags, windows]
    C --> D[Train and evaluate<br/>tabular and sequence models]
    D --> E[Export and promote<br/>models/&lt;site_id&gt;/&lt;version&gt;]
    E --> F[Predict<br/>forecast.csv, forecast.json, forecast.md]
    F --> G[Streamlit viewer<br/>site-local daily tables and charts]

    classDef config fill:#8B5CF6,stroke:#7C3AED,color:#fff,stroke-width:2px
    classDef process fill:#10B981,stroke:#059669,color:#fff,stroke-width:2px
    classDef output fill:#3B82F6,stroke:#2563EB,color:#fff,stroke-width:2px
    class A config
    class B,C,D process
    class E,F,G output
```

1. **Download and clean.** Raw Open-Meteo responses are stored under date-tagged filenames and never overwritten. Cleaning converts local wall time to UTC, reindexes to continuous hourly rows, records gaps, and writes an interim parquet plus a quality report.
2. **Build features.** Calendar, solar geometry, causal lags, trailing rolling statistics, and optional climate features are assembled into one model-ready table per site and source.
3. **Train and evaluate.** The trainer builds a direct multi-horizon dataset, splits it chronologically with a purge gap, fits train-only scalers, and records metrics for every target and horizon.
4. **Export and promote.** Export packages the run into a versioned directory with checksums. Promotion updates `latest.json` only when the new version improves the primary validation metric, unless `--force` is used.
5. **Predict.** Prediction loads the active or explicitly named bundle, verifies site identity and checksums, reconstructs the bundle's exact features, and writes UTC forecast files.
6. **View.** The Streamlit app displays the same forecast in the site's configured timezone, grouped by local calendar day.

## Data and leakage rules

### One source per training table

The default long-history source is `era5`. The site config selects the source; do not mix columns from different sources in one training table. `DATA_SPEC.md` documents the supported source suffixes and their caveats.

All timestamps are stored in UTC internally. The site timezone is used only for display and local-time features such as hour of day. `time_local` is dropped from the interim table because historical zone offsets can change.

Raw data is immutable. Cleaning and feature building write only to `data/<site_id>/interim/` and `data/<site_id>/processed/`. A new download range gets a new date-tagged raw file; existing files are skipped.

### Leakage policy

At the target time `t0 + h`, only deterministically known variables are allowed:

- Calendar features.
- Solar geometry.
- `terrestrial_radiation`.
- `is_day`.

Everything else is available only at or before the issue time `t0`. The following are forbidden at the target time:

- Cloud layers.
- `sunshine_duration`.
- `shortwave_radiation`, `direct_radiation`, `diffuse_radiation`, `direct_normal_irradiance`, and `global_tilted_irradiance`.
- `weather_code`.
- `precipitation`.
- Any `*_spread_*` ensemble column.

Causal lags and trailing rolling windows end at `t0`. Scalers and encoders are fitted on the training split only.

### Splits and evaluation

Splits are chronological, never shuffled. The purge gap is derived as `max(horizons_h) + max(lags_h)`:

- Default 1–24 h horizons and a 168 h maximum lag: **192 h**.
- 7-day 1–168 h horizons and a 168 h maximum lag: **336 h**.

A model config may override `horizons_h` for one run. The test split is touched once per model family.

Every model is compared with:

- **Persistence:** `y(t0 + h) = y(t0)`.
- **Climatology:** train mean by local hour and month.
- **Diurnal persistence:** `y(t0 + h) = y(t0 + h - 24)`.
- **Blend:** the best baseline per horizon.

Reported metrics include MAE, RMSE, and bias per horizon; skill scores versus persistence and climatology; slices by local hour, month, cloud regime, and year; and paired 7-day block-bootstrap confidence intervals for model differences. Probabilistic runs add pinball loss, approximate CRPS, interval coverage, and reliability; classification runs add accuracy, macro-F1, Brier score, log loss, ECE, confusion matrices, and reliability curves.

### Sample data

`data/raw/openmeteo_sample.csv` is a read-only two-day Open-Meteo export used to develop the schema and parser. It is not representative of a training period; never report accuracy from it.

## Models and forecasts

| Family | Configs | Output |
|---|---|---|
| Ridge reference | `configs/ridge_baseline.yaml` | Per-horizon point forecast |
| LightGBM point | `configs/lgbm_baseline.yaml`, `lgbm_l2.yaml`, `lgbm_all_targets.yaml`, `lgbm_search.yaml`, `lgbm_search_long.yaml`, `lgbm_calibrated.yaml` | Per-horizon point forecast; optional per-horizon validation bias calibration |
| LightGBM quantile | `configs/lgbm_quantile.yaml` | `y_q10`, `y_q50`, `y_q90`; q50 is also `y_pred` |
| LightGBM classification | `configs/lgbm_classification.yaml` | `y_prob_<label>`, `y_class_pred`, calibrated class probabilities |
| GRU, LSTM, TCN, Transformer | `configs/gru_baseline.yaml`, `lstm_baseline.yaml`, `tcn_baseline.yaml`, `transformer_baseline.yaml`, `gru_unbounded.yaml` | Multi-horizon sequence forecast |
| DLinear | `model: dlinear` in a sequence config | Trend/seasonal moving-average decomposition projected linearly to all horizons |
| GRU quantile | `configs/gru_quantile.yaml` | Quantile sequence forecast with pinball loss |
| GRU multi-task | `configs/gru_multitask.yaml` | Primary cloud target plus auxiliary targets |
| LightGBM with NWP | `configs/lgbm_nwp.yaml` | Point forecast with Previous Runs NWP features |
| TCN 7-day | `configs/tcn_7day.yaml` | Direct 1–168 h forecast |
| DLinear 7-day | `configs/dlinear_7day.yaml` | Direct 1–168 h forecast from a 168 h trend/seasonal window |
| LSTM / GRU 7-day | `configs/lstm_7day.yaml`, `configs/gru_7day.yaml` | Direct 1–168 h sequence forecast |
| LightGBM 7-day | `configs/lgbm_7day.yaml` | Direct 1–168 h per-horizon tabular forecast (168 models) |

The four targets are `cloud_cover`, `cloud_cover_low`, `cloud_cover_mid`, and `cloud_cover_high`, all in percent and clipped to `[0, 100]`.

### Feature groups

`configs/features.yaml` defines the targets, horizons, lags, rolling windows, rolling statistics, exogenous lags, and feature groups. A model config can override `feature_groups` for one run, and `ablate` drops one group at a time on validation only.

| Group | Contents |
|---|---|
| `cloud_history` | Lagged cloud layers and trailing cloud statistics |
| `thermo` | Temperature, humidity, dew point, apparent temperature, wet-bulb temperature, vapour-pressure deficit |
| `pressure` | Mean-sea-level and surface pressure |
| `wind` | Speed, direction encoded as u/v, and gusts |
| `moisture` | Integrated water vapour, boundary-layer height, evapotranspiration |
| `precip` | Precipitation and rain |
| `radiation` | Lagged radiation and sunshine variables |
| `calendar` | Hour, day of year, month, and cyclic encodings |
| `solar` | Solar zenith/elevation, cosine zenith, day flag, terrestrial radiation |
| `climate` | ENSO/ONI and MJO features, merged causally by release time |

### Probabilistic and classification outputs

Quantile runs add `y_q<level>` columns and a `probabilistic` block per target and split in `metrics.json`. Classification runs add `y_prob_<label>` and `y_class_pred`, plus accuracy, macro-F1, Brier score, log loss, ECE, a confusion matrix, and reliability curves. Calibration plots are written lazily with headless matplotlib under `experiments/<site_id>/<run_id>/plots/`; a missing matplotlib records a warning instead of failing the run.

## Commands

All commands are run from the repository root. Use `python -m cloudcast` or the installed `cloudcast` entry point.

### Environment and data

```sh
python -m cloudcast setup-check
python -m cloudcast download --site <site_id> [--start-date YYYY-MM-DD] [--end-date YYYY-MM-DD] [--chunk-days N] [--no-cache] [--dry-run]
python -m cloudcast clean --site <site_id>
python -m cloudcast quality --site <site_id>
python -m cloudcast download-climate --site <site_id> [--source oni --source mjo]
python -m cloudcast build-climate --site <site_id>
python -m cloudcast download-nwp --site <site_id> [--start-date YYYY-MM-DD] [--end-date YYYY-MM-DD] [--chunk-days N] [--dry-run]
python -m cloudcast clean-nwp --site <site_id>
python -m cloudcast features --site <site_id>
```

`download` skips existing raw files and prints a warning when the requested end date is within the archive's late-fill window. `quality` writes a by-year Markdown/JSON report next to the interim parquet.

### Training and ablation

```sh
python -m cloudcast train --site <site_id> --config <config.yaml> --device auto [--seed N] [--resume <run_id>]
python -m cloudcast ablate --site <site_id> --config <config.yaml> [--groups group1,group2]
```

`--seed` and `--resume` apply to sequence models. Tabular seeds are set in the model config. `ablate` evaluates feature-group ablations on the validation split only.

### Evaluation and comparison

```sh
python -m cloudcast evaluate --site <site_id>
python -m cloudcast evaluate --site <site_id> --run <run_id>
python -m cloudcast compare-models --site <site_id> [--days 1|7] [--run <run_id> ...] [--runs id1,id2] [--baseline-run <run_id>] [--out-dir <dir>]
python -m cloudcast compare-runs --site <site_id> --run-a <run_id> --run-b <run_id> [--split test] [--target cloud_cover] [--horizon-min 3] [--block-days 7] [--resamples 1000] [--seed 0] [--alpha 0.05] [--out-dir <dir>]
python -m cloudcast validate-observations --site <site_id> --run <run_id> [--source station] [--target cloud_cover]
python -m cloudcast benchmark --site <site_id> --config configs/gru_baseline.yaml --device auto [--steps 5] [--batch-size N]
```

`evaluate` without `--run` builds the shared baseline report at the default horizons. With `--run` it compares that run against matching baselines. `compare-models` aggregates seeds and models; all selected runs must share the same data snapshot, split, source and horizon policy, so on a site with mixed 1–24 h and 1–168 h runs (or runs trained before a data refresh) select a compatible subset with `--run`/`--runs`. `--days 1` or `--days 7` does that automatically: it picks every run with a 24 h or 168 h maximum horizon on the newest data snapshot. `compare-runs` performs a paired 7-day block bootstrap of the MAE difference.

### Packaging and inference

```sh
python -m cloudcast export --site <site_id> --run <run_id>
python -m cloudcast promote --site <site_id> --version <version> [--force]
python -m cloudcast list-models --site <site_id>
python -m cloudcast predict --site <site_id> [--model <version|path>] [--refresh] [--issue-time <ISO-8601 UTC>] [--out-dir <dir>]
```

`export` writes to `models/<site_id>/<run_id>/` and does not change `latest.json`. `promote` points `latest.json` at a version only when its primary validation MAE is lower than the active version's, unless `--force` is passed. `predict` loads the active version by default, verifies the bundle, and writes `forecast.csv`, `forecast.json`, and `forecast.md`.

### Local GUI and development checks

```sh
pip install -e ".[gui]"
python -m streamlit run src/cloudcast/gui_app.py

pytest
pytest -m needs_run
ruff check . && ruff format --check .
```

The default `pytest` run excludes `needs_run` tests. Those tests perform real ONNX export and runtime checks, torch-free bundle loads, native LightGBM inference, and cross-OS package integrity; run them only as a human or in CI.

## Configuration

| File | Purpose |
|---|---|
| `configs/sites/<site_id>.yaml` | The only place for site facts: coordinates, elevation, timezone, source, dates, variable presets, layout, cache, and retries |
| `configs/data.yaml` | Default training source, hourly/daily presets, and per-site data paths |
| `configs/variables.yaml` | Open-Meteo variable presets: `ml_core`, `cloud_only`, `full_hourly`, `cloud_daily`, `full_daily` |
| `configs/features.yaml` | Targets, horizons, lags, rolling windows, rolling stats, exogenous lags, and feature groups |
| `configs/train.yaml` | Seed, requested device, validation/test years, and PyTorch CPU thread count |
| `configs/nwp.yaml` | Previous Runs NWP API, model, variables, leads, dates, chunking, and retry settings |
| `configs/climate.yaml` | ENSO/ONI and MJO source URLs, conservative release lags, optional maximum age, and paths |
| `configs/observations.yaml` | Station/satellite observation paths, columns, units, distance filter, and time tolerance |
| `configs/ridge_baseline.yaml` | Ridge reference model settings |
| `configs/lgbm_*.yaml` | LightGBM point, L2, all-target, search, calibrated, quantile, classification, and NWP runs |
| `configs/gru_*.yaml`, `lstm_baseline.yaml`, `tcn_baseline.yaml`, `transformer_baseline.yaml` | Sequence-model settings |
| `configs/tcn_7day.yaml` | TCN with `horizons_h: "1..168"` and a derived 336 h purge gap |
| `configs/dlinear_7day.yaml` | DLinear with a 168 h input window, `horizons_h: "1..168"`, and a derived 336 h purge gap |
| `configs/lstm_7day.yaml`, `configs/gru_7day.yaml` | LSTM / GRU with a 48 h input window, `horizons_h: "1..168"`, and a derived 336 h purge gap |
| `configs/lgbm_7day.yaml` | LightGBM per-horizon models with `horizons_h: "1..168"` and a derived 336 h purge gap |

### Site config fields

| Field | Meaning |
|---|---|
| `site_id` | Stable id; also the namespace under `data/`, `experiments/`, and `models/` |
| `latitude`, `longitude`, `elevation_m` | Site coordinates and elevation |
| `timezone` | IANA name, or `auto` to derive a fixed offset from longitude |
| `start_date`, `end_date` | Download and training window |
| `models` | Open-Meteo source list; one source is used per training table |
| `hourly`, `daily` | Variable preset names, comma strings, or YAML lists |
| `layout` | `per_model`, `long`, or `wide` |
| `drop_empty_columns` | Drop columns that are entirely empty |
| `output_dir` | Raw download directory pattern |
| `chunk_days`, `sleep_seconds` | Request chunking and pause between requests |
| `cache`, `retries`, `backoff_factor` | Download cache and retry policy |

### Adding another site

1. Copy the example config under `configs/sites/` to `configs/sites/<new_site_id>.yaml` and set only that site's facts.
2. Run `download`, `clean`, and `features` for the new id.
3. Train, evaluate, export, and promote a separate model for the new id.
4. Never reuse another site's model or combine sites in one training table.

## Packaging and inference

`export --site <site_id> --run <run_id>` turns a finished run into a portable package:

- **Top level:** `bundle.json` with site metadata, targets, horizons, training range, model details, library versions, and a SHA-256 for every file; `model_card.md`; `config.yaml`; `metrics.json`.
- **Tabular runs:** one native sub-bundle per target and horizon, for example `cloud_cover/h_01/`, with `bundle.json`, `scaler.json`, and the LightGBM native text file or Ridge JSON. No pickle.
- **Sequence runs:** `sequence/weights.safetensors`, `sequence/scaler.json`, `sequence/bundle.json`, `sequence/model.onnx`, and (for newly trained bundles) `sequence/target_scaler.json` with the train-only target-time feature scaler. The ONNX graph is parity-checked against PyTorch at export; legacy bundles without `target_scaler.json` keep raw target features.

Load-time checks verify the bundle's site id and coordinates, recompute every file's SHA-256, and warn when installed library versions differ from the export record. Missing models fail with a clear message telling the operator to train first. Sequence prediction runs through ONNX Runtime on CPU without importing PyTorch; legacy pre-ONNX bundles can still load PyTorch weights as a fallback.

`promote` changes only the plain-file pointer `models/<site_id>/latest.json`. `list-models` reports each version's kind, model, primary validation metric, and active flag, or a clear per-version error for a corrupt manifest.

Trained weights, bundles, checkpoints, and forecasts are git-ignored. Share exported version directories through Git LFS, release assets, or a shared folder; do not commit them to normal git.

## Streamlit forecast viewer

The GUI is an optional local browser app and is operator-run only.

```sh
pip install -e ".[gui]"
python -m streamlit run src/cloudcast/gui_app.py
```

- **Site selector** lists every `configs/sites/*.yaml`.
- **Model selector** lists every exported version under `models/<site_id>/`, including versions that were never promoted. `latest.json` is not changed.
- **Refresh before predicting** calls the existing `run_prediction(..., refresh=True)`. Raw files stay immutable: the newest tail is downloaded under a new date-tagged filename, the interim table is rebuilt, and climate files are written as immutable snapshots when the bundle uses climate features.
- **Issue time and warnings** show the actual issue time, warn when the archive is behind the current time, and display forecast and download warnings.
- **Site timezone** is used for every displayed timestamp, either the configured IANA zone or a fixed longitude offset for `timezone: auto`. Output files remain UTC.
- **Per-day view** groups rows by site-local calendar date and renders one table and one line chart per day. Partial first and last days are labelled, for example `partial day (N/24 h)`. Charts label every hour on the x-axis with a dotted vertical grid line at each hour, matching dotted horizontal grid lines, and an axis tooltip for easier reading.
- **Horizon support** shows the bundle's available horizons. A bundle that cannot cover 168 h gets a clear warning and is never extrapolated.
- **Downloads** offer the forecast CSV, JSON, and Markdown files.

## 7-day forecasts

Seven-day forecasts use a direct 1–168 h model, not recursive roll-forward. The horizon override is available in both training paths through `horizons_h`:

```yaml
horizons_h: "1..168"
```

`configs/tcn_7day.yaml` uses a causal TCN with a 48 h input window and a 168 h output head. `configs/dlinear_7day.yaml` uses DLinear, which decomposes each 168 h input window into a moving-average trend and a seasonal residual (25 h centered window) and projects both components linearly to the 168 horizons through the shared horizon head. `configs/lstm_7day.yaml` and `configs/gru_7day.yaml` use the baseline LSTM/GRU encoder with a 48 h input window and a 168 h output head. `configs/lgbm_7day.yaml` fits one LightGBM model per horizon (168 models for one target) using the same tabular features as the baseline. All 7-day configs have a derived purge gap of `168 + 168 = 336 h`, so their splits and metrics differ from the default 1–24 h runs; compare them only with runs using the same horizon and purge policy.

Long-horizon evaluation keeps the shared `experiments/<site_id>/baselines/metrics.json` at its default 1–24 h horizons. When a run uses another policy, `evaluate --run` and `compare-models` compute matching baselines in memory without overwriting the shared report. `diurnal_persistence` is defined only for horizons up to 24 h, so it appears only on that subset of a long-horizon comparison.

## Evaluation and recorded results

Every run writes a self-contained record under `experiments/<site_id>/<run_id>/`:

```text
config.yaml
git_hash.txt
metrics.json
metrics.md
predictions.parquet
notes.md
plots/                 # optional calibration and reliability plots
comparison.json        # written by `evaluate --run`
comparison.md
```

`metrics.json` contains per-horizon and sliced metrics, feature importance where the model provides it, and optional probabilistic blocks. `comparison.md` records the baseline comparison and skill scores. `predictions.parquet` holds per-row predictions and is git-ignored because it is large.

The consolidated human-run report is `reports/final_report.md`. This README intentionally does not publish a single headline score: runs use different horizons, splits, and targets, so read the matching `metrics.json` and `comparison.md` for the run you care about.

## Repository layout

```text
cloud-forecast/
├─ AGENTS.md                 # working rules and constraints
├─ PLANNING.md               # why and what
├─ DATA_SPEC.md              # data facts, sources, leakage policy
├─ EVALUATION.md             # splits, baselines, metrics
├─ RESULT_SPEC.md            # result-file order
├─ banner.webp               # README banner
├─ configs/
│  ├─ sites/                 # one YAML per location
│  └─ *.yaml                 # data, features, train, model, NWP, climate, observation configs
├─ data/<site_id>/
│  ├─ raw/                   # immutable Open-Meteo downloads
│  ├─ interim/               # cleaned hourly parquet and quality reports
│  └─ processed/             # model-ready feature tables
├─ experiments/<site_id>/    # one folder per run
├─ forecasts/<site_id>/      # local prediction output
├─ models/<site_id>/         # latest.json plus exported versions
├─ notebooks/                # exploratory analysis only
├─ reports/                  # consolidated reports
├─ src/cloudcast/            # package source
├─ tests/                    # default and needs_run tests
└─ .github/workflows/        # CI and package-smoke workflows
```

## Development

- `pytest` runs the default suite and excludes tests marked `needs_run`.
- `pytest -m needs_run` runs the real packaging and inference tests; it is for humans or CI, not for agents.
- `ruff check .` and `ruff format --check .` enforce lint and formatting.
- CI runs lint and the default test suite on Linux, Windows, and macOS with Python 3.11 and 3.14. A separate package-smoke workflow installs CPU PyTorch and runs the `needs_run` packaging and inference tests on all three operating systems.
- CPU is the default everywhere. GPU is optional and selected only through `device: auto | cpu | gpu`; on ROCm builds, AMD GPUs appear through PyTorch's `"cuda"` device name. LightGBM runs on CPU.
- Keep models small. One site means little data, and inference must not import PyTorch for sequence bundles.

## Further reading

| Document | Contents |
|---|---|
| [`AGENTS.md`](AGENTS.md) | Golden rules, coding conventions, and operator boundaries |
| [`PLANNING.md`](PLANNING.md) | Project scope, decisions, and open questions |
| [`DATA_SPEC.md`](DATA_SPEC.md) | Source suffixes, variable roles, cleaning rules, and leakage policy |
| [`EVALUATION.md`](EVALUATION.md) | Chronological splits, baselines, metrics, and acceptance rules |
| [`RESULT_SPEC.md`](RESULT_SPEC.md) | The order in which run results should be read |
| [`reports/final_report.md`](reports/final_report.md) | Consolidated human-run results and plot index |
