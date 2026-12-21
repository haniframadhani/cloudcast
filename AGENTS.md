# AGENTS.md — Instructions for AI coding agents

Project: **Cloud-cover forecasting with ML/DL from Open-Meteo historical data**
Read this file first, then `PLANNING.md` (why/what), `TASKS.md` (what to do next), `DATA_SPEC.md` (data facts), `EVALUATION.md` (how we judge models).

## 1. Mission
Predict future cloud cover (total, and low/mid/high layers, in %) for a point location
using hourly historical data downloaded from Open-Meteo. Site facts (lat, lon, elevation,
timezone, dates, source) live **only** in `configs/sites/<site_id>.yaml` — never in docs,
code or tests (rule 8). The repo ships one example site config under `configs/sites/`.
Start small (2-day sample CSV), scale to all available history.

## 2. Golden rules (do not break)
1. **No leakage.** A feature at time `t` may only use information available at or before the forecast issue time `t0`. Same-timestamp target-adjacent variables (e.g. `sunshine_duration`, `shortwave_radiation`, `weather_code`) at the *target* time are forbidden as inputs. See `DATA_SPEC.md` §5.
2. **Never shuffle time series.** Splits are chronological with a gap >= max horizon + max lag. Fit scalers/encoders on train only.
3. **One source per training table.** The sample CSV contains 7 model/reanalysis sources side by side. Do not mix columns from different sources as features unless the experiment explicitly says so.
4. **Always compare to baselines** (persistence, climatology, diurnal-persistence) before claiming a model works. See `EVALUATION.md`.
5. **Reproducibility.** Fixed seeds, config-driven runs, every experiment logged to `experiments/` with config + git hash + metrics.
6. **Raw data is immutable.** Never edit files in `data/raw/`. All cleaning is code in `src/` that writes to `data/interim/` or `data/processed/`.
7. **Store timestamps in UTC internally**; convert to the site's local time (timezone from the site config) only for plotting and local-time features (hour-of-day).
8. **One model = one location.** Never train on several sites or reuse a model for another site. Site facts (lat, lon, elevation, tz, source, dates) come only from `configs/sites/<site_id>.yaml`; no hard-coded coordinates, time zones or paths — **and no specific location in docs, README, skills or tests** (they use `<site_id>`; the repo ships one example config under `configs/sites/`).
9. **OS- and hardware-agnostic.** Code must run on CPU on Linux, Windows and macOS, and on AMD GPU (ROCm) where available. Pick the device only via `utils/device.py::get_device(cfg)`. Use `pathlib`; no bash-only commands, OS-specific paths or NVIDIA assumptions.
10. **Train once, infer many times.** Trained weights are saved per site under `models/<site_id>/<version>/`. `predict` loads the active version and never trains or fine-tunes. Save weights device-independent (load with `map_location="cpu"`), use `safetensors`/ONNX/LightGBM native files, never `torch.load` on untrusted pickles. Verify the bundle's site and SHA-256 on load. Weights are git-ignored.
11. **Agents never run training or inference.** The human runs them. An agent must **not** execute `train`, `predict`, `evaluate` on real data, `export`, or any code that fits a model, loads trained weights, or generates forecasts (e.g. `model.fit`, `lgb.train`, `trainer.fit`, an ONNX/`onnxruntime` session on a real model), whether directly, through a notebook, in the background, or inside a "quick check". Instead the agent:
    - writes and edits the code, configs and tests;
    - ends the task by giving the human the **exact command(s)** to run (with `--site`, `--config`, `--device`) and what output or metrics to paste back;
    - never invents, estimates or "expects" metrics; results come only from what the human reports.

    Still allowed: reading/editing files, linting, type-checking, `--dry-run` options, dataset/schema/feature-shape checks that do not touch a model, and unit tests that use stubs/mocks instead of real training or inference. Tests that really train or predict must carry `@pytest.mark.needs_run`, are **excluded by default** (`addopts = -m "not needs_run"`), and are run only by the human or CI. Data download is not covered by this rule unless the human says otherwise. If a task seems to require running training or inference to proceed, stop and ask the human.
12. **Ask the human** when a decision is marked `DECISION` in `PLANNING.md` and not yet resolved, or when a change would alter the target, split, or metrics.
13. **Machine facts are local, not project facts.** Hardware, OS, GPU/ROCm version, resolved device and installed packages describe one machine, not the project. Record them only in the git-ignored `LOCAL_ENVIRONMENT.md` (create it if missing; never commit it). Never put them in `README.md`, other docs, `configs/`, `src/`, or tests, and never let a default or a test depend on them. Read `LOCAL_ENVIRONMENT.md` only as a hint for the current machine and confirm with `python -m cloudcast setup-check`; never assume it applies to another machine. If a CI runner or a new machine differs, that is expected — record its facts in its own `LOCAL_ENVIRONMENT.md`.
14. **Fetch the data if it does not exist.** Downloaded data is git-ignored so the repo stays slim for sharing, so a fresh checkout has no training data. Before any task that reads real data, check `data/<site_id>/raw/api/`; if it is missing or empty, run `python -m cloudcast download --site <site_id>` (one-off install: `pip install -e ".[download]"`). The downloader skips files that already exist and never overwrites raw data (rule 6). Agents may download data (rule 11 does not cover downloads); if the API is unreachable, stop and tell the human instead of faking data.
15. **Agents never commit; the human commits.** Do not run `git commit`, `git commit --amend`, `git tag`, `git push`, or any history rewrite (`rebase`, `reset --hard`, `filter-branch`). Leave the working tree with your changes and hand the human a short summary plus a suggested commit message. The human reviews the diff and owns every commit, tag and push.

## 3. Repository layout (target)
```
cloud-forecast/
├─ AGENTS.md  PLANNING.md  TASKS.md  DATA_SPEC.md  EVALUATION.md
├─ LOCAL_ENVIRONMENT.md  # git-ignored: facts about THIS machine only (rule 13)
├─ configs/
│  ├─ sites/           # one YAML per location (lat, lon, elevation, tz, source, dates)
│  └─ *.yaml           # data, features, model, train
├─ data/<site_id>/
│  ├─ raw/             # Open-Meteo downloads (immutable) + sample CSV
│  ├─ interim/         # cleaned parquet, one file per source/location
│  └─ processed/       # model-ready windows/tables
├─ notebooks/          # EDA only; no logic that production code depends on
├─ src/cloudcast/
│  ├─ data/            # download.py, parse_openmeteo_csv.py, clean.py, split.py
│  ├─ features/        # calendar.py, solar.py, lags.py, windows.py
│  ├─ models/          # baselines.py, gbm.py, rnn.py, tcn.py, transformer.py
│  ├─ train.py  evaluate.py  predict.py
│  └─ utils/           # config, logging, seeding, metrics
├─ tests/
├─ experiments/<site_id>/   # one folder per run: config.yaml, metrics.json, plots
├─ models/<site_id>/
│  ├─ latest.json      # pointer to the active version
│  └─ <version>/       # bundle: weights.safetensors, model.onnx / lgbm_*.txt, scaler.json, bundle.json, metrics.json
└─ pyproject.toml
```

## 4. Tech stack (defaults; change only via PLANNING.md)
- Python 3.11+, `pandas`, `pyarrow`, `numpy`, `scikit-learn`, `lightgbm`, `pytorch` (**CPU build only**), `pytorch-lightning` (optional), `pyyaml`, `matplotlib`, `pytest`, `ruff`, `onnx` + `onnxruntime` (inference), `safetensors` (weights), `typer` (CLI).
- Data via `requests` + Open-Meteo HTTP API (no key needed for non-commercial use; respect rate limits).

**Hardware & OS rule (CPU everywhere, optional AMD GPU via ROCm on Linux; train and infer on any OS):**
- CPU is the default and must always work. GPU is optional and never required.
- Device comes from config: `device: auto | cpu | gpu`. `auto` picks the GPU if `torch.cuda.is_available()` else CPU. On ROCm builds of PyTorch, AMD GPUs appear under the `"cuda"` name (HIP), so use `torch.device("cuda")` only through the config helper, never hard-coded.
- Install one of: CPU wheel (`pip install torch --index-url https://download.pytorch.org/whl/cpu`) or the ROCm wheel matching your installed ROCm version (get the exact command from pytorch.org; check ROCm support for your GPU model first).
- LightGBM runs on CPU (its GPU mode is not reliable on ROCm). Only the PyTorch models use the GPU.
- Results must be reproducible on CPU; GPU runs may differ slightly (non-deterministic kernels) and are logged with `device` in `metrics.json`.
- Keep models small; one site means little data, so GPU gives a modest speedup.
- **Inference path:** neural nets export to ONNX (`onnxruntime`, CPU), LightGBM to its native file; inference must not import PyTorch.
- Windows/macOS use the CPU PyTorch build; AMD GPU outside Linux is not supported by this project.

**Scope rule:** one model per location, trained only on that location's data. Forecasting another place means adding a site config, downloading its data and retraining with the same code. Do not build shared multi-site or spatial-neighbour models unless `PLANNING.md` is updated.

## 5. Commands (cross-platform Python CLI; an optional Makefile may just wrap these)
> Agents: `train`, `evaluate`, `export` and `predict` below are **for the human to run** (golden rule 11). Do not execute them.
```
python -m cloudcast setup-check                  # OS, Python, torch build, device (cpu/gpu), onnxruntime, lightgbm
python -m cloudcast download --site <site_id>    # Open-Meteo data for that site (raw <site_id>/raw/api/, git-ignored)
python -m cloudcast clean    --site <site_id>    # raw CSVs -> data/<site_id>/interim/<source>_hourly.parquet + json report
python -m cloudcast quality  --site <site_id>    # by-year Markdown/JSON data-quality report
python -m cloudcast features --site <site_id>
python -m cloudcast train    --site <site_id> --config configs/lgbm_baseline.yaml --device auto
python -m cloudcast evaluate --site <site_id> --run <run_id>
python -m cloudcast compare-models --site <site_id>   # multi-seed table vs LightGBM baseline
python -m cloudcast compare-runs --site <site_id> --run-a <run_id> --run-b <run_id>  # paired 7-day block bootstrap CI
python -m cloudcast ablate   --site <site_id> --config configs/lgbm_baseline.yaml  # validation-only ablations
python -m cloudcast export   --site <site_id> --run <run_id>   # -> models/<site_id>/<version>/
python -m cloudcast promote  --site <site_id> --version <version>   # make it the active model (updates latest.json)
python -m cloudcast list-models --site <site_id>               # versions + metrics
python -m cloudcast predict  --site <site_id> --model models/<site_id>/<version>
# predict loads the active bundle (or --model <path>); it never trains
pytest
ruff check . && ruff format --check .
```

## 6. Coding conventions
- Type hints on public functions; docstrings state units and time zone.
- Pure functions in `src/`, thin CLI wrappers. No hard-coded paths: use config.
- Column names: `snake_case`, unit suffix removed, source kept in a separate `source` field (see `DATA_SPEC.md` §3).
- Cloud cover is a percentage in [0, 100]; clip predictions to this range.
- No OS-specific behaviour without a test on each OS (CI matrix).
- Every new module gets at least one test. Data-shape and time-index invariants are tested (monotonic, hourly, no duplicates, no gaps).

## 7. Definition of done for any task
- Code + tests pass (`pytest`, `ruff`; default run excludes `needs_run` tests) and CI is green on Linux, Windows and macOS.
- Result reproducible from a config file.
- For model work: the exact train/evaluate commands are handed to the human (rule 11); metrics are reported **by the human** and compared **against baselines** on the same split, per horizon. The agent never runs them.
- `TASKS.md` updated (check the box, add notes/links); new open questions added to `PLANNING.md`.

## 8. Things agents commonly get wrong here
- Running a "quick" training or prediction to check that code works. Don't (rule 11): write a stub-based test and hand the command to the human.
- Treating the 2-day sample as representative. It is only for schema/pipeline development; do not report accuracy from it.
- Using the trailing daily rows in the CSV (date-only timestamps) as hourly rows.
- Mixing ERA5 (reanalysis) and ECMWF IFS (operational model) data in one history and calling it a consistent series.
- Using ensemble-spread columns (`*_spread_*`) as if they were observations.
- Evaluating with random K-fold.

## Skills and MCP
- `openmeteo-data` — download/change Open-Meteo data for a site.
- `leakage-check` — before adding/changing features, splits or targets.
- `new-site` — add a location: site config, download, human-run training.
- `run-handoff` — finish training/evaluation/inference tasks; read result files only.
- `thin-notebook` — if a notebook task is ever requested, edit notebook JSON as a thin runner; never execute. Current training/inference tasks use CLI/Streamlit instead.
- Use Context7 MCP (`opencode.json`) for library documentation.

<!-- context7 -->
Use Context7 MCP to fetch current documentation whenever the user asks about a library, framework, SDK, API, CLI tool, or cloud service — even well-known ones like React, Next.js, Prisma, Express, Tailwind, Django, or Spring Boot. This includes API syntax, configuration, version migration, porting code between libraries, platforms, or SQL dialects, library-specific debugging, setup instructions, and CLI tool usage. Use even when you think you know the answer — your training data may not reflect recent changes. Prefer this over web search for library docs.

Do not use for: refactoring, debugging, or reviewing code that does not depend on a library or platform API, or general programming concepts.

## Steps

1. Always start with `resolve-library-id` using the library name and what to look up in the library's documentation, unless the user provides an exact library ID in `/org/project` format
2. Pick the best match (ID format: `/org/project`) by: exact name match, description relevance, code snippet count, source reputation (High/Medium preferred), and benchmark score (higher is better). If results don't look right, try alternate names or queries (e.g., "next.js" not "nextjs", or rephrase the question). Use version-specific IDs when the user mentions a version
3. `query-docs` with the selected library ID and what to look up in the library's documentation (not single words), scoped to a single concept. If the question spans multiple distinct concepts (e.g. routing and auth and caching), make a separate `query-docs` call per concept with the same library ID, unless the question is about how the concepts interact — combined queries dilute ranking and return shallow results for each topic
4. Answer using the fetched docs
<!-- context7 -->
