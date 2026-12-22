# Final report — cloud-cover forecasting (one model per site)

This report summarises the human-run results recorded in `TASKS.md`. Site
facts (coordinates, elevation, timezone, dates) stay in
`configs/sites/<site_id>.yaml`, so this document refers to the example site as
`<site_id>` and never records its location. All training/evaluation/export/
inference commands were run by the human (AGENTS.md rule 11); the agent wrote
code, configs and tests only and invented no metrics.

## Data and setup

- Baselines compared on every run: persistence, climatology, diurnal
  persistence. Acceptance rule from `EVALUATION.md`: beat every baseline at
  every horizon ≥ 3 h.

## Point forecasts

- Ridge (Phase 4, per-horizon, train-only standardisation): test MAE 14.588.
- LightGBM L1 (Phase 4 point model): test MAE 13.564, RMSE 22.074, bias
  +5.95 pp; the round-cap and search variants landed at 13.540–13.564, so the
  simpler baseline was kept. It beats all three baselines at 22/22 evaluated
  horizons ≥ 3 h (mean skill vs persistence +0.172).
- LightGBM L2 fixed the bias (+0.98 pp) but cost MAE (14.552), and per-horizon
  bias calibration fixed bias (−0.49 pp) at a large MAE cost (15.145), so L1
  stays the point model.
- All-target run (total/low/mid/high): test MAE 13.564 / 12.822 / 18.326 /
  18.227; every target beats all three baselines at 22/22 horizons ≥ 3 h.
- Ablation (validation only): dropping `moisture` costs +0.170 MAE; `pressure`
  +0.018 and `radiation` −0.001 are noise.

## Sequence models (Phase 5, 3 seeds each)

| model | test MAE all h | test MAE h≥3 | test RMSE | skill vs persistence h≥3 |
|---|---|---|---|---|
| tcn_baseline | 13.315 ± 0.031 | 13.825 ± 0.032 | 21.657 ± 0.082 | 0.190 |
| transformer_baseline | 13.339 ± 0.024 | 13.851 ± 0.014 | 21.820 ± 0.160 | 0.189 |
| gru_baseline | 13.398 ± 0.073 | 13.913 ± 0.077 | 21.837 ± 0.115 | 0.185 |
| lstm_baseline | 13.516 ± 0.028 | 14.005 ± 0.006 | 22.073 ± 0.090 | 0.179 |
| lightgbm (Phase 4) | 13.564 | 14.164 | 22.074 | 0.172 |

TCN, Transformer and GRU are statistically tied (differences below seed
noise); LSTM is last. Bounded `output: sigmoid` beat `output: clip` in the
seed-0 comparison (13.356 vs 13.883 test MAE), so sigmoid is the default.

## Probabilistic forecasting (Phase 6)

| run | config | test MAE | key probabilistic result |
|---|---|---|---|
| LightGBM quantile | `lgbm_quantile.yaml` | 13.551 | CRPS 8.501; 80% coverage 0.862 (fails the 0.80 ± 0.05 rule) |
| GRU quantile (3 seeds) | `gru_quantile.yaml` | 13.384 ± 0.010 | CRPS 8.409 ± 0.007; 80% coverage 0.652 ± 0.018 (fails the rule) |
| LightGBM classification | `lgbm_classification.yaml` | 16.078 | accuracy 0.672, macro-F1 0.422, Brier 0.438, ECE 0.013 |

The quantile models' point skill matches the baselines and beats all three
baselines at 22/22 horizons ≥ 3 h, but **interval coverage acceptance fails**
in both families: LightGBM over-covers (q0.9 saturates at the 100% cap) and
the GRU under-covers consistently across all three seeds. Calibration plots
were written for every run (see the index below). A calibration fix or
validation-only recalibration is the remaining Phase 6 open item.

## Extensions (Phase 7, closed 2026-12-19)

- NWP post-processing (`use_nwp: true`, Previous Runs features): test MAE
  13.558 with a paired-bootstrap difference of −0.006 (95% CI −0.051…+0.036,
  p=0.72) vs the Phase 4 baseline — **no measurable gain** under the current
  split (NWP coverage starts after train/val).
- Causal climate indices (ENSO/ONI + MJO): no measurable gain (same run,
  diff −0.006; see `TASKS.md` T7.4).
- Observation validation: satellite proxy skill −0.035 (model MAE 14.777 vs
  reanalysis 14.284); regional station skill +0.029 (20.713 vs 21.329), with
  both model and reanalysis running cloudier than the station.
- Sequence multi-task learning (cloud + precipitation + radiation, seed 0):
  cloud test MAE 13.365 (RMSE 22.166, bias +6.608), within noise of the GRU
  baseline mean 13.398 ± 0.073; auxiliary targets precipitation 0.306 and
  shortwave_radiation 37.938. Single seed, so provisional.
- Multi-site models (T7.2) remain dropped by policy: one model per location.

## Packaging (Phase 8 complete — human-run validation passed)

- Portable bundles per run under `models/<site_id>/<run_id>/`: `bundle.json`
  (site metadata, targets, horizons, training range, library versions, SHA-256
  per file), `model_card.md`, `config.yaml`, `metrics.json`, native
  LightGBM/Ridge files per target/horizon, and `sequence/` with
  `weights.safetensors`, `scaler.json`, `bundle.json` and exported
  `model.onnx` (raw `forward` output, parity-checked at export).
- Registry: `promote` updates `models/<site_id>/latest.json` only when the new
  version beats the active one on the primary validation MAE (or with
  `--force`); `list-models` reports versions, kinds and validation MAE.
- `predict` loads the active (or explicit) bundle, verifies site id/coordinates
  (tolerance 1e-3°) and checksums, warns on library-version drift, and writes
  `forecasts/<site_id>/<version>/forecast.{csv,json,md}`; sequence inference
  runs through ONNX Runtime without importing PyTorch. No training path.
- Code, default tests, and a cross-OS `needs_run` package-smoke workflow
  (`.github/workflows/package-smoke.yml`) are in place. Human-run validation
  passed on 2026-12-20: four packages exported (three sequence, one tabular),
  `list-models` showed the active LightGBM bundle, `promote` correctly refused
  a worse-validation TCN without `--force`, and `predict` wrote 24 rows for
  issue time `2026-12-05T15:00:00Z` with no warnings. The cross-OS package
  smoke has not been observed locally (workflow provided).
- Resolved `(H)` decisions (2026-12-21): T8.1j retraining is **manual only**
  (no scheduler or drift alert), and T8.4 adds **no FastAPI/hosted service or
  scheduled job**; the core deliverable stays CLI.
- Local Streamlit inference GUI (T8.5, done):
  optional `.[gui]` extra, `src/cloudcast/gui.py` + `gui_app.py`, launch with
  `pip install -e ".[gui]"` and
  `python -m streamlit run src/cloudcast/gui_app.py`. The app lists every site
  config and every exported model version (no `promote` required, `latest.json`
  untouched), refreshes the newest tail before predicting (immutable raw files;
  climate snapshots when the bundle uses climate), warns when the newest issue
  time trails current time, uses the site timezone for all display with
  suffix-free `YYYY-MM-DD HH:MM:SS` timestamps (output files stay UTC), and
  renders one table + graph per site-local day with partial days labelled.
- 7-day horizon support (T8.6, decision resolved 2026-12-21): **train a
  1–168 h model** (option a, no recursive roll-forward). `configs/tcn_7day.yaml`
  uses the new per-model `horizons_h: "1..168"` override; the derived purge gap
  is `max horizon + max lag = 168 + 168 = 336 h`, so its splits/metrics differ
  from the 1–24 h runs. `evaluate --run` and `compare-models` compute matching
  baselines in memory when horizon/purge policies differ (never overwriting the
  shared baseline report), and `diurnal_persistence` is reported only for
  h <= 24 h. The GUI warns when the selected bundle cannot cover 168 h and never
  extrapolates a 24 h model.
- 7-day TCN (human-run, closed 2026-12-21): `20261221T011007Z_106fd7b`, horizons
  1–168 h, purge gap 336 h, CPU, 14 epochs (best 8). Test MAE **15.915**
  (RMSE 25.748, bias +9.773); validation MAE 12.720. Test h≥3 MAE 15.985; skill
  vs persistence +0.246 (165/166 h), climatology +0.139 (166/166 h), diurnal
  persistence +0.242 (22/166 h). The exported sequence bundle includes ONNX, and
  `predict` wrote 168 rows for issue time `2026-12-21T15:00:00Z`. Not promoted:
  `latest.json` remains on LightGBM `20261220T044904Z_106fd7b` (validation MAE
  11.0673).
- Additional 7-day algorithms: DLinear (`configs/dlinear_7day.yaml`), LSTM
  (`configs/lstm_7day.yaml`), GRU (`configs/gru_7day.yaml`) and LightGBM
  (`configs/lgbm_7day.yaml`) are implemented in configs/tests/docs with
  `horizons_h: "1..168"` and the derived 336 h purge gap (DLinear uses a 168 h
  window, LSTM/GRU 48 h, LightGBM one model per horizon). Human-run training,
  evaluation and export are pending; no metrics are claimed yet.

## Plot index (from the human-run records)

Each run writes headless plots to `experiments/<site_id>/<run_id>/plots/`
(tracked only where the human chose to commit them):

- Quantile runs (`lgbm_quantile.yaml`, `gru_quantile.yaml`):
  `val_cloud_cover_quantile_calibration.png`,
  `test_cloud_cover_quantile_calibration.png`,
  `val_cloud_cover_coverage_80_by_horizon.png`,
  `test_cloud_cover_coverage_80_by_horizon.png`.
- Classification run (`lgbm_classification.yaml`):
  `val_cloud_cover_reliability_per_class.png`,
  `test_cloud_cover_reliability_per_class.png`,
  `val_cloud_cover_reliability_top_label.png`,
  `test_cloud_cover_reliability_top_label.png`.
- Every run's `metrics.md` links the plots actually written; when matplotlib
  is absent the run still succeeds and records a warning.

## Reading the full records

- Per-phase implementation notes, run ids and results: `TASKS.md`.
- Experiment files per run: `experiments/<site_id>/<run_id>/`
  (`metrics.json`, `metrics.md`, `comparison.md`, `plots/`).
- Model packaging and registry: `README.md` ("Packaging and registry"),
  `src/cloudcast/packaging.py`, `src/cloudcast/inference.py`.
- Evaluation rules and acceptance criteria: `EVALUATION.md`, `RESULT_SPEC.md`.
