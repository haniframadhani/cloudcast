> EXAMPLE ONLY: generated from made-up numbers to show the format. No model was trained.

# Run 20261210T052837Z_lgbm

- **Verdict:** PASS  |  **Status:** completed  |  **Final (test used):** no
- **Site:** site_a  |  **Device:** CPU  |  **Duration:** 0.0 s  |  **Seed:** 1
- **Best candidate:** lightgbm  |  **Git:** None
- **Command:** `python -m cloudcast train --site site_a`

## Headline: validation MAE, horizons 1–24 h (cloud cover %, lower is better)

| model | kind | MAE | RMSE | bias | skill vs persistence | skill vs climatology |
|---|---|---|---|---|---|---|
| persistence | baseline | 20.06 | 26.08 | – | – | 0.09 |
| climatology | baseline | 22.00 | 28.60 | – | -0.10 | – |
| diurnal_persistence | baseline | 20.00 | 26.00 | – | 0.00 | 0.09 |
| lightgbm | candidate | 11.25 | 14.62 | – | 0.44 | 0.49 |

Skill = 1 − MAE_model / MAE_baseline (positive means better than the baseline).

## Acceptance checks for `lightgbm` (EVALUATION.md §9, validation)

- [x] beats persistence at every horizon >= 3 h: **PASS**
- [x] beats climatology at every horizon >= 3 h: **PASS**
- [x] beats best-baseline blend over 1–24 h (bootstrap CI above 0): **PASS**
- [ ] 80% interval coverage within ±5 pp (only if quantiles were produced): **not evaluated**
- Margin vs blend (1–24 h): 0.405

## Validation MAE by horizon (h)

| model | 1h | 2h | 3h | 6h | 12h | 18h | 24h |
|---|---|---|---|---|---|---|---|
| persistence | 14.40 | 15.39 | 16.16 | 17.88 | 20.31 | 22.18 | 23.76 |
| climatology | 22.00 | 22.00 | 22.00 | 22.00 | 22.00 | 22.00 | 22.00 |
| diurnal_persistence | 20.00 | 20.00 | 20.00 | 20.00 | 20.00 | 20.00 | 20.00 |
| lightgbm | 10.10 | 10.20 | 10.30 | 10.60 | 11.20 | 11.80 | 12.40 |

## Data and splits

- rows: 1000
- source: era5
- horizons: [1, 2, 3, 4, 5, 6] … (24 items)
- split train: {'rows': 700}
- split val: {'rows': 150}

## Training

- early_stopped: True
- stop_reason: patience=3
- epochs_logged: 8
- best_epoch: 8
- best_val_loss: 0.4225
- last_train_loss: 0.2500
- last_val_loss: 0.4225
- gap_val_minus_train: 0.1725
- nan_detected: False

## Warnings

- example warning: validation loss rises after epoch 3

## Notes

Synthetic example, numbers are made up.

## Files in this folder

`summary.json` (full machine-readable result), `metrics_by_horizon.csv`, `metrics_slices.csv`, `train_log.jsonl`, `config.resolved.yaml`, `status.json`, `plots/`.