# EVALUATION.md

## 1. Splits

- **Chronological only.** Default: test = last 2 complete years, validation = 2 years before, train = everything earlier.
- **Purge gap:** >= (max horizon + max lag) hours between splits.
- **Walk-forward CV** (expanding window, yearly folds) for model selection and robustness; report mean ± std across folds.
- Test set is touched once per model family, at the end.

## 2. Baselines (must be beaten)

| Name                | Definition                                       |
| ------------------- | ------------------------------------------------ |
| Persistence         | `ŷ(t0+h) = y(t0)`                                |
| Climatology         | mean of `y` by (local hour, month) from train    |
| Diurnal persistence | `ŷ(t0+h) = y(t0+h-24)`                           |
| Blend               | best of the above per horizon (strong reference) |

## 3. Point-forecast metrics (per horizon h)

- MAE, RMSE, bias (%)
- **Skill score:** `1 − MAE_model / MAE_baseline` vs persistence and vs climatology
- Report curves of metric vs horizon, plus averaged over 1–6 h, 7–24 h, 25–72 h

## 4. Class metrics (derived)

Bins: clear (0–25 %), partly (25–50 %), mostly (50–87.5 %), overcast (87.5–100 %) — configurable.

- Accuracy, macro-F1, confusion matrix, multiclass Brier score

## 5. Probabilistic metrics

- Pinball loss for q = 0.1, 0.5, 0.9
- Empirical coverage of 80 % interval (target 0.80)
- Approximate CRPS from quantiles; reliability diagrams

## 6. Slices (always report)

Local hour of day · month / season · low (<20 %) vs high (>80 %) cloud regimes · year (to detect drift).

## 7. Statistical discipline

- > = 3 seeds for DL models; report mean ± std.
- Paired bootstrap (block bootstrap, block = 7 days) for confidence intervals on skill differences.
- Auto-correlation inflates sample size: never use plain i.i.d. tests.

## 8. Experiment record (`experiments/<run_id>/`)

```
config.yaml        # full resolved config
git_hash.txt
metrics.json       # per horizon + slices + feature importance (+ optional SHAP)
metrics.md         # short human-readable summary
predictions.parquet
notes.md           # hypothesis, next step
plots/             # optional
comparison.json    # written by `evaluate --run` (skill vs baselines)
comparison.md
```

## 9. Acceptance thresholds (initial, revise after EDA)

- Beat persistence and climatology on MAE at **every** horizon >= 3 h on the validation set.
- Beat the blended baseline on average over 1–24 h by a margin larger than the block-bootstrap 95 % CI.
- Quantile intervals within ±5 pp of nominal coverage.
