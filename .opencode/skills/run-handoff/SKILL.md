---
name: run-handoff
description: "How to finish any training/evaluation/inference task: give the human exact commands and read results only from result files."
compatibility: opencode
---

# Run handoff

- Read first: AGENTS.md rule 11, `RESULT_SPEC.md` (titled RESULTS_SPEC.md).
- Never run training, inference, evaluation, export, or fit/load a real
  model — directly, in background, or through a notebook. Never run a
  "quick check" training/prediction.
- End the task by giving the human exact command(s) with `--site`,
  `--config`, `--device`, plus files/output to paste back.
- Never invent, estimate or "expect" metrics. Report results only from
  files the human's run produced. Never quote a number not in those files.
- Reading order in `RESULT_SPEC.md` §1:
  1. `experiments/<site_id>/LEADERBOARD.md`
  2. `experiments/<site_id>/<run_id>/RESULTS.md`
  3. `experiments/<site_id>/<run_id>/summary.json`
  4. `metrics_by_horizon.csv`, `metrics_slices.csv`, `train_log.jsonl`
     only for deeper questions.
- If a run is missing, read `status.json`: report `running` or `failed`
  (with `error_type`, `error_message`, `traceback_tail`). Do not guess.
- Do not open notebook outputs, `predictions.parquet`, model weights,
  `.cache/` or `data/` to find results. Do not re-run training to see one.
- Compare candidate vs baselines on same split/horizons, per horizon
  (`EVALUATION.md`); use verdict rules in `RESULT_SPEC.md` §6.
- Treat `null` in `summary.json` as not evaluated, never zero.
- If the task needs training/inference to proceed, stop and ask the human.
