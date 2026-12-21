---
name: new-site
description: "Add a new location: site config, data download, and the steps the human runs to train a separate model."
compatibility: opencode
---

# New site

- Read first: `PLANNING.md` §6b/§6c, AGENTS.md rules 8 and 10, `TASKS.md`.
- Enforce one model = one location. Never train on several sites, never
  reuse another site's model, never build a shared multi-site model.
- Copy an existing site config as template. The repo ships one example
  under `configs/sites/`; target location: `configs/sites/<site_id>.yaml`
  (`PLANNING.md` §6b). Confirm the actual path before editing.
- Never write the site id, coordinates, elevation or timezone into docs,
  README, skills or tests — use `<site_id>` (AGENTS.md rule 8).
- Set only in the site YAML: `site_id`, latitude, longitude, timezone,
  start/end dates, source/models, variables/layout. Hard-code no
  coordinates, timezone, source or path in code.
- If a `DECISION` in `PLANNING.md` §3 relevant to source/dates is unresolved,
  stop and ask the human (AGENTS.md rule 12; `TASKS.md` T2.1 is `(H)`).
- Dry-run the download first with the `openmeteo-data` skill checks.
- Keep namespaces per site: `data/<site_id>/`, `experiments/<site_id>/`,
  `models/<site_id>/<version>/`, `models/<site_id>/latest.json`.
- Agent writes config/code/tests only. Hand the human exact commands, in
  order, with `--site <site_id>`: download, train (`--config`, `--device`),
  evaluate, export, promote after results beat baselines, and predict.
  ```sh
  python -m cloudcast download --site <site_id>
  python -m cloudcast clean    --site <site_id>
  python -m cloudcast train    --site <site_id> --config <config.yaml> --device auto
  python -m cloudcast evaluate --site <site_id> --run <run_id>
  python -m cloudcast export   --site <site_id> --run <run_id>
  python -m cloudcast promote  --site <site_id> --version <run_id>
  python -m cloudcast list-models --site <site_id>
  python -m cloudcast predict  --site <site_id>
  ```
  `export` writes `models/<site_id>/<run_id>/` (`bundle.json`, `model_card.md`,
  `config.yaml`, `metrics.json`, per-target/horizon native sub-bundles or
  `sequence/` with ONNX). `promote` activates a version in `latest.json` only if
  its primary validation MAE beats the active version (or `--force`).
  `predict` loads the active bundle (or `--model <version|path>`) and verifies
  site id/coordinates plus SHA-256; it never trains or fine-tunes (AGENTS.md
  rule 10). `--refresh` downloads missing data and rebuilds the interim table;
  output defaults to `forecasts/<site_id>/<version>/forecast.{csv,json,md}`.
- Retrain with the same code and no site-specific edits (`PLANNING.md` §6b).
  T8.1j (manual-only vs scheduled retraining/drift alert) is still an open
  `(H)` decision: do not add scheduling without the human.
- Never copy weights between sites; keep `models/<site_id>/` per site and share
  weights via Git LFS/release assets, not normal git (weights are ignored).
- Update `TASKS.md` (T0.6, T8.1e) with site id, config path and handoff.
