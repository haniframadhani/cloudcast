---
name: thin-notebook
description: Edit notebooks as thin runners without executing them (only when a task asks; training/inference currently use CLI/Streamlit).
compatibility: opencode
---

# Thin notebook

- Read first: AGENTS.md rules 11–12, repository layout in AGENTS.md §3,
  and the existing notebooks themselves.
- List `notebooks/` first and confirm actual filenames before editing. The
  current repo has EDA notebooks only (`01_sample_eda.ipynb`,
  `02_full_eda.ipynb`); training/inference use CLI/Streamlit (TASKS.md T8.5).
  If a task names a notebook, use the actual file; do not invent files.
- Never execute a notebook, a cell, or any training/inference/evaluation
  code inside one. Edit notebook JSON/source only (AGENTS.md rule 11).
- Keep notebooks thin runners: no production logic lives only in a
  notebook; nothing in `src/cloudcast/` may depend on notebook code.
- Preserve existing cell order. Keep the `parameters` cell as the first
  editable cell: site id, config path, device and run/model identifiers
  only there. Put no logic before it and no hard-coded site facts in cells.
- Keep cell order: parameters, imports, load config/data references,
  call `src/cloudcast/` entry points, display file paths/results already
  produced by a human run, stop.
- Move long code (data, features, training, metrics, plotting helpers)
  into `src/cloudcast/`; leave one short call per notebook step.
- Never copy secrets, weights or metrics into cells. Read human-run
  results only via the `run-handoff` reading order.
- Validate notebook JSON parses without executing cells. Do not run
  `pytest` notebook-execution unless stubs/mocks only (`needs_run` rule).
- Hand the human the exact command to execute the notebook, if needed.
