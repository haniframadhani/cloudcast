---
name: openmeteo-data
description: Download or change Open-Meteo data for a site using download_openmeteo.py, the site YAML and variable presets.
compatibility: opencode
---

# Open-Meteo data

- Read first: script docstring/`--help`, site YAML, `DATA_SPEC.md` §§2, 8.
- Confirm actual filenames first. On disk now: downloader `fetch_open_meteo.py`
  (its examples say `download_openmeteo.py`), presets `configs/variables.yaml`,
  site configs `configs/sites/<site_id>.yaml`. `python -m cloudcast download`
  stays pending until `TASKS.md` T2.3. Never assume a path exists.
- The downloader resolves `variables_file` relative to the site YAML, so a
  config in `configs/sites/` picks up `configs/variables.yaml`.
- Edit only the site YAML for site facts: `site_id`, latitude, longitude,
  timezone, start/end dates, `models`, `hourly`, `daily`, `layout`,
  `chunk_days`, `output_dir`. Hard-code no coordinates, timezone or path.
- Use presets by name from the variables file: hourly `ml_core`, `cloud_only`,
  `full_hourly`; daily `cloud_daily`, `full_daily`. Or pass a comma list / YAML
  list via `--hourly` / `--daily`. Never hand-copy a preset list into code.
- Keep `layout: per_model` unless the task says otherwise. Layouts are
  `per_model`, `long`, `wide`. Keep one source per training table: never mix
  sources/columns from different models as features (`DATA_SPEC.md` §2,
  AGENTS.md rule 3). Default long-history source is `era5`; do not mix ERA5
  with ECMWF IFS in one history.
- Keep chunking on: `chunk_days: 365` splits long ranges into requests
  (`0` = one request). Keep `sleep_seconds` for rate limits.
- Run `--dry-run` first and check site, dates, request count, variable counts
  and layout. `--dry-run` makes no requests.
- Treat the newest ~5 days as possibly incomplete in the archive API. Check
  the script NOTE when `end_date` is within 5 days of today.
- Keep `overwrite: false`. Raw data is never overwritten: existing files are
  skipped; do not pass `--overwrite` on raw downloads. Add a new dated file
  instead (`DATA_SPEC.md` §8, AGENTS.md rule 6).
- Verify API availability/terms in current Open-Meteo docs before bulk runs.
- Hand the human the exact download command; report files written from output.
- Update `configs/data.yaml` / variable allow-list only per `TASKS.md` T2.2.
