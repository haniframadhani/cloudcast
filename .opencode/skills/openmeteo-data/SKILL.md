---
name: openmeteo-data
description: Download or change Open-Meteo data for a site with the cloudcast downloader, the site YAML and variable presets.
compatibility: opencode
---

# Open-Meteo data

- Read first: `python -m cloudcast download --help`, the site YAML, `DATA_SPEC.md` §§2, 8.
- The downloader lives in `src/cloudcast/data/download.py`; the command is
  `python -m cloudcast download --site <site_id>`. Never assume a path exists.
- It reads `configs/sites/<site_id>.yaml` and the `variables_file` from
  `configs/data.yaml` (default `configs/variables.yaml`).
- Edit only the site YAML for site facts: `site_id`, latitude, longitude,
  timezone, start/end dates, `models`, `hourly`, `daily`, `layout`,
  `chunk_days`, `output_dir`. Hard-code no coordinates, timezone or path.
- Use presets by name from the variables file: hourly `ml_core`, `cloud_only`,
  `full_hourly`; daily `cloud_daily`, `full_daily`. Or override on the CLI with
  `--start-date`, `--end-date`, `--chunk-days`. Never hand-copy a preset list
  into code.
- Keep `layout: per_model` unless the task says otherwise. Layouts are
  `per_model`, `long`, `wide`. Keep one source per training table: never mix
  sources/columns from different models as features (`DATA_SPEC.md` §2,
  AGENTS.md rule 3). Default long-history source is `era5`; do not mix ERA5
  with ECMWF IFS in one history.
- Keep chunking on: `chunk_days: 365` splits long ranges into requests
  (`0` = one request). Keep `sleep_seconds` for rate limits.
- Run `--dry-run` first and check site, dates, request count, variable counts
  and layout. `--dry-run` makes no requests.
- Treat the newest ~5 days as possibly incomplete in the archive API. The
  command prints a NOTE when `end_date` is within 5 days of today.
- Raw data is immutable: existing files are skipped and never overwritten
  (`DATA_SPEC.md` §8, AGENTS.md rule 6). For a new range, use a new dated file.
- After downloading: `python -m cloudcast clean --site <site_id>` then
  `python -m cloudcast quality --site <site_id>`.
- Verify API availability/terms in current Open-Meteo docs before bulk runs.
- Hand the human the exact download command; report files written from output.
- Update `configs/data.yaml` / the variable allow-list only per `TASKS.md` T2.2.
