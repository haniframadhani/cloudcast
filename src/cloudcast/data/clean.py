"""Build the continuous hourly UTC training table from downloaded Open-Meteo CSVs.

Input is what ``cloudcast.data.download`` writes (``*_hourly_<source>.csv`` with
``time_utc``/``time_local`` and plain variable names). Units are the API units:
cloud cover and relative humidity in %, temperature/dew point in °C, pressure in
hPa, wind in km/h, precipitation in mm, radiation in W/m², sunshine in s.
Output is one parquet per source in ``data/<site_id>/interim/`` with a UTC
``time_utc`` column, sorted, unique and gap-free (missing hours stay NaN).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

CLEAN_VERSION = 1

# DATA_SPEC.md §6.4: clip cloud/RH to 0-100 and wind speeds to >= 0.
PERCENT_COLUMNS = (
    "cloud_cover",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "relative_humidity_2m",
)
NON_NEGATIVE_COLUMNS = (
    "wind_speed_10m",
    "wind_speed_100m",
    "wind_gusts_10m",
)
TIME_COLUMN = "time_utc"
DERIVED_COLUMNS = ("time_local",)  # historical tz offsets; UTC is the stored truth (rule 7)


class CleanError(ValueError):
    """The raw download is missing or does not look like downloader output."""


def source_csv_paths(raw_dir: Path, source: str) -> list[Path]:
    """All downloaded hourly CSVs for one source (per_model layout)."""
    paths = sorted(Path(raw_dir).glob(f"*_hourly_{source}.csv"))
    if not paths:
        raise CleanError(
            f"no '*_hourly_{source}.csv' in {raw_dir}; "
            f"run `python -m cloudcast download --site <site_id>` first "
            "(AGENTS.md rule 14)"
        )
    return paths


def read_source_csvs(raw_dir: Path, source: str) -> tuple[pd.DataFrame, list[Path], int]:
    """Concatenate the per-chunk CSVs; return (frame, paths, duplicates_dropped)."""
    paths = source_csv_paths(raw_dir, source)
    frames = [pd.read_csv(path) for path in paths]
    frame = pd.concat(frames, ignore_index=True, sort=False)
    if TIME_COLUMN not in frame.columns:
        raise CleanError(f"{paths[0]}: missing {TIME_COLUMN!r} column")
    frame[TIME_COLUMN] = pd.to_datetime(frame[TIME_COLUMN], utc=True, format="ISO8601")
    frame = frame.sort_values(TIME_COLUMN, kind="mergesort")
    duplicates = int(frame[TIME_COLUMN].duplicated().sum())
    frame = frame.drop_duplicates(TIME_COLUMN, keep="last").reset_index(drop=True)
    frame = frame.drop(columns=[name for name in DERIVED_COLUMNS if name in frame.columns])
    return frame, paths, duplicates


def reindex_hourly(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Reindex to a continuous hourly UTC grid; return (frame, missing_hours)."""
    index = pd.DatetimeIndex(frame[TIME_COLUMN])
    full = pd.date_range(index.min(), index.max(), freq="h", tz="UTC")
    missing = int(len(full) - len(index))
    table = frame.set_index(TIME_COLUMN).reindex(full)
    table.index.name = TIME_COLUMN
    return table.reset_index(), missing


def clip_ranges(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clip cloud/RH to 0-100 and wind to >= 0; return (frame, clipped_counts)."""
    frame = frame.copy()
    clipped: dict[str, int] = {}
    for name in (*PERCENT_COLUMNS, *NON_NEGATIVE_COLUMNS):
        if name not in frame.columns:
            continue
        before = frame[name]
        after = before.clip(0, 100) if name in PERCENT_COLUMNS else before.clip(lower=0)
        changed = int((before.notna() & (before != after)).sum())
        if changed:
            clipped[name] = changed
        frame[name] = after
    return frame, clipped


def build_table(raw_dir: Path, source: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read, deduplicate, reindex and clip one source; return (frame, report)."""
    frame, paths, duplicates = read_source_csvs(raw_dir, source)
    if frame.empty:
        raise CleanError(f"{raw_dir}: no rows for source {source!r}")
    frame, missing = reindex_hourly(frame)
    frame, clipped = clip_ranges(frame)

    missing_by_column = {name: int(count) for name, count in frame.isna().sum().items() if count}
    report: dict[str, Any] = {
        "clean_version": CLEAN_VERSION,
        "source": source,
        "files": [path.name for path in paths],
        "rows": int(len(frame)),
        "columns": int(len(frame.columns) - 1),  # excluding time_utc
        "start_utc": frame[TIME_COLUMN].iloc[0].isoformat(),
        "end_utc": frame[TIME_COLUMN].iloc[-1].isoformat(),
        "missing_hours": missing,
        "duplicates_dropped": duplicates,
        "clipped_counts": clipped,
        "missing_by_column": missing_by_column,
    }
    return frame, report


def write_interim(frame: pd.DataFrame, report: dict[str, Any], interim_dir: Path) -> Path:
    """Write ``<source>_hourly.parquet`` plus a JSON quality report; return the parquet."""
    interim_dir = Path(interim_dir)
    interim_dir.mkdir(parents=True, exist_ok=True)
    parquet = interim_dir / f"{report['source']}_hourly.parquet"
    frame.to_parquet(parquet, index=False)
    (interim_dir / f"{report['source']}_hourly.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return parquet
