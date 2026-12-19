"""Build and persist the model-ready feature table for one site (TASKS.md T4.1-T4.3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from cloudcast.data.climate import maybe_site_climate_features
from cloudcast.features.calendar import fixed_utc_offset_hours
from cloudcast.features.lags import build_issue_features
from cloudcast.utils.config import (
    FeaturesConfig,
    load_data,
    load_features,
    load_site,
    project_root,
)

FEATURES_VERSION = 1
TIME_COLUMN = "time_utc"


class FeaturesError(ValueError):
    """The interim table or the feature request is invalid."""


def load_interim(site_id: str, root: Path | None = None) -> tuple[pd.DataFrame, str]:
    """Read the cleaned hourly UTC table and return ``(table, source)``."""
    base = Path(root) if root is not None else project_root()
    data = load_data(base)
    path = base / data.interim_dir.format(site_id=site_id) / f"{data.source}_hourly.parquet"
    if not path.is_file():
        raise FeaturesError(
            f"{path} not found; run `python -m cloudcast clean --site {site_id}` first"
        )
    table = pd.read_parquet(path)
    if TIME_COLUMN not in table.columns:
        raise FeaturesError(f"{path}: missing {TIME_COLUMN!r} column")
    table[TIME_COLUMN] = pd.to_datetime(table[TIME_COLUMN], utc=True, format="ISO8601")
    table = table.set_index(TIME_COLUMN).sort_index()
    if not table.index.is_unique:
        raise FeaturesError(f"{path}: duplicate timestamps")
    return table, data.source


def features_path(site_id: str, source: str, root: Path | None = None) -> Path:
    """Path of the persisted issue-time feature table."""
    base = Path(root) if root is not None else project_root()
    data = load_data(base)
    return base / data.processed_dir.format(site_id=site_id) / f"features_{source}.parquet"


def _feature_report(
    frame: pd.DataFrame,
    group_map: dict[str, str],
    site_id: str,
    source: str,
    config: FeaturesConfig,
    site_timezone: str,
    longitude: float,
    feature_groups: dict[str, bool] | None,
) -> dict[str, Any]:
    enabled = dict(config.feature_groups)
    if feature_groups:
        enabled.update({key: bool(value) for key, value in feature_groups.items()})
    return {
        "features_version": FEATURES_VERSION,
        "site_id": site_id,
        "source": source,
        "rows": int(len(frame)),
        "start_utc": frame.index.min().isoformat(),
        "end_utc": frame.index.max().isoformat(),
        "targets": list(config.targets),
        "horizons_h": list(config.horizons_h),
        "lags_h": list(config.lags_h),
        "rolling_windows_h": list(config.rolling_windows_h),
        "rolling_stats": list(config.rolling_stats),
        "exogenous_lags_h": list(config.exogenous_lags_h),
        "fixed_utc_offset_hours": fixed_utc_offset_hours(site_timezone, longitude),
        "feature_count": int(len(frame.columns)),
        "feature_names": list(frame.columns),
        "feature_groups": enabled,
        "group_map": group_map,
        "built": "fixed site offset + NOAA solar position (PLANNING.md §10)",
    }


def build_site_features(
    site_id: str,
    root: Path | None = None,
    *,
    feature_groups: dict[str, bool] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], Path]:
    """Build the issue-time feature table and write parquet + JSON metadata."""
    base = Path(root) if root is not None else project_root()
    site = load_site(site_id, base)
    config = load_features(base)
    table, source = load_interim(site_id, base)
    climate = maybe_site_climate_features(site_id, table.index, base)
    frame, group_map = build_issue_features(
        table,
        config,
        site,
        feature_groups=feature_groups,
        climate_features=climate,
    )
    path = features_path(site_id, source, base)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.copy().reset_index().to_parquet(path, index=False)
    report = _feature_report(
        frame,
        group_map,
        site_id,
        source,
        config,
        site.timezone,
        site.longitude,
        feature_groups,
    )
    (path.with_suffix(".json")).write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return frame, report, path


def read_site_features(
    site_id: str, root: Path | None = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read the persisted feature table written by :func:`build_site_features`."""
    base = Path(root) if root is not None else project_root()
    data = load_data(base)
    path = features_path(site_id, data.source, base)
    if not path.is_file():
        raise FeaturesError(
            f"{path} not found; run `python -m cloudcast features --site {site_id}` first"
        )
    frame = pd.read_parquet(path)
    if TIME_COLUMN not in frame.columns:
        raise FeaturesError(f"{path}: missing {TIME_COLUMN!r} column")
    frame[TIME_COLUMN] = pd.to_datetime(frame[TIME_COLUMN], utc=True, format="ISO8601")
    frame = frame.set_index(TIME_COLUMN).sort_index()
    report_path = path.with_suffix(".json")
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    return frame, report
