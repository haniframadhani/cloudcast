"""Values and writers shared by the test modules."""

from __future__ import annotations

from pathlib import Path

import yaml

VALID_SITE = {
    "site_id": "test_site",
    "latitude": 12.34,
    "longitude": 56.78,
    "elevation_m": 100.0,
    "timezone": "Etc/UTC",
    "start_date": "2026-11-18",
    "end_date": "2026-11-19",
    "models": ["era5"],
    "hourly": "ml_core",
    "daily": [],
    "layout": "per_model",
}


def write_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
