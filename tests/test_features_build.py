"""Persisted feature table for one site (TASKS.md T4.1-T4.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cloudcast.features.build import (
    FeaturesError,
    build_site_features,
    features_path,
    load_interim,
    read_site_features,
)
from cloudcast.utils.config import load_data


def _make_interim(repo) -> None:
    index = pd.date_range("2021-01-01", periods=24 * 30, freq="h", tz="UTC")
    frame = pd.DataFrame(
        {
            "time_utc": index,
            "cloud_cover": np.tile(np.arange(24), 30).astype(float),
            "cloud_cover_low": 40.0,
            "temperature_2m": 25.0,
            "dew_point_2m": 20.0,
            "relative_humidity_2m": 80.0,
            "pressure_msl": 1010.0,
            "wind_speed_10m": 5.0,
            "wind_direction_10m": 90.0,
        }
    )
    data = load_data(repo)
    interim = repo / data.interim_dir.format(site_id="test_site")
    interim.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(interim / f"{data.source}_hourly.parquet", index=False)


def test_build_and_read_features(repo):
    _make_interim(repo)
    frame, report, path = build_site_features("test_site", repo)
    assert path.is_file()
    assert path.with_suffix(".json").is_file()
    assert report["feature_count"] == len(frame.columns)
    assert report["rows"] == len(frame)
    assert report["fixed_utc_offset_hours"] == 0.0
    assert report["group_map"]["cloud_cover_lag_1h"] == "cloud_history"

    loaded, loaded_report = read_site_features("test_site", repo)
    assert loaded.index.equals(frame.index)
    assert list(loaded.columns) == list(frame.columns)
    assert loaded_report["feature_count"] == report["feature_count"]


def test_features_path_is_under_processed(repo):
    path = features_path("test_site", "era5", repo)
    assert path.parent.name == "processed"
    assert path.name == "features_era5.parquet"


def test_load_interim_reports_missing_file(repo):
    with pytest.raises(FeaturesError, match="clean"):
        load_interim("test_site", repo)


def test_read_features_reports_missing_file(repo):
    with pytest.raises(FeaturesError, match="features"):
        read_site_features("test_site", repo)
