"""Tests for the raw-download cleaner (TASKS.md T2.4)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from cloudcast.data.clean import (
    CleanError,
    build_table,
    clip_ranges,
    read_source_csvs,
    reindex_hourly,
    source_csv_paths,
    write_interim,
)

CHUNK_A = """time_utc,time_local,cloud_cover,relative_humidity_2m,wind_speed_10m,temperature_2m
2020-01-01T00:00:00Z,2020-01-01T08:00:00,101,50.0,5.0,25.0
2020-01-01T01:00:00Z,2020-01-01T09:00:00,40,110.0,-2.0,26.0
2020-01-01T02:00:00Z,2020-01-01T10:00:00,60,60.0,3.0,27.0
"""

CHUNK_B = """time_utc,time_local,cloud_cover,relative_humidity_2m,wind_speed_10m,temperature_2m
2020-01-01T02:00:00Z,2020-01-01T10:00:00,61,61.0,4.0,27.5
2020-01-01T05:00:00Z,2020-01-01T13:00:00,80,80.0,6.0,29.0
2020-01-01T06:00:00Z,2020-01-01T14:00:00,90,90.0,7.0,30.0
"""


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    path = tmp_path / "raw" / "api"
    path.mkdir(parents=True)
    (path / "site_2020-01-01_2020-06-30_hourly_era5.csv").write_text(CHUNK_A, encoding="utf-8")
    (path / "site_2020-07-01_2020-12-31_hourly_era5.csv").write_text(CHUNK_B, encoding="utf-8")
    return path


def test_source_csv_paths(raw_dir: Path) -> None:
    assert len(source_csv_paths(raw_dir, "era5")) == 2
    with pytest.raises(CleanError, match="cloudcast download"):
        source_csv_paths(raw_dir, "ecmwf_ifs")


def test_read_source_csvs_dedupes_and_drops_local_time(raw_dir: Path) -> None:
    frame, paths, duplicates = read_source_csvs(raw_dir, "era5")
    assert len(paths) == 2
    assert duplicates == 1
    assert "time_local" not in frame.columns
    assert isinstance(frame["time_utc"].dtype, pd.DatetimeTZDtype)
    assert frame["time_utc"].is_monotonic_increasing
    # The later chunk wins at the overlapping timestamp.
    assert (
        frame.loc[frame["time_utc"] == pd.Timestamp("2020-01-01 02:00Z"), "cloud_cover"].item()
        == 61
    )


def test_reindex_hourly_fills_the_gap(raw_dir: Path) -> None:
    frame, _, _ = read_source_csvs(raw_dir, "era5")
    table, missing = reindex_hourly(frame)
    assert missing == 2  # 03:00 and 04:00 are absent, 02:00 was deduplicated
    assert len(table) == 7  # 00:00 .. 06:00
    assert table["cloud_cover"].isna().sum() == 2
    assert table["time_utc"].is_monotonic_increasing
    assert table["time_utc"].dt.tz is not None


def test_clip_ranges_counts_changes(raw_dir: Path) -> None:
    frame, _, _ = read_source_csvs(raw_dir, "era5")
    clipped, counts = clip_ranges(frame)
    assert counts == {"cloud_cover": 1, "relative_humidity_2m": 1, "wind_speed_10m": 1}
    assert clipped["cloud_cover"].max() == 100
    assert clipped["relative_humidity_2m"].max() == 100
    assert clipped["wind_speed_10m"].min() == 0


def test_build_table_report(raw_dir: Path) -> None:
    frame, report = build_table(raw_dir, "era5")
    assert report["rows"] == 7
    assert report["columns"] == 4
    assert report["missing_hours"] == 2
    assert report["duplicates_dropped"] == 1
    assert report["start_utc"] == "2020-01-01T00:00:00+00:00"
    assert report["end_utc"] == "2020-01-01T06:00:00+00:00"
    assert report["missing_by_column"]["cloud_cover"] == 2
    assert frame["time_utc"].is_monotonic_increasing


def test_write_interim_roundtrip(raw_dir: Path, tmp_path: Path) -> None:
    frame, report = build_table(raw_dir, "era5")
    path = write_interim(frame, report, tmp_path / "interim")
    assert path.name == "era5_hourly.parquet"
    back = pd.read_parquet(path)
    assert len(back) == len(frame)
    assert isinstance(back["time_utc"].dtype, pd.DatetimeTZDtype)
    saved = json.loads((path.parent / "era5_hourly.json").read_text(encoding="utf-8"))
    assert saved["rows"] == report["rows"]
    assert saved["source"] == "era5"
