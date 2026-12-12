"""Tests for the by-year data-quality report (TASKS.md T2.5)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cloudcast.data.quality import (
    build_report,
    build_site_report,
    cloud_distribution,
    expected_range,
    missingness_by_year,
    range_checks,
    render_markdown,
    time_index_summary,
)


def _frame() -> pd.DataFrame:
    index = pd.date_range("2020-01-01", "2021-12-31 23:00", freq="h", tz="UTC")
    cloud = np.full(len(index), 50.0)
    cloud[:100] = 0.0
    cloud[100:200] = 100.0
    cloud[[5, 6]] = np.nan
    cloud[20] = 120.0  # out of physical range
    frame = pd.DataFrame(
        {
            "time_utc": index,
            "cloud_cover": cloud,
            "relative_humidity_2m": 60.0,
            "wind_speed_10m": 1.0,
        }
    )
    frame.loc[10, "relative_humidity_2m"] = 110.0
    return frame


def test_expected_range_rules() -> None:
    assert expected_range("cloud_cover_low") == (0.0, 100.0)
    assert expected_range("relative_humidity_2m") == (0.0, 100.0)
    assert expected_range("wind_speed_10m") == (0.0, None)
    assert expected_range("wind_direction_10m") == (0.0, 360.0)
    assert expected_range("pressure_msl") == (1.0, None)
    assert expected_range("temperature_2m") is None


def test_time_index_summary_is_continuous() -> None:
    summary = time_index_summary(_frame())
    assert summary["rows"] == (366 + 365) * 24
    assert summary["missing_hours"] == 0
    assert summary["duplicates"] == 0
    assert summary["monotonic"] is True


def test_missingness_by_year_counts_target_and_gaps() -> None:
    table, focus = missingness_by_year(_frame())
    assert focus == ["cloud_cover"]
    assert table.loc[2020, "rows"] == 366 * 24
    assert table.loc[2020, "cloud_cover"] == 2
    assert table.loc[2021, "cloud_cover"] == 0


def test_range_checks_flags_values() -> None:
    table = range_checks(_frame()).set_index("column")
    assert table.loc["cloud_cover", "out_of_range"] == 1
    assert table.loc["relative_humidity_2m", "out_of_range"] == 1
    assert table.loc["wind_speed_10m", "out_of_range"] == 0
    assert table.loc["cloud_cover", "max"] == 120.0


def test_cloud_distribution_bins_and_extremes() -> None:
    values = pd.Series([0.0, 25.0, 50.0, 100.0, np.nan])
    stats = cloud_distribution(values)
    assert stats["count"] == 4
    assert stats["missing"] == 1
    assert stats["exactly_zero_pct"] == 25.0
    assert stats["exactly_hundred_pct"] == 25.0
    assert [
        stats["classes"][label]["count"] for label in ("clear", "partly", "mostly", "overcast")
    ] == [
        1,
        1,
        1,
        1,
    ]


def test_report_markdown_has_all_sections() -> None:
    report = build_report(_frame(), "era5", "test_site")
    markdown = render_markdown(report)
    assert "# Data quality report — era5 — test_site" in markdown
    for heading in (
        "## Summary",
        "## Missingness by year",
        "## Missingness by column (overall)",
        "## Range checks",
        "## Source changes",
        "## Cloud-cover distribution",
        "## Notes",
    ):
        assert heading in markdown
    assert "Out-of-range values" in markdown
    assert "clear" in markdown and "overcast" in markdown


def test_build_site_report_writes_markdown_and_json(repo: Path) -> None:
    frame = _frame()
    interim = repo / "data" / "test_site" / "interim"
    interim.mkdir(parents=True)
    frame.to_parquet(interim / "era5_hourly.parquet", index=False)
    (interim / "era5_hourly.json").write_text(
        json.dumps({"files": ["chunk.csv"], "duplicates_dropped": 0, "clipped_counts": {}}),
        encoding="utf-8",
    )

    report, path = build_site_report("test_site", repo)
    assert path == interim / "era5_quality.md"
    assert path.is_file()
    assert path.with_suffix(".json").is_file()
    assert report["site_id"] == "test_site"
    assert report["clean_report"]["files"] == ["chunk.csv"]
