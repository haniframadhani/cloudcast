"""Tests for the Open-Meteo CSV parser (TASKS.md T1.1-T1.6)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from cloudcast.data.parse_openmeteo_csv import (
    Column,
    OpenMeteoParseError,
    availability,
    drop_empty_columns,
    parse_column,
    parse_openmeteo_csv,
    read_metadata,
    source_frame,
    split_hourly_daily,
    to_utc_index,
    validate_hourly_index,
)

FIXTURE = Path(__file__).parent / "fixtures" / "openmeteo_tiny.csv"
SAMPLE = Path(__file__).parents[1] / "data" / "raw" / "openmeteo_sample.csv"


@pytest.fixture
def parsed() -> tuple[dict, pd.DataFrame]:
    return parse_openmeteo_csv(FIXTURE)


def test_metadata(parsed: tuple[dict, pd.DataFrame]) -> None:
    metadata, _ = parsed
    assert metadata["latitude"] == pytest.approx(12.34)
    assert metadata["longitude"] == pytest.approx(56.78)
    assert metadata["elevation"] == pytest.approx(100.0)
    assert metadata["utc_offset_seconds"] == 3600
    assert metadata["timezone"] == "Etc/UTC"
    assert metadata["timezone_abbreviation"] == "UTC+1"


def test_read_metadata(parsed: tuple[dict, pd.DataFrame]) -> None:
    assert read_metadata(FIXTURE) == parsed[0]


def test_table_keeps_nan_and_both_blocks(parsed: tuple[dict, pd.DataFrame]) -> None:
    _, table = parsed
    assert len(table) == 3
    assert table.shape[1] == 8  # 5 hourly + 2 daily-only columns + time
    assert pd.isna(table["temperature_2m_era5 (°C)"].iloc[1])
    assert table["time"].iloc[2] == "2026-11-18"
    assert "weather_code_archive_best_match (wmo code)" in table.columns


def test_split_hourly_daily(parsed: tuple[dict, pd.DataFrame]) -> None:
    hourly, daily = split_hourly_daily(parsed[1])
    assert len(hourly) == 2
    assert len(daily) == 1
    assert hourly["time"].dtype.kind == "M"
    assert hourly["time"].iloc[0] == pd.Timestamp("2026-11-18 00:00")
    assert daily["time"].iloc[0] == pd.Timestamp("2026-11-18")
    assert "temperature_2m_mean_era5 (°C)" in daily.columns


def test_split_rejects_foreign_timestamp() -> None:
    table = pd.DataFrame({"time": ["2026-11-18T00:00", "18/11/2026"]})
    with pytest.raises(OpenMeteoParseError, match="unexpected timestamps"):
        split_hourly_daily(table)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("cloud_cover_low_era5 (%)", Column("cloud_cover_low", "era5", "%")),
        (
            "cloud_cover_low_ecmwf_ifs_analysis_long_window (%)",
            Column("cloud_cover_low", "ecmwf_ifs_analysis_long_window", "%"),
        ),
        (
            "cloud_cover_archive_best_match (%)",
            Column("cloud_cover", "archive_best_match", "%"),
        ),
        (
            "cloud_cover_low_spread_era5_ensemble (%)",
            Column("cloud_cover_low_spread", "era5_ensemble", "%"),
        ),
        ("soil_moisture_0_to_7cm_era5 (m³/m³)", Column("soil_moisture_0_to_7cm", "era5", "m³/m³")),
        ("is_day_era5 ()", Column("is_day", "era5", "")),
        ("wind_direction_10m_era5 (°)", Column("wind_direction_10m", "era5", "°")),
        ("albedo_era5 (undefined)", Column("albedo", "era5", "undefined")),
        (
            "sunrise_archive_best_match (iso8601)",
            Column("sunrise", "archive_best_match", "iso8601"),
        ),
    ],
)
def test_parse_column(name: str, expected: Column) -> None:
    assert parse_column(name) == expected


def test_parse_column_rejects_unknown_source() -> None:
    with pytest.raises(OpenMeteoParseError, match="cannot parse column"):
        parse_column("cloud_cover_gfs (%)")


def test_drop_empty_columns(parsed: tuple[dict, pd.DataFrame]) -> None:
    hourly, _ = split_hourly_daily(parsed[1])
    kept = drop_empty_columns(hourly)
    assert "snowfall_era5_land (cm)" not in kept.columns
    assert "cloud_cover_era5 (%)" in kept.columns
    assert "time" in kept.columns

    frame = pd.DataFrame({"time": [1, 2], "empty": [None, None], "full": [1.0, 2.0]})
    assert drop_empty_columns(frame).columns.tolist() == ["time", "full"]


def test_source_frame(parsed: tuple[dict, pd.DataFrame]) -> None:
    era5 = source_frame(parsed[1], "era5")
    assert list(era5.columns) == [
        "time",
        "cloud_cover",
        "cloud_cover_low",
        "temperature_2m",
        "temperature_2m_mean",
    ]
    best = source_frame(parsed[1], "archive_best_match")
    assert list(best.columns) == ["time", "cloud_cover", "weather_code"]
    assert source_frame(parsed[1], "era5_land").columns.tolist() == ["time"]


def test_source_frame_rejects_unknown_source(parsed: tuple[dict, pd.DataFrame]) -> None:
    with pytest.raises(OpenMeteoParseError, match="unknown source"):
        source_frame(parsed[1], "nope")


def test_availability(parsed: tuple[dict, pd.DataFrame]) -> None:
    counts = availability(parsed[1], variables=("cloud_cover",))
    assert counts.loc["era5", "cloud_cover"] == 2
    assert counts.loc["archive_best_match", "cloud_cover"] == 2
    assert "era5_land" not in counts.index  # every era5_land column is empty


def test_to_utc_index(parsed: tuple[dict, pd.DataFrame]) -> None:
    hourly, _ = split_hourly_daily(parsed[1])
    frame = to_utc_index(hourly, parsed[0]["utc_offset_seconds"])
    assert frame.index.tz is not None
    assert str(frame.index.tz) == "UTC"
    assert frame.index[0] == pd.Timestamp("2026-11-17 23:00", tz="UTC")
    assert "time" not in frame.columns
    validate_hourly_index(frame.index)


def test_validate_hourly_index_rejects_gap_and_duplicates() -> None:
    gap = pd.date_range("2026-11-18 00:00", periods=3, freq="h", tz="UTC").delete(1)
    with pytest.raises(OpenMeteoParseError, match="not hourly"):
        validate_hourly_index(gap)
    duplicated = pd.DatetimeIndex(["2026-11-18 00:00Z", "2026-11-18 00:00Z"])
    with pytest.raises(OpenMeteoParseError, match="duplicate"):
        validate_hourly_index(duplicated)


@pytest.mark.skipif(not SAMPLE.is_file(), reason="sample CSV not committed")
def test_sample_csv() -> None:
    metadata, table = parse_openmeteo_csv(SAMPLE)
    hourly, daily = split_hourly_daily(table)
    assert hourly.shape == (48, 326)  # clean hourly table (all-NaN columns dropped)
    assert daily.shape == (2, 338)
    assert len(hourly) == 48
    assert len(daily) == 2

    frame = to_utc_index(hourly, metadata["utc_offset_seconds"])
    validate_hourly_index(frame.index)
    assert frame.index[0] == pd.Timestamp("2026-11-17 16:00", tz="UTC")

    # Sanity values from DATA_SPEC.md §7 (2026-11-18 00:00 local).
    assert frame["temperature_2m_archive_best_match (°C)"].iloc[0] == pytest.approx(28.4)
    assert frame["cloud_cover_archive_best_match (%)"].iloc[0] == pytest.approx(71)
    assert frame["cloud_cover_low_archive_best_match (%)"].iloc[0] == pytest.approx(7)
    assert frame["cloud_cover_mid_archive_best_match (%)"].iloc[0] == pytest.approx(7)
    assert frame["cloud_cover_high_archive_best_match (%)"].iloc[0] == pytest.approx(67)
