"""Tests for the reusable full-history EDA helpers (TASKS.md T2.6)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cloudcast.data.eda import (
    autocorrelation,
    cloud_class_counts,
    diurnal_monthly_means,
    monthly_anomalies,
    monthly_climatology,
    yearly_means,
)


@pytest.fixture
def frame() -> pd.DataFrame:
    index = pd.date_range("2020-01-01", "2021-12-31 23:00", freq="h", tz="UTC")
    # A pure 24 h cycle: mean 50, amplitude 20, maximum at 06:00 and 18:00 local.
    values = 50.0 + 20.0 * np.sin(2.0 * np.pi * index.hour / 24.0)
    return pd.DataFrame({"time_utc": index, "cloud_cover": values})


def test_monthly_climatology_has_every_month(frame: pd.DataFrame) -> None:
    table = monthly_climatology(frame, "cloud_cover", "Etc/UTC")
    assert list(table.index) == list(range(1, 13))
    assert list(table.columns) == ["mean", "std", "count"]
    assert table["mean"].round(6).nunique() == 1
    assert table["mean"].iloc[0] == pytest.approx(50.0, abs=1e-6)


def test_diurnal_monthly_means_shape_and_phase(frame: pd.DataFrame) -> None:
    table = diurnal_monthly_means(frame, "cloud_cover", "Etc/UTC")
    assert table.shape == (12, 24)
    assert table.loc[1, 6] == pytest.approx(70.0, abs=1e-6)
    assert table.loc[1, 18] == pytest.approx(30.0, abs=1e-6)
    assert table.loc[1, 0] == pytest.approx(50.0, abs=1e-6)


def test_autocorrelation_of_a_daily_cycle(frame: pd.DataFrame) -> None:
    table = autocorrelation(frame, "cloud_cover", [1, 12, 24])
    assert table["lag_h"].tolist() == [1, 12, 24]
    assert table.loc[table["lag_h"] == 24, "acf"].item() == pytest.approx(1.0, abs=1e-6)
    assert table.loc[table["lag_h"] == 12, "acf"].item() == pytest.approx(-1.0, abs=1e-6)
    assert (table["pairs"] > 0).all()


def test_cloud_class_counts_follow_evaluation_bins() -> None:
    frame = pd.DataFrame({"cloud_cover": [0.0, 25.0, 50.0, 100.0]})
    table = cloud_class_counts(frame)
    assert table["class"].tolist() == ["clear", "partly", "mostly", "overcast"]
    assert table["count"].tolist() == [1, 1, 1, 1]
    assert table["percent"].tolist() == [25.0, 25.0, 25.0, 25.0]


def test_monthly_anomalies_are_zero_for_a_stable_cycle(frame: pd.DataFrame) -> None:
    table = monthly_anomalies(frame, "cloud_cover", "Etc/UTC")
    assert table.shape == (2, 12)  # 2020 and 2021
    assert np.nanmax(np.abs(table.to_numpy())) < 1e-6


def test_yearly_means_returns_one_value_per_year(frame: pd.DataFrame) -> None:
    values = yearly_means(frame, "cloud_cover", "Etc/UTC")
    assert list(values.index) == [2020, 2021]
    assert values.round(6).tolist() == [50.0, 50.0]


def test_functions_reject_naive_timestamps() -> None:
    frame = pd.DataFrame(
        {"time_utc": pd.date_range("2020-01-01", periods=24, freq="h"), "cloud_cover": 1.0}
    )
    with pytest.raises(ValueError, match="timezone-aware"):
        monthly_climatology(frame, "cloud_cover", "Etc/UTC")
