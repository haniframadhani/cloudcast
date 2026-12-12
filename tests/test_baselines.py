"""Tests for baseline forecasters (TASKS.md T3.3, EVALUATION.md §2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cloudcast.models.baselines import climatology, diurnal_persistence, persistence


@pytest.fixture
def series() -> pd.Series:
    index = pd.date_range("2021-01-01", "2021-01-14 23:00", freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    return pd.Series(rng.uniform(0, 100, len(index)), index=index, name="cloud_cover")


def _want() -> pd.DatetimeIndex:
    return pd.date_range("2021-01-08", "2021-01-14 23:00", freq="h", tz="UTC")


def test_persistence_reads_value_at_issue_time(series: pd.Series) -> None:
    want = _want()
    out = persistence(series, [1], want)
    # pred at target t should equal y(t-1), the previous observation
    expected = series.reindex(want - pd.Timedelta(hours=1)).to_numpy()
    assert np.allclose(out["h_1"].to_numpy(), expected, equal_nan=True)
    assert ((out >= 0) & (out <= 100)).all().all()


def test_diurnal_reads_yesterday_value(series: pd.Series) -> None:
    want = _want()
    out = diurnal_persistence(series, [12, 24], want)
    expected_24 = series.reindex(want - pd.Timedelta(hours=24)).to_numpy()
    assert np.allclose(out["h_24"].to_numpy(), expected_24, equal_nan=True)
    # h_12 uses the same yesterday-24h value (back_hours=24 regardless of h)
    assert np.allclose(out["h_12"].to_numpy(), expected_24, equal_nan=True)


def test_diurnal_rejects_horizon_over_24(series: pd.Series) -> None:
    with pytest.raises(ValueError, match="<= 24"):
        diurnal_persistence(series, [25], _want())


def test_climatology_uses_local_hour_month_only(series: pd.Series) -> None:
    train = pd.date_range("2021-01-01", "2021-01-07 23:00", freq="h", tz="UTC")
    want = _want()
    out = climatology(series, [1, 3], want, train, timezone="UTC")
    table = series.reindex(train).groupby([train.hour, train.month]).mean()
    expected = [float(table.get((ts.hour, ts.month))) for ts in want]
    assert np.allclose(out["h_1"].to_numpy(), expected)
    # same climatology value at every horizon (it's constant per timestamp)
    assert np.allclose(out["h_1"].to_numpy(), out["h_3"].to_numpy())


def test_climatology_skips_missing_train(series: pd.Series) -> None:
    train = pd.date_range("2021-01-01", "2021-01-07 23:00", freq="h", tz="UTC")
    want = pd.date_range("2021-01-08", "2021-01-08 02:00", freq="h", tz="UTC")
    out = climatology(series, [1], want, train, timezone="UTC")
    assert out["h_1"].notna().all()
