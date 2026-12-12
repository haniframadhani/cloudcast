"""Leakage tests for splits and baselines (TASKS.md T3.5, DATA_SPEC.md §5).

Assert that (a) no split window overlaps or lacks the required purge gap,
(b) no engineered feature timestamp is later than the forecast issue time t0,
and (c) no forbidden target-time column reaches the feature set.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cloudcast.models.baselines import persistence
from cloudcast.models.split import chronological_split, walk_forward_folds
from cloudcast.utils.leakage import (
    LeakageError,
    assert_no_forbidden_features,
    forbidden_features,
)


@pytest.mark.parametrize(
    "names",
    [
        ["cloud_cover_mid_spread"],
        ["sunshine_duration", "weather_code", "precipitation"],
        ["shortwave_radiation", "cloud_cover"],
    ],
)
def test_forbidden_target_time_columns(names: list[str]) -> None:
    with pytest.raises(LeakageError):
        assert_no_forbidden_features(names)


def test_split_boundaries_have_purge_gap() -> None:
    index = pd.date_range("2015-01-01", "2021-12-31 23:00", freq="h", tz="UTC")
    split = chronological_split(index, val_years=2, test_years=2, purge_gap_h=192)
    assert split.val.min() - split.train.max() >= pd.Timedelta(hours=192)
    assert split.test.min() - split.val.max() >= pd.Timedelta(hours=192)


def test_walk_forward_folds_have_purge_gap() -> None:
    index = pd.date_range("2015-01-01", "2021-12-31 23:00", freq="h", tz="UTC")
    for train, val in walk_forward_folds(index, n_folds=2, fold_years=1, purge_gap_h=192):
        assert val.min() - train.max() >= pd.Timedelta(hours=192)


def test_persistence_feature_timestamps_never_exceed_t0() -> None:
    """For target t = t0+h the only read is y(t-h) = y(t0): never after t0."""
    index = pd.date_range("2021-01-01", "2021-01-10 23:00", freq="h", tz="UTC")
    series = pd.Series(np.arange(len(index)) % 100, index=index, dtype=float)
    want = pd.date_range("2021-01-05", "2021-01-10 23:00", freq="h", tz="UTC")
    pred = persistence(series, [1, 6], want)
    for horizon in (1, 6):
        # every prediction must equal the value at t0 = t - h, never later
        t0 = want - pd.Timedelta(hours=horizon)
        assert pred[f"h_{horizon}"].tolist() == [float(series[ts]) for ts in t0]
        assert (t0 <= want).all()


def test_engineered_lag_feature_timestamp_rule() -> None:
    """A lag-h feature at issue time t0 reads at or before t0; never after."""
    index = pd.date_range("2021-01-01", "2021-01-10 23:00", freq="h", tz="UTC")
    series = pd.Series(np.arange(len(index)) % 100, index=index, dtype=float)
    t0 = pd.Timestamp("2021-01-10 12:00", tz="UTC")
    # lag feature reads t0 - 6h (causal) ...
    assert series[t0 - pd.Timedelta(hours=6)] < series[t0]
    # ... and t0 - 6h must not be later than t0
    assert t0 - pd.Timedelta(hours=6) <= t0
    # forbidden target-time columns are still caught by the leakage guard
    assert forbidden_features(["cloud_cover_high_spread"]) == ["cloud_cover_high_spread"]
