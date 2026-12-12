"""Tests for chronological splits and walk-forward folds (TASKS.md T3.1)."""

from __future__ import annotations

import pandas as pd
import pytest

from cloudcast.models.split import chronological_split, walk_forward_folds


@pytest.fixture
def hourly() -> pd.DatetimeIndex:
    return pd.date_range("2016-01-01", "2021-12-31 23:00", freq="h", tz="UTC")


def test_split_is_chronological_disjoint(hourly: pd.DatetimeIndex) -> None:
    split = chronological_split(hourly, val_years=2, test_years=2, purge_gap_h=192)
    # train < val < test and no overlap
    assert split.train.max() < split.val.min()
    assert split.val.max() < split.test.min()
    # 2016-2021: test = 2020-2021, val = 2018-2019, train = 2016-2017 minus the gap
    assert split.test.min() == pd.Timestamp("2020-01-01", tz="UTC")
    assert split.val.min() == pd.Timestamp("2018-01-01", tz="UTC")
    assert split.train[-1] < split.val.min() - pd.Timedelta(hours=192)
    assert split.val.max() < split.test.min() - pd.Timedelta(hours=192)


def test_split_gap_sizes(hourly: pd.DatetimeIndex) -> None:
    split = chronological_split(hourly, val_years=2, test_years=2, purge_gap_h=0)
    # without a gap, val ends at the last hour before test start
    assert split.val.max() == split.test.min() - pd.Timedelta(hours=1)
    assert split.test.min() == pd.Timestamp("2020-01-01", tz="UTC")
    assert split.val.min() == pd.Timestamp("2018-01-01", tz="UTC")


def test_split_requires_enough_history() -> None:
    short = pd.date_range("2021-01-01", "2022-01-01", freq="h", tz="UTC")
    with pytest.raises(ValueError, match="empty"):
        chronological_split(short, val_years=2, test_years=2)


def test_walk_forward_folds_expand_train(hourly: pd.DatetimeIndex) -> None:
    folds = list(walk_forward_folds(hourly, n_folds=3, fold_years=1, purge_gap_h=192))
    assert len(folds) == 3
    train_sizes = [len(train) for train, _ in folds]
    assert train_sizes == sorted(train_sizes)
    last_val_end = folds[-1][1].max()
    assert all(val.max() <= last_val_end for _, val in folds)


def test_split_timezones_normalised_to_utc() -> None:
    index = pd.date_range("2016-01-01", "2021-12-31 23:00", freq="h", tz="Asia/Singapore")
    split = chronological_split(index)
    assert str(split.train.tz) == "UTC"
