"""Chronological train/validation/test splits with a purge gap.

All time is UTC internally (AGENTS.md rule 7). Splits are contiguous ranges of
a single hourly index; the ``purge_gap`` (hours) is dropped between train and
val and between val and test so that no feature/lag leaks across the boundary
(AGENTS.md rule 2, EVALUATION.md §1). Walk-forward folds expand the training
window by one year per fold, keeping the same gap.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import pandas as pd

# EVALUATION.md §1: purge gap >= max horizon + max lag; the default gap is
# derived from configs/features.yaml (max horizon 24 + max lag 168 = 192 h).
DEFAULT_PURGE_GAP_H = 192


@dataclass(frozen=True)
class Split:
    """Three contiguous UTC ranges of an hourly index, with boundaries to UTC."""

    train: pd.DatetimeIndex
    val: pd.DatetimeIndex
    test: pd.DatetimeIndex

    def boundaries(self) -> dict[str, str]:
        """ISO boundaries of each split, for logging/configs."""

        def _rng(idx: pd.DatetimeIndex) -> str:
            return f"{idx.min().isoformat()} .. {idx.max().isoformat()}"

        return {"train": _rng(self.train), "val": _rng(self.val), "test": _rng(self.test)}


def _last_complete_year(index: pd.DatetimeIndex) -> int:
    """The most recent year with every hour present in ``index`` (UTC)."""
    if index.empty:
        raise ValueError("index is empty")
    min_year = int(index.year.min())
    for year in range(int(index.year.max()), min_year - 1, -1):
        hours = int(
            (pd.Timestamp(year + 1, 1, 1) - pd.Timestamp(year, 1, 1)) / pd.Timedelta(hours=1)
        )
        if int((index.year == year).sum()) == hours:
            return year
    raise ValueError("index contains no complete calendar year")


def chronological_split(
    index: pd.DatetimeIndex,
    val_years: int = 2,
    test_years: int = 2,
    purge_gap_h: int = DEFAULT_PURGE_GAP_H,
) -> Split:
    """Split ``index`` (UTC hourly) into train/val/test by complete calendar years.

    Test = last ``test_years`` complete years; val = the ``val_years`` years
    before it; train = everything earlier. A ``purge_gap_h`` window is removed
    at the train→val and val→test boundaries. Years are measured on the UTC
    index; local-time year grouping is only for climatology features, not splits.
    """
    if val_years < 1 or test_years < 1:
        raise ValueError("val_years and test_years must be >= 1")
    if purge_gap_h < 0:
        raise ValueError("purge_gap_h must be >= 0")
    index = pd.DatetimeIndex(index)
    if not index.is_monotonic_increasing:
        index = pd.DatetimeIndex(sorted(index))
    if index.tz is None:
        index = index.tz_localize("UTC")
    elif str(index.tz) != "UTC":
        index = index.tz_convert("UTC")

    last_full = _last_complete_year(index)
    test_start = pd.Timestamp(last_full - test_years + 1, 1, 1, tz="UTC")
    val_start = test_start - pd.DateOffset(years=val_years)
    train_end = val_start - pd.Timedelta(hours=purge_gap_h)
    val_end = test_start - pd.Timedelta(hours=purge_gap_h)

    train = index[index < train_end]
    val = index[(index >= val_start) & (index < val_end)]
    test = index[index >= test_start]
    if train.empty or val.empty or test.empty:
        raise ValueError(
            f"split produced an empty range: train={len(train)} val={len(val)} test={len(test)}; "
            f"need more history than {val_years + test_years} complete years plus a gap"
        )
    return Split(train=train, val=val, test=test)


def walk_forward_folds(
    index: pd.DatetimeIndex,
    *,
    n_folds: int = 5,
    fold_years: int = 1,
    purge_gap_h: int = DEFAULT_PURGE_GAP_H,
) -> Iterator[tuple[pd.DatetimeIndex, pd.DatetimeIndex]]:
    """Yield ``(train, val)`` expanding-window folds over the tail of ``index``.

    The last ``n_folds * fold_years`` years of complete history become the
    validation folds, oldest first. Each next fold's training window expands by
    ``fold_years`` (so later folds train on more data) with a ``purge_gap_h``
    gap before the fold start. Intended for model selection, not the test set.
    """
    if n_folds < 1:
        raise ValueError("n_folds must be >= 1")
    if fold_years < 1:
        raise ValueError("fold_years must be >= 1")
    if purge_gap_h < 0:
        raise ValueError("purge_gap_h must be >= 0")
    index = pd.DatetimeIndex(index)
    if not index.is_monotonic_increasing:
        index = pd.DatetimeIndex(sorted(index))
    if index.tz is None:
        index = index.tz_localize("UTC")
    elif str(index.tz) != "UTC":
        index = index.tz_convert("UTC")

    last_full = _last_complete_year(index)
    for fold in range(n_folds):
        # oldest fold first so the training window expands across folds
        val_end_year = last_full - (n_folds - 1 - fold) * fold_years
        val_start_year = val_end_year - fold_years + 1
        val_start = pd.Timestamp(val_start_year, 1, 1, tz="UTC")
        val_end = pd.Timestamp(val_end_year + 1, 1, 1, tz="UTC")
        train_end = val_start - pd.Timedelta(hours=purge_gap_h)
        train = index[index < train_end]
        val = index[(index >= val_start) & (index < val_end)]
        if train.empty or val.empty:
            continue
        yield train, val
