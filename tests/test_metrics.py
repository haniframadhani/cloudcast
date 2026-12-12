"""Tests for forecast metrics (TASKS.md T3.2, EVALUATION.md §3-§5)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cloudcast.utils.metrics import (
    bias,
    empirical_coverage,
    mae,
    multiclass_brier,
    per_horizon_report,
    pinball,
    rmse,
    skill_score,
    slice_report,
)


def test_point_metrics_are_correct_manually() -> None:
    a = np.array([10.0, 20.0, 30.0])
    f = np.array([12.0, 18.0, 25.0])
    assert mae(a, f) == pytest.approx((2 + 2 + 5) / 3)
    assert rmse(a, f) == pytest.approx(np.sqrt((4 + 4 + 25) / 3))
    assert bias(a, f) == pytest.approx(-5 / 3)  # mean(f - a)


def test_skill_score_positive_when_better() -> None:
    a = np.array([1.0, 2.0, 3.0, 4.0])
    good = a * 0.9
    bad = a * 2.0
    assert skill_score(a, good, bad) > 0.2
    assert skill_score(a, bad, good) < 0


def test_multiclass_brier_for_onehot() -> None:
    actual = np.array([3.0, 90.0, 95.0])
    perfect = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 1]], dtype=float)
    assert multiclass_brier(actual, perfect) == pytest.approx(0.0)


def test_pinball_and_coverage() -> None:
    a = np.array([5.0, 5.0, 5.0])
    assert pinball(a, np.array([4.0, 4.0, 4.0]), 0.5) == pytest.approx(0.5)
    assert empirical_coverage(a, np.array([0.0, 0.0, 0.0]), np.array([10.0, 10.0, 10.0])) == 1.0
    assert empirical_coverage(a, np.array([6.0, 6.0, 6.0]), np.array([8.0, 8.0, 8.0])) == 0.0


def test_per_horizon_report_and_slices() -> None:
    index = pd.date_range("2021-01-01", "2021-01-02 05:00", freq="h", tz="UTC")
    y = pd.Series(np.arange(len(index), dtype=float), index=index)
    preds = pd.DataFrame({"h_1": y + 1, "h_24": y + 100}, index=index)
    report = per_horizon_report(preds, y)
    assert set(report["horizon_h"]) == {1, 24}
    slices = slice_report(preds, y, timezone="UTC")
    assert {"hour", "season", "month", "year"} <= set(slices)
    assert not slices["season"].empty
