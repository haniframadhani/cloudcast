"""Quantile and classification metrics (EVALUATION.md §4-§5)."""

from __future__ import annotations

import numpy as np
import pytest

from cloudcast.utils.metrics import (
    CLASS_BINS,
    CLASS_LABELS,
    class_midpoints,
    classification_summary,
    cloud_class_index,
    confusion_matrix,
    crps_from_quantiles,
    expected_value_from_probabilities,
    level_key,
    macro_f1,
    multiclass_log_loss,
    multiclass_log_loss_classes,
    quantile_calibration_summary,
    quantile_column,
    reliability_per_class,
    reliability_top_label,
)


def test_quantile_helpers_and_crps() -> None:
    assert level_key(0.1) == "0.1"
    assert quantile_column(0.1) == "y_q10"
    assert quantile_column(0.5) == "y_q50"
    assert quantile_column(0.9) == "y_q90"
    actual = np.array([5.0])
    q = np.array([[4.0, 5.0, 6.0]])
    levels = (0.1, 0.5, 0.9)
    expected = 2.0 * (0.1 + 0.0 + 0.1) / 3.0
    assert crps_from_quantiles(actual, q, levels) == pytest.approx(expected)
    with pytest.raises(ValueError, match="shape"):
        crps_from_quantiles(actual, np.array([4.0, 5.0, 6.0]), levels)
    with pytest.raises(ValueError, match="strictly increasing"):
        crps_from_quantiles(actual, q, (0.5, 0.1, 0.9))


def test_quantile_calibration_summary_and_empty_case() -> None:
    levels = (0.1, 0.5, 0.9)
    actual = np.array([5.0, 15.0])
    q = np.array([[0.0, 5.0, 10.0], [10.0, 15.0, 20.0]])
    summary = quantile_calibration_summary(actual, q, levels)
    assert summary["n"] == 2
    assert summary["pinball"]["0.1"] == pytest.approx(0.5)
    assert summary["pinball"]["0.5"] == pytest.approx(0.0)
    assert summary["pinball"]["0.9"] == pytest.approx(0.5)
    assert summary["crps"] == pytest.approx(2.0 / 3.0)
    assert summary["coverage_by_level"] == {"0.1": 0.0, "0.5": 1.0, "0.9": 1.0}
    assert summary["coverage_80"] == pytest.approx(1.0)
    assert summary["mean_width_80"] == pytest.approx(10.0)

    empty = quantile_calibration_summary(np.array([np.nan]), np.array([[1.0, 2.0, 3.0]]), levels)
    assert empty["n"] == 0
    assert empty["crps"] is None
    assert empty["coverage_80"] is None


def test_class_helpers_bins_midpoints_and_expected_value() -> None:
    assert class_midpoints(CLASS_BINS).tolist() == [12.5, 37.5, 68.75, 93.75]
    values = np.array([np.nan, 0.0, 24.9, 25.0, 49.9, 50.0, 87.4, 87.5, 100.0])
    assert cloud_class_index(values).tolist() == [-1, 0, 0, 1, 1, 2, 2, 3, 3]
    probs = np.array([[0.1, 0.2, 0.3, 0.4]])
    expected = 0.1 * 12.5 + 0.2 * 37.5 + 0.3 * 68.75 + 0.4 * 93.75
    assert expected_value_from_probabilities(probs).tolist() == pytest.approx([expected])


def test_classification_metrics_perfect_and_miscalibrated() -> None:
    actual = np.array([10.0, 30.0, 60.0, 95.0])
    probs = np.eye(4)
    summary = classification_summary(actual, probs)
    assert summary["accuracy"] == pytest.approx(1.0)
    assert summary["macro_f1"] == pytest.approx(1.0)
    assert summary["brier"] == pytest.approx(0.0)
    assert summary["log_loss"] == pytest.approx(0.0, abs=1e-9)
    assert summary["ece"] == pytest.approx(0.0)
    assert summary["labels"] == list(CLASS_LABELS)
    assert summary["confusion_matrix"] == [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]

    # Confident wrong class -> accuracy 0, Brier high, ECE large.
    bad = classification_summary(np.array([10.0]), np.array([[0.1, 0.9, 0.0, 0.0]]))
    assert bad["accuracy"] == pytest.approx(0.0)
    assert bad["macro_f1"] == pytest.approx(0.0)
    assert bad["brier"] == pytest.approx(1.62)
    assert bad["log_loss"] == pytest.approx(-np.log(0.1))
    assert bad["ece"] == pytest.approx(0.9)

    empty = classification_summary(np.array([np.nan]), np.array([[0.25] * 4]))
    assert empty["n"] == 0
    assert empty["accuracy"] is None


def test_reliability_and_classification_helpers() -> None:
    actual = np.array([10.0, 10.0, 60.0, 95.0])
    probs = np.array(
        [
            [0.9, 0.05, 0.03, 0.02],
            [0.4, 0.3, 0.2, 0.1],
            [0.1, 0.1, 0.7, 0.1],
            [0.05, 0.05, 0.1, 0.8],
        ]
    )
    top = reliability_top_label(actual, probs, n_bins=10)
    assert top["n"] == 4
    assert top["ece"] is not None and top["ece"] >= 0.0
    bins = top["bins"]
    assert len(bins) == 10
    assert bins[8]["count"] == 1  # confidence 0.8 -> [0.8, 0.9)
    assert bins[9]["count"] == 1  # confidence 0.9 -> [0.9, 1.0]
    per_class = reliability_per_class(actual, probs, n_bins=5)
    assert set(per_class) == set(CLASS_LABELS)
    assert len(per_class["clear"]) == 5

    assert multiclass_log_loss(actual, probs) == pytest.approx(
        multiclass_log_loss_classes(cloud_class_index(actual), probs)
    )
    label = np.array([0, 1, 2, 3])
    assert macro_f1(label, label, 4) == pytest.approx(1.0)
    assert macro_f1(np.array([0, 1]), np.array([0, 1]), 4) == pytest.approx(0.5)
    assert confusion_matrix(label, label, 4) == [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ]
    with pytest.raises(ValueError, match="n_bins"):
        reliability_top_label(actual, probs, n_bins=0)
