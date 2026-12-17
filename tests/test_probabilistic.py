"""Probabilistic frame helpers, metric blocks, Markdown and plots (T6.3)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cloudcast.models.dependencies import MissingDependencyError
from cloudcast.probabilistic import (
    attach_classification,
    attach_quantiles,
    probabilistic_block,
    probabilistic_markdown_lines,
    probability_column,
    quantile_columns,
)
from cloudcast.utils.plots import generate_calibration_plots


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "y_true": [10.0, 60.0, 95.0],
            "horizon_h": [1, 1, 2],
            "y_pred": [12.0, 55.0, 90.0],
        }
    )


def test_attach_quantiles_creates_columns_and_validates() -> None:
    frame = _frame()
    levels = (0.1, 0.5, 0.9)
    q = np.array([[5.0, 12.0, 20.0], [45.0, 55.0, 70.0], [80.0, 90.0, 99.0]])
    out = attach_quantiles(frame, q, levels)
    assert quantile_columns(levels) == ["y_q10", "y_q50", "y_q90"]
    assert out["y_q50"].tolist() == [12.0, 55.0, 90.0]
    assert "y_q10" not in frame.columns
    with pytest.raises(ValueError, match="shape"):
        attach_quantiles(frame, q[:, :2], levels)
    with pytest.raises(ValueError, match="align"):
        attach_quantiles(frame, q[:2], levels)


def test_attach_classification_creates_probabilities_and_class_prediction() -> None:
    frame = _frame()
    probs = np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.6, 0.2, 0.1], [0.0, 0.0, 0.2, 0.8]])
    out = attach_classification(frame, probs)
    assert [probability_column(label) for label in ("clear", "partly", "mostly", "overcast")] == [
        "y_prob_clear",
        "y_prob_partly",
        "y_prob_mostly",
        "y_prob_overcast",
    ]
    assert out["y_prob_clear"].tolist() == [0.7, 0.1, 0.0]
    assert out["y_class_pred"].tolist() == ["clear", "partly", "overcast"]
    with pytest.raises(ValueError, match="shape"):
        attach_classification(frame, probs[:, :2])


def test_probabilistic_blocks_quantile_and_classification() -> None:
    frame = _frame()
    levels = (0.1, 0.5, 0.9)
    q = np.array([[5.0, 12.0, 20.0], [45.0, 55.0, 70.0], [80.0, 90.0, 99.0]])
    quantile_frame = attach_quantiles(frame, q, levels)
    block = probabilistic_block(quantile_frame, "quantile", quantiles=levels)
    assert block is not None
    assert block["levels"] == list(levels)
    assert block["coverage_80"] == pytest.approx(1.0)
    assert block["crps"] is not None
    assert set(block["by_horizon"]) == {"1", "2"}
    assert block["by_horizon"]["1"]["n"] == 2

    probs = np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.2, 0.6, 0.1], [0.0, 0.0, 0.2, 0.8]])
    class_frame = attach_classification(frame, probs)
    class_block = probabilistic_block(class_frame, "classification")
    assert class_block is not None
    assert class_block["accuracy"] == pytest.approx(1.0)
    assert "reliability_top_label" in class_block
    assert set(class_block["by_horizon"]) == {"1", "2"}
    assert "accuracy" in class_block["by_horizon"]["1"]

    assert probabilistic_block(frame, "regression") is None
    with pytest.raises(ValueError, match="missing quantile columns"):
        probabilistic_block(frame, "quantile", quantiles=levels)
    with pytest.raises(ValueError, match="missing probability columns"):
        probabilistic_block(frame, "classification")
    with pytest.raises(ValueError, match="unknown task"):
        probabilistic_block(frame, "bogus")


def test_probabilistic_markdown_lines_include_headlines() -> None:
    frame = _frame()
    levels = (0.1, 0.5, 0.9)
    q = np.array([[5.0, 12.0, 21.0], [45.0, 55.0, 70.0], [80.0, 90.0, 99.0]])
    q_block = probabilistic_block(attach_quantiles(frame, q, levels), "quantile", quantiles=levels)
    q_lines = probabilistic_markdown_lines("cloud_cover", "test", q_block, "quantile")
    joined = "\n".join(q_lines)
    assert "CRPS" in joined
    assert "80% coverage" in joined
    assert "q0.5" in joined

    probs = np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.6, 0.2, 0.1], [0.0, 0.0, 0.2, 0.8]])
    c_block = probabilistic_block(attach_classification(frame, probs), "classification")
    c_lines = probabilistic_markdown_lines("cloud_cover", "test", c_block, "classification")
    joined_c = "\n".join(c_lines)
    assert "accuracy" in joined_c
    assert "Brier" in joined_c
    assert "ECE" in joined_c
    assert "confusion" in joined_c


def _metrics_frame(task: str) -> dict:
    frame = _frame()
    if task == "quantile":
        levels = (0.1, 0.5, 0.9)
        q = np.array([[5.0, 12.0, 21.0], [45.0, 55.0, 70.0], [80.0, 90.0, 99.0]])
        prob = probabilistic_block(attach_quantiles(frame, q, levels), "quantile", quantiles=levels)
    else:
        probs = np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.6, 0.2, 0.1], [0.0, 0.0, 0.2, 0.8]])
        prob = probabilistic_block(attach_classification(frame, probs), "classification")
    return {
        "target_metrics": {
            "cloud_cover": {
                "test": {
                    "overall": {"mae": 1.0},
                    "probabilistic": prob,
                }
            }
        }
    }


def test_generate_plots_requires_matplotlib_only_for_probabilistic_tasks(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    assert generate_calibration_plots(_metrics_frame("quantile"), tmp_path, "regression") == []
    with pytest.raises(MissingDependencyError, match="matplotlib is required"):
        generate_calibration_plots(_metrics_frame("quantile"), tmp_path / "q", "quantile")
    with pytest.raises(MissingDependencyError, match="matplotlib is required"):
        generate_calibration_plots(
            _metrics_frame("classification"), tmp_path / "c", "classification"
        )


def test_generate_plots_writes_expected_files_when_matplotlib_available(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    q_paths = generate_calibration_plots(_metrics_frame("quantile"), tmp_path / "q", "quantile")
    assert {path.name for path in q_paths} == {
        "test_cloud_cover_quantile_calibration.png",
        "test_cloud_cover_coverage_80_by_horizon.png",
    }
    assert all(path.is_file() for path in q_paths)
    c_paths = generate_calibration_plots(
        _metrics_frame("classification"), tmp_path / "c", "classification"
    )
    assert {path.name for path in c_paths} == {
        "test_cloud_cover_reliability_top_label.png",
        "test_cloud_cover_reliability_per_class.png",
    }
    assert all(path.is_file() for path in c_paths)
