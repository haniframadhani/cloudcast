"""Probabilistic prediction-frame and metric helpers (TASKS.md Phase 6).

The helpers in this module are pure functions: they attach quantile/probability
columns to the Phase 4 prediction-frame shape, compute the per-split
``"probabilistic"`` metrics block, and render human-readable Markdown lines.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from cloudcast.utils.metrics import (
    CLASS_BINS,
    CLASS_LABELS,
    classification_summary,
    level_key,
    quantile_calibration_summary,
    quantile_column,
)

TASK_QUANTILE = "quantile"
TASK_CLASSIFICATION = "classification"


def quantile_columns(levels: Sequence[float]) -> list[str]:
    """Column names for every requested quantile level, in level order."""
    return [quantile_column(level) for level in levels]


def probability_column(label: str) -> str:
    """Column name for one predicted class probability."""
    return f"y_prob_{label}"


def attach_quantiles(
    frame: pd.DataFrame,
    quantile_predictions,
    levels: Sequence[float],
) -> pd.DataFrame:
    """Attach ``y_q<level>`` columns to a copy of ``frame``."""
    q = np.asarray(quantile_predictions, dtype=float)
    if q.ndim != 2 or q.shape[1] != len(levels):
        raise ValueError(f"quantile_predictions must have shape (n, {len(levels)}), got {q.shape}")
    if len(q) != len(frame):
        raise ValueError("quantile_predictions must align with the prediction frame")
    result = frame.copy()
    for index, column in enumerate(quantile_columns(levels)):
        result[column] = q[:, index]
    return result


def attach_classification(
    frame: pd.DataFrame,
    probabilities,
    *,
    labels: Sequence[str] = CLASS_LABELS,
) -> pd.DataFrame:
    """Attach ``y_prob_<label>`` and ``y_class_pred`` columns to a copy."""
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 2 or p.shape[1] != len(labels):
        raise ValueError(f"probabilities must have shape (n, {len(labels)}), got {p.shape}")
    if len(p) != len(frame):
        raise ValueError("probabilities must align with the prediction frame")
    result = frame.copy()
    for index, label in enumerate(labels):
        result[probability_column(label)] = p[:, index]
    result["y_class_pred"] = np.asarray(labels, dtype=object)[np.argmax(p, axis=1)]
    return result


def _by_horizon_quantile(
    frame: pd.DataFrame,
    levels: Sequence[float],
    columns: Sequence[str],
    bins: Sequence[float],
) -> dict[str, dict[str, Any]]:
    del bins
    if "horizon_h" not in frame.columns:
        return {}
    by_horizon: dict[str, dict[str, Any]] = {}
    for horizon, group in frame.groupby("horizon_h", sort=True):
        if group.empty:
            continue
        summary = quantile_calibration_summary(
            group["y_true"].to_numpy(dtype=float),
            group[list(columns)].to_numpy(dtype=float),
            levels,
        )
        by_horizon[str(int(horizon))] = summary
    return by_horizon


def probabilistic_block(
    frame: pd.DataFrame,
    task: str,
    *,
    quantiles: Sequence[float] = (),
    bins: Sequence[float] = CLASS_BINS,
    labels: Sequence[str] = CLASS_LABELS,
    include_curves: bool = True,
) -> dict[str, Any] | None:
    """Build the per-split probabilistic metrics block for one target frame."""
    if frame.empty:
        return None
    if task == TASK_QUANTILE:
        if not quantiles:
            raise ValueError("quantiles are required for a quantile probabilistic block")
        columns = quantile_columns(quantiles)
        missing = [column for column in columns if column not in frame.columns]
        if missing:
            raise ValueError(f"prediction frame is missing quantile columns: {missing}")
        summary = quantile_calibration_summary(
            frame["y_true"].to_numpy(dtype=float),
            frame[columns].to_numpy(dtype=float),
            quantiles,
        )
        summary["by_horizon"] = _by_horizon_quantile(frame, quantiles, columns, bins)
        return summary
    if task == TASK_CLASSIFICATION:
        columns = [probability_column(label) for label in labels]
        missing = [column for column in columns if column not in frame.columns]
        if missing:
            raise ValueError(f"prediction frame is missing probability columns: {missing}")
        summary = classification_summary(
            frame["y_true"].to_numpy(dtype=float),
            frame[columns].to_numpy(dtype=float),
            bins=bins,
            include_curves=include_curves,
        )
        summary["class_labels"] = list(labels)
        if "horizon_h" in frame.columns and include_curves:
            by_horizon: dict[str, dict[str, Any]] = {}
            for horizon, group in frame.groupby("horizon_h", sort=True):
                if group.empty:
                    continue
                by_horizon[str(int(horizon))] = classification_summary(
                    group["y_true"].to_numpy(dtype=float),
                    group[columns].to_numpy(dtype=float),
                    bins=bins,
                    include_curves=False,
                )
            summary["by_horizon"] = by_horizon
        return summary
    if task == "regression" or task == "none":
        return None
    raise ValueError(f"unknown task {task!r}")


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(number):
        return "n/a"
    return f"{number:.{digits}f}"


def probabilistic_markdown_lines(
    target: str,
    split_name: str,
    block: dict[str, Any],
    task: str,
) -> list[str]:
    """Render short Markdown lines for one target/split probabilistic block."""
    lines: list[str] = []
    if task == TASK_QUANTILE:
        levels = block.get("levels", [])
        pinball = block.get("pinball", {})
        pinball_text = ", ".join(
            f"q{level_key(level)} {_fmt(pinball.get(level_key(level)))}" for level in levels
        )
        lines.append(
            f"  - Probabilistic `{target}` ({split_name}): CRPS {_fmt(block.get('crps'))}"
            f" · pinball [{pinball_text}]"
        )
        coverage = block.get("coverage_by_level", {})
        coverage_text = ", ".join(
            f"q{level_key(level)} {_fmt(coverage.get(level_key(level)))}" for level in levels
        )
        lines.append(
            f"    - 80% coverage {_fmt(block.get('coverage_80'))} (target 0.80, ±0.05)"
            f" · mean width 80% {_fmt(block.get('mean_width_80'))}"
            f" · coverage by level [{coverage_text}]"
        )
        return lines
    if task == TASK_CLASSIFICATION:
        lines.append(
            f"  - Classification `{target}` ({split_name}): accuracy "
            f"{_fmt(block.get('accuracy'))} · macro-F1 {_fmt(block.get('macro_f1'))} "
            f"· Brier {_fmt(block.get('brier'))} · log loss {_fmt(block.get('log_loss'))} "
            f"· ECE {_fmt(block.get('ece'))}"
        )
        matrix = block.get("confusion_matrix")
        labels = block.get("labels") or block.get("class_labels")
        if matrix and labels:
            lines.append(f"    - confusion rows={list(labels)} cols={list(labels)}: {matrix}")
        return lines
    return lines
