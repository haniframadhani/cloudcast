"""Probability calibration helpers for classification forecasts (T6.2).

Temperature scaling is fitted on validation probabilities only (never test):
``p_i -> p_i ** (1 / T) / sum_j p_j ** (1 / T)``. ``T > 1`` softens
overconfident probabilities; ``T < 1`` sharpens underconfident ones.
"""

from __future__ import annotations

import numpy as np

from cloudcast.utils.metrics import multiclass_log_loss_classes


def apply_temperature(probabilities, temperature: float) -> np.ndarray:
    """Apply temperature scaling to an ``(n, k)`` probability matrix."""
    if not np.isfinite(temperature) or float(temperature) <= 0.0:
        raise ValueError("temperature must be a finite number > 0")
    matrix = np.asarray(probabilities, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] < 2:
        raise ValueError("probabilities must be an (n, k) matrix with k >= 2")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("probabilities must be finite")
    clipped = np.clip(matrix, 1e-12, None)
    logs = np.log(clipped) / float(temperature)
    logs -= logs.max(axis=1, keepdims=True)
    powered = np.exp(logs)
    return powered / powered.sum(axis=1, keepdims=True)


def _grid_loss(probs: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    return multiclass_log_loss_classes(labels, apply_temperature(probs, temperature))


def fit_temperature(
    probabilities,
    labels,
    *,
    grid_min: float = 0.05,
    grid_max: float = 10.0,
    n_grid: int = 200,
) -> dict[str, float]:
    """Fit one temperature on validation data by minimizing log loss.

    Uses a deterministic log-spaced grid followed by two local refinements
    around the best point. Returns ``temperature`` plus before/after log loss.
    """
    if not 0.0 < float(grid_min) < float(grid_max):
        raise ValueError("grid_min and grid_max must satisfy 0 < grid_min < grid_max")
    if int(n_grid) < 1:
        raise ValueError("n_grid must be >= 1")
    probs = np.asarray(probabilities, dtype=float)
    y = np.asarray(labels, dtype=int)
    if probs.ndim != 2 or probs.shape[1] < 2 or len(y) != len(probs):
        raise ValueError("labels must be 1-D and aligned with an (n, k) probability matrix")
    if not np.all(np.isfinite(probs)):
        raise ValueError("probabilities must be finite")
    valid = (y >= 0) & (y < probs.shape[1]) & (probs.max(axis=1) > 0)
    if not valid.any():
        raise ValueError("no valid labelled rows to fit temperature")
    pv = probs[valid]
    yv = y[valid]
    before = multiclass_log_loss_classes(yv, pv)

    grid = np.geomspace(float(grid_min), float(grid_max), int(n_grid))
    losses = [_grid_loss(pv, yv, float(temp)) for temp in grid]
    best_index = int(np.argmin(losses))
    best_temp = float(grid[best_index])
    best_loss = float(losses[best_index])

    low = float(grid[max(0, best_index - 1)])
    high = float(grid[min(len(grid) - 1, best_index + 1)])
    for _ in range(2):
        if not 0.0 < low < high:
            break
        local = np.geomspace(low, high, 41)
        local_losses = [_grid_loss(pv, yv, float(temp)) for temp in local]
        index = int(np.argmin(local_losses))
        best_temp = float(local[index])
        best_loss = float(local_losses[index])
        low = float(local[max(0, index - 1)])
        high = float(local[min(len(local) - 1, index + 1)])

    return {
        "temperature": best_temp,
        "log_loss_before": float(before),
        "log_loss_after": float(best_loss),
    }
