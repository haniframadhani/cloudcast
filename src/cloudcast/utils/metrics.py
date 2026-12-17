"""Point and probabilistic forecast metrics (EVALUATION.md §3-§5).

All functions take the *actual* and *forecast* as aligned arrays/pairs of an
hourly UTC index. Per-horizon aggregation works on a ``predictions`` DataFrame
whose columns are trained/fitted values at each horizon and whose rows are the
target timestamps (``time_utc``).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

# EVALUATION.md §4 class bins for derived class metrics.
CLASS_BINS = (0.0, 25.0, 50.0, 87.5, 100.0001)
CLASS_LABELS = ("clear", "partly", "mostly", "overcast")


def _clean(actual, forecast) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(actual, dtype=float)
    f = np.asarray(forecast, dtype=float)
    valid = np.isfinite(a) & np.isfinite(f)
    return a[valid], f[valid]


def mae(actual, forecast) -> float:
    a, f = _clean(actual, forecast)
    return float(np.mean(np.abs(a - f))) if a.size else float("nan")


def rmse(actual, forecast) -> float:
    a, f = _clean(actual, forecast)
    return float(np.sqrt(np.mean((a - f) ** 2))) if a.size else float("nan")


def bias(actual, forecast) -> float:
    """Mean forecast minus actual (%). Positive = forecasts run high."""
    a, f = _clean(actual, forecast)
    return float(np.mean(f - a)) if a.size else float("nan")


def skill_score(actual, forecast, baseline: Sequence[float]) -> float:
    """1 - MAE_model / MAE_baseline (EVALUATION.md §3). Positive = better."""
    base = mae(actual, baseline)
    if not np.isfinite(base) or base == 0:
        return float("nan")
    return 1.0 - mae(actual, forecast) / base


def _class_edges(values: np.ndarray) -> np.ndarray:
    return pd.cut(
        pd.Series(np.asarray(values, dtype=float)),
        bins=list(CLASS_BINS),
        labels=list(range(len(CLASS_LABELS))),
        right=False,
    ).astype("Int64")


def classification_accuracy(actual, forecast) -> float:
    """Fraction of matches in the EVALUATION.md §4 class bins."""
    a = np.asarray(actual, dtype=float)
    f = np.asarray(forecast, dtype=float)
    valid = np.isfinite(a) & np.isfinite(f)
    a, f = a[valid], f[valid]
    if not a.size:
        return float("nan")
    return float(np.mean(_class_edges(a) == _class_edges(f)))


def multiclass_brier(actual, forecast_onehot) -> float:
    """Multiclass Brier: mean squared distance from the one-hot class vector.

    ``forecast_onehot`` is an (n, k) array of predicted class probabilities
    summing to 1 per row; ``actual`` is the observed value binned into classes.
    """
    a = np.asarray(actual, dtype=float)
    p = np.asarray(forecast_onehot, dtype=float)
    if a.ndim != 1 or p.ndim != 2 or len(a) != len(p):
        raise ValueError("actual must be 1-D and forecast_onehot an aligned (n, k) array")
    valid = np.isfinite(a) & np.all(np.isfinite(p), axis=1)
    a, p = a[valid], p[valid]
    if not a.size:
        return float("nan")
    onehot = np.eye(p.shape[1], dtype=float)[_class_edges(a)]
    return float(np.mean(np.sum((p - onehot) ** 2, axis=1)))


def pinball(actual, forecast_quantiles, q) -> float:
    """Empirical pinball loss for quantile ``q`` in (0, 1)."""
    a, f = _clean(actual, forecast_quantiles)
    if not a.size:
        return float("nan")
    diff = a - f
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def empirical_coverage(actual, lower, upper) -> float:
    """Fraction of ``actual`` inside ``[lower, upper]`` (target 0.80 for q10-q90)."""
    a = np.asarray(actual, dtype=float)
    lo, hi = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    valid = np.isfinite(a) & np.isfinite(lo) & np.isfinite(hi)
    if not valid.sum():
        return float("nan")
    return float(np.mean((a[valid] >= lo[valid]) & (a[valid] <= hi[valid])))


def level_key(level: float) -> str:
    """Stable string key for a quantile level (e.g. ``0.1`` -> ``"0.1"``)."""
    return f"{float(level):g}"


def quantile_column(level: float) -> str:
    """Column name for one predicted quantile (e.g. ``0.1`` -> ``y_q10``)."""
    return f"y_q{round(float(level) * 100.0, 4):g}"


def class_midpoints(bins: Sequence[float] = CLASS_BINS) -> np.ndarray:
    """Midpoint of each cloud-cover class interval, capped at 100 %."""
    edges = [float(edge) for edge in bins]
    if len(edges) < 2 or any(b <= a for a, b in zip(edges, edges[1:], strict=False)):
        raise ValueError("class bins must be strictly increasing")
    lower = np.asarray(edges[:-1], dtype=float)
    upper = np.asarray(edges[1:], dtype=float)
    upper[-1] = min(upper[-1], 100.0)
    return 0.5 * (lower + upper)


def cloud_class_index(values, bins: Sequence[float] = CLASS_BINS) -> np.ndarray:
    """Map cloud-cover percentages to class indices (-1 for non-finite values)."""
    array = np.asarray(values, dtype=float)
    edges = np.asarray(bins, dtype=float)
    if edges.ndim != 1 or len(edges) < 2:
        raise ValueError("class bins must be a non-empty 1-D sequence")
    result = np.full(array.shape, -1, dtype=int)
    valid = np.isfinite(array)
    indices = np.searchsorted(edges, array[valid], side="right") - 1
    result[valid] = np.clip(indices, 0, len(edges) - 2)
    return result


def expected_value_from_probabilities(probs, bins: Sequence[float] = CLASS_BINS) -> np.ndarray:
    """Expected cloud cover (%) from calibrated class probabilities."""
    matrix = np.asarray(probs, dtype=float)
    mid = class_midpoints(bins)
    if matrix.ndim != 2 or matrix.shape[1] != len(mid):
        raise ValueError(f"probabilities must have shape (n, {len(mid)}), got {matrix.shape}")
    return np.clip(matrix @ mid, 0.0, 100.0)


def crps_from_quantiles(actual, quantile_predictions, levels: Sequence[float]) -> float:
    """Approximate CRPS from predicted quantiles (EVALUATION.md §5).

    Uses the quantile-score identity ``CRPS = 2 * integral_0^1 pinball_tau dtau``
    approximated by the mean over the supplied quantile levels: ``2/K * sum_k
    pinball``. More levels give a finer approximation.
    """
    a = np.asarray(actual, dtype=float)
    q = np.asarray(quantile_predictions, dtype=float)
    levels_arr = np.asarray([float(level) for level in levels], dtype=float)
    if q.ndim != 2 or q.shape[1] != len(levels_arr):
        raise ValueError("quantile_predictions must have shape (n, len(levels))")
    if len(a) != len(q):
        raise ValueError("actual and quantile_predictions must align")
    if len(levels_arr) < 1 or np.any((levels_arr <= 0.0) | (levels_arr >= 1.0)):
        raise ValueError("quantile levels must be in (0, 1)")
    if np.any(np.diff(levels_arr) <= 0):
        raise ValueError("quantile levels must be strictly increasing")
    valid = np.isfinite(a) & np.all(np.isfinite(q), axis=1)
    if not valid.any():
        return float("nan")
    diff = a[valid, None] - q[valid]
    loss = np.maximum(levels_arr[None, :] * diff, (levels_arr[None, :] - 1.0) * diff)
    return float(2.0 * np.mean(loss))


def quantile_calibration_summary(
    actual,
    quantile_predictions,
    levels: Sequence[float],
) -> dict:
    """Pinball losses, CRPS approximation, calibration and 80 % interval coverage."""
    a = np.asarray(actual, dtype=float)
    q = np.asarray(quantile_predictions, dtype=float)
    levels_tuple = tuple(float(level) for level in levels)
    levels_arr = np.asarray(levels_tuple, dtype=float)
    if q.ndim != 2 or q.shape[1] != len(levels_arr):
        raise ValueError("quantile_predictions must have shape (n, len(levels))")
    if len(a) != len(q):
        raise ValueError("actual and quantile_predictions must align")
    if len(levels_arr) < 1 or np.any((levels_arr <= 0.0) | (levels_arr >= 1.0)):
        raise ValueError("quantile levels must be in (0, 1)")
    if np.any(np.diff(levels_arr) <= 0):
        raise ValueError("quantile levels must be strictly increasing")
    valid = np.isfinite(a) & np.all(np.isfinite(q), axis=1)
    n = int(valid.sum())
    empty = {
        "n": 0,
        "levels": list(levels_tuple),
        "pinball": {level_key(level): None for level in levels_tuple},
        "mean_pinball": None,
        "crps": None,
        "coverage_by_level": {level_key(level): None for level in levels_tuple},
        "coverage_80": None,
        "mean_width_80": None,
    }
    if n == 0:
        return empty
    av = a[valid]
    qv = q[valid]
    diff = av[:, None] - qv
    loss = np.maximum(levels_arr[None, :] * diff, (levels_arr[None, :] - 1.0) * diff)
    pinball_values = {
        level_key(level): float(np.mean(loss[:, index])) for index, level in enumerate(levels_tuple)
    }
    mean_pinball = float(np.mean(loss))
    coverage = {
        level_key(level): float(np.mean(av <= qv[:, index]))
        for index, level in enumerate(levels_tuple)
    }

    def _index_for(target: float) -> int | None:
        for index, level in enumerate(levels_tuple):
            if abs(level - target) <= 1e-9:
                return index
        return None

    low_index = _index_for(0.1)
    high_index = _index_for(0.9)
    if low_index is not None and high_index is not None:
        lower = qv[:, low_index]
        upper = qv[:, high_index]
        coverage_80: float | None = float(np.mean((av >= lower) & (av <= upper)))
        mean_width_80: float | None = float(np.mean(upper - lower))
    else:
        coverage_80 = None
        mean_width_80 = None
    return {
        "n": n,
        "levels": list(levels_tuple),
        "pinball": pinball_values,
        "mean_pinball": mean_pinball,
        "crps": float(2.0 * mean_pinball),
        "coverage_by_level": coverage,
        "coverage_80": coverage_80,
        "mean_width_80": mean_width_80,
    }


def multiclass_log_loss_classes(labels, probs, eps: float = 1e-12) -> float:
    """Mean multiclass log loss from integer class labels and probabilities."""
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probs, dtype=float)
    if p.ndim != 2 or len(y) != len(p):
        raise ValueError("labels must be 1-D and probabilities (n, k)")
    valid = (y >= 0) & (y < p.shape[1]) & np.all(np.isfinite(p), axis=1)
    if not valid.any():
        return float("nan")
    selected = np.clip(p[valid], eps, 1.0)
    selected = selected / selected.sum(axis=1, keepdims=True)
    rows = np.arange(selected.shape[0])
    return float(-np.mean(np.log(selected[rows, y[valid]])))


def multiclass_log_loss(
    actual, forecast_onehot, bins: Sequence[float] = CLASS_BINS, eps: float = 1e-12
) -> float:
    """Multiclass log loss from actual cloud cover and class probabilities."""
    a = np.asarray(actual, dtype=float)
    p = np.asarray(forecast_onehot, dtype=float)
    if a.ndim != 1 or p.ndim != 2 or len(a) != len(p):
        raise ValueError("actual must be 1-D and forecast_onehot an aligned (n, k) array")
    labels = cloud_class_index(a, bins)
    valid = (labels >= 0) & np.all(np.isfinite(p), axis=1)
    if not valid.any():
        return float("nan")
    return multiclass_log_loss_classes(labels[valid], p[valid], eps=eps)


def macro_f1(actual_labels, pred_labels, n_classes: int) -> float:
    """Unweighted mean F1 across classes (absent classes contribute 0)."""
    y = np.asarray(actual_labels, dtype=int)
    pred = np.asarray(pred_labels, dtype=int)
    valid = (y >= 0) & (y < n_classes) & (pred >= 0) & (pred < n_classes)
    if not valid.any():
        return float("nan")
    y = y[valid]
    pred = pred[valid]
    scores: list[float] = []
    for cls in range(n_classes):
        tp = int(np.sum((y == cls) & (pred == cls)))
        fp = int(np.sum((y != cls) & (pred == cls)))
        fn = int(np.sum((y == cls) & (pred != cls)))
        denom = 2 * tp + fp + fn
        scores.append(2.0 * tp / denom if denom > 0 else 0.0)
    return float(np.mean(scores))


def confusion_matrix(actual_labels, pred_labels, n_classes: int) -> list[list[int]]:
    """Integer confusion matrix with rows = actual class, columns = prediction."""
    y = np.asarray(actual_labels, dtype=int)
    pred = np.asarray(pred_labels, dtype=int)
    valid = (y >= 0) & (y < n_classes) & (pred >= 0) & (pred < n_classes)
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    for actual, predicted in zip(y[valid], pred[valid], strict=True):
        matrix[int(actual), int(predicted)] += 1
    return [[int(value) for value in row] for row in matrix]


def reliability_top_label(
    actual,
    probs,
    *,
    n_bins: int = 10,
    bins: Sequence[float] = CLASS_BINS,
) -> dict:
    """Top-label reliability curve and expected calibration error (ECE)."""
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    a = np.asarray(actual, dtype=float)
    p = np.asarray(probs, dtype=float)
    if p.ndim != 2 or len(a) != len(p):
        raise ValueError("actual must be 1-D and probs an aligned (n, k) array")
    classes = cloud_class_index(a, bins)
    valid = (classes >= 0) & np.all(np.isfinite(p), axis=1)
    rows = []
    if not valid.any():
        return {"ece": None, "n": 0, "bins": rows}
    pv = np.clip(p[valid], 0.0, None)
    totals = pv.sum(axis=1)
    good = totals > 0
    if not good.any():
        return {"ece": None, "n": 0, "bins": rows}
    pv = pv[good] / totals[good, None]
    yv = classes[valid][good]
    confidence = pv.max(axis=1)
    predicted = pv.argmax(axis=1)
    correct = (predicted == yv).astype(float)
    bin_index = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    total_n = int(len(confidence))
    for index in range(n_bins):
        mask = bin_index == index
        count = int(mask.sum())
        if count == 0:
            conf_mean = None
            acc_mean = None
        else:
            conf_mean = float(np.mean(confidence[mask]))
            acc_mean = float(np.mean(correct[mask]))
            ece += count / total_n * abs(acc_mean - conf_mean)
        rows.append(
            {
                "bin_lower": index / n_bins,
                "bin_upper": (index + 1) / n_bins,
                "count": count,
                "confidence": conf_mean,
                "accuracy": acc_mean,
            }
        )
    return {"ece": float(ece), "n": total_n, "bins": rows}


def reliability_per_class(
    actual,
    probs,
    *,
    n_bins: int = 10,
    bins: Sequence[float] = CLASS_BINS,
) -> dict[str, list[dict]]:
    """One-vs-rest reliability curves for each cloud-cover class."""
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    a = np.asarray(actual, dtype=float)
    p = np.asarray(probs, dtype=float)
    if p.ndim != 2 or len(a) != len(p):
        raise ValueError("actual must be 1-D and probs an aligned (n, k) array")
    if p.shape[1] != len(CLASS_LABELS):
        raise ValueError(f"probs must have {len(CLASS_LABELS)} columns")
    classes = cloud_class_index(a, bins)
    valid = (classes >= 0) & np.all(np.isfinite(p), axis=1)
    result: dict[str, list[dict]] = {}
    for class_index, label in enumerate(CLASS_LABELS):
        rows = []
        if valid.any():
            prob = np.clip(p[valid, class_index], 0.0, 1.0)
            observed = (classes[valid] == class_index).astype(float)
            bin_index = np.minimum((prob * n_bins).astype(int), n_bins - 1)
        else:
            prob = np.zeros(0)
            observed = np.zeros(0)
            bin_index = np.zeros(0, dtype=int)
        for index in range(n_bins):
            mask = bin_index == index
            count = int(mask.sum())
            rows.append(
                {
                    "bin_lower": index / n_bins,
                    "bin_upper": (index + 1) / n_bins,
                    "count": count,
                    "predicted": float(np.mean(prob[mask])) if count else None,
                    "observed": float(np.mean(observed[mask])) if count else None,
                }
            )
        result[label] = rows
    return result


def classification_summary(
    actual,
    probs,
    *,
    bins: Sequence[float] = CLASS_BINS,
    n_bins: int = 10,
    include_curves: bool = True,
) -> dict:
    """Accuracy, macro-F1, Brier, log loss, ECE and reliability curves for class bins."""
    a = np.asarray(actual, dtype=float)
    p = np.asarray(probs, dtype=float)
    n_classes = len(CLASS_LABELS)
    if p.ndim != 2 or p.shape[1] != n_classes or len(a) != len(p):
        raise ValueError(f"probs must have shape (n, {n_classes}) and align with actual")
    classes = cloud_class_index(a, bins)
    valid = (classes >= 0) & np.all(np.isfinite(p), axis=1)
    if not valid.any():
        result: dict = {
            "n": 0,
            "accuracy": None,
            "macro_f1": None,
            "brier": None,
            "log_loss": None,
            "ece": None,
        }
        if include_curves:
            result["labels"] = list(CLASS_LABELS)
            result["confusion_matrix"] = confusion_matrix([], [], n_classes)
            result["reliability_top_label"] = {"ece": None, "n": 0, "bins": []}
            result["reliability_per_class"] = {label: [] for label in CLASS_LABELS}
        return result
    av = a[valid]
    pv = np.clip(p[valid], 0.0, None)
    totals = pv.sum(axis=1)
    good = totals > 0
    av = av[good]
    pv = pv[good] / totals[good, None]
    yv = cloud_class_index(av, bins)
    predicted = pv.argmax(axis=1)
    top = reliability_top_label(av, pv, n_bins=n_bins, bins=bins)
    result = {
        "n": int(len(av)),
        "accuracy": float(np.mean(predicted == yv)),
        "macro_f1": macro_f1(yv, predicted, n_classes),
        "brier": multiclass_brier(av, pv),
        "log_loss": multiclass_log_loss_classes(yv, pv),
        "ece": top["ece"],
    }
    if include_curves:
        result["labels"] = list(CLASS_LABELS)
        result["confusion_matrix"] = confusion_matrix(yv, predicted, n_classes)
        result["reliability_top_label"] = top
        result["reliability_per_class"] = reliability_per_class(av, pv, n_bins=n_bins, bins=bins)
    return result


def _horizon_hours(column) -> int:
    """Column 'h_24' -> 24; an integer column name is taken as-is."""
    text = str(column)
    return int(text[2:]) if text.startswith("h_") else int(text)


def per_horizon_report(predictions: pd.DataFrame, actuals: pd.Series) -> pd.DataFrame:
    """Point metrics per horizon.

    ``predictions`` has one column per horizon (integer hours, e.g. ``h_1``) and
    its index is the target UTC index. ``actuals`` is aligned to ``predictions``
    by index label. Returns one row per horizon with mae, rmse, bias and n.
    """
    if not isinstance(actuals, pd.Series):
        actuals = pd.Series(actuals, index=predictions.index)
    rows = []
    for horizon in predictions.columns:
        pred = predictions[horizon]
        aligned = pd.concat([pred, actuals], axis=1).dropna()
        if aligned.empty:
            continue
        y, f = aligned.iloc[:, 1].to_numpy(), aligned.iloc[:, 0].to_numpy()
        rows.append(
            {
                "horizon_h": _horizon_hours(horizon),
                "mae": mae(y, f),
                "rmse": rmse(y, f),
                "bias": bias(y, f),
                "n": int(len(y)),
            }
        )
    return pd.DataFrame(rows).sort_values("horizon_h").reset_index(drop=True)


def slice_report(
    predictions: pd.DataFrame,
    actuals: pd.Series,
    timezone: str | None = None,
) -> dict[str, pd.DataFrame]:
    """MAE per horizon grouped by local hour, season, month and year.

    ``timezone`` (IANA) converts the UTC index for hour/season/month slices only;
    ``year`` is always UTC. Returns a dict keyed by slice name; each frame has
    columns ``[slice_value, horizon_h, mae, n]``.
    """
    if not isinstance(actuals, pd.Series):
        actuals = pd.Series(actuals, index=predictions.index)
    frame = pd.concat([predictions.copy(), actuals.rename("actual")], axis=1).dropna(
        subset=["actual"]
    )
    local = frame.index.tz_convert(timezone) if timezone else frame.index
    frame["hour"] = local.hour
    frame["month"] = local.month
    frame["season"] = pd.Series(local.month, index=frame.index).map(
        {
            12: "DJF",
            1: "DJF",
            2: "DJF",
            3: "MAM",
            4: "MAM",
            5: "MAM",
            6: "JJA",
            7: "JJA",
            8: "JJA",
            9: "SON",
            10: "SON",
            11: "SON",
        }
    )
    frame["year"] = frame.index.year

    reports: dict[str, pd.DataFrame] = {}
    for key in ("hour", "season", "month", "year"):
        rows = []
        for value, group in frame.groupby(key, sort=True):
            for horizon in predictions.columns:
                sub = group[[horizon, "actual"]].dropna()
                if sub.empty:
                    continue
                rows.append(
                    {
                        key: value,
                        "horizon_h": _horizon_hours(horizon),
                        "mae": mae(sub["actual"].to_numpy(), sub[horizon].to_numpy()),
                        "n": int(len(sub)),
                    }
                )
        reports[key] = pd.DataFrame(rows)
    return reports
