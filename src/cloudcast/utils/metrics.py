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
