"""Baseline forecasters (EVALUATION.md §2).

Each predictor maps one target series to a DataFrame of predictions: index =
the target timestamps (``t0 + h``), columns like ``h_1 .. h_n`` with the
prediction of the target at that timestamp. All forecasts use only information
known at ``t0 = t - h`` (AGENTS.md rule 1): persistence reads the previous
value, diurnal-persistence the value 24 h back, climatology a train-fitted
(local hour, month) table. Predictions are clipped to the valid cloud range
[0, 100].
"""

from __future__ import annotations

import pandas as pd

BASELINES = ("persistence", "climatology", "diurnal_persistence")


def persistence(series: pd.Series, horizons: list[int], want: pd.DatetimeIndex) -> pd.DataFrame:
    """š(t0+h) = y(t0): the value observed at the issue time (target h back)."""
    return _backstep(series, horizons, want, back_hours=lambda h: h)


def diurnal_persistence(
    series: pd.Series, horizons: list[int], want: pd.DatetimeIndex
) -> pd.DataFrame:
    """š(t0+h) = y(t0+h-24): same hour yesterday; defined only for h <= 24."""
    if any(h > 24 for h in horizons):
        raise ValueError("diurnal_persistence is defined only for horizons <= 24 h")
    return _backstep(series, horizons, want, back_hours=lambda h: 24)


def _backstep(
    series: pd.Series, horizons: list[int], want: pd.DatetimeIndex, back_hours
) -> pd.DataFrame:
    """pred(t) = y(t - back_hours); needs ``back_hours <= h`` to be causal."""
    extended = series.reindex(want.union(series.index))
    out = {}
    for h in horizons:
        back = back_hours(h)
        if h > back:
            raise ValueError(f"horizon {h} h: reading y(t-{back}h) reaches past t0")
        out[f"h_{h}"] = extended.shift(back).reindex(want)
    return pd.DataFrame(out).clip(0.0, 100.0)


def climatology(
    series: pd.Series,
    horizons: list[int],
    want: pd.DatetimeIndex,
    train: pd.DatetimeIndex,
    timezone: str | None = None,
) -> pd.DataFrame:
    """š = mean of y by (local hour, month), fitted on ``train`` only."""
    train_series = series.reindex(train).dropna()
    local = train_series.index
    if timezone:
        local = local.tz_convert(timezone)
    table = train_series.groupby([local.hour, local.month]).mean()

    want_local = want.tz_convert(timezone) if timezone else want
    value = [float(table.get((ts.hour, ts.month), float("nan"))) for ts in want_local]
    return pd.DataFrame({f"h_{h}": value for h in horizons}, index=want, dtype=float).clip(
        0.0, 100.0
    )
