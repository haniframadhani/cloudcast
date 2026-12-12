"""Reusable full-history EDA computations (TASKS.md T2.6).

Pure pandas helpers behind ``notebooks/02_full_eda.ipynb``: monthly climatology,
diurnal cycle by month, autocorrelation, cloud-class frequencies and
monthly/yearly anomalies. All functions take a frame with a UTC ``time_utc``
column and an IANA site timezone, and return plain DataFrames/Series so the
notebook only does parameter setup and plotting.
"""

from __future__ import annotations

import pandas as pd

from cloudcast.data.quality import CLOUD_BINS, CLOUD_LABELS

TIME_COLUMN = "time_utc"


def _local(frame: pd.DataFrame, timezone: str) -> pd.DataFrame:
    """Return a copy indexed by the site-local wall clock (historic offsets)."""
    index = pd.DatetimeIndex(frame[TIME_COLUMN])
    if index.tz is None:
        raise ValueError(f"{TIME_COLUMN} must be timezone-aware (UTC)")
    local = frame.set_index(index).copy()
    local.index = index.tz_convert(timezone)
    local.index.name = "time_local"
    return local


def monthly_climatology(frame: pd.DataFrame, target: str, timezone: str) -> pd.DataFrame:
    """Mean/std/count of a target by local calendar month (1–12)."""
    series = _local(frame, timezone)[target].dropna()
    grouped = series.groupby(series.index.month).agg(["mean", "std", "count"])
    grouped.index.name = "month"
    return grouped.reindex(range(1, 13))


def diurnal_monthly_means(frame: pd.DataFrame, target: str, timezone: str) -> pd.DataFrame:
    """Mean target by month (rows) and local hour (columns 0–23)."""
    series = _local(frame, timezone)[target].dropna()
    table = series.groupby([series.index.month, series.index.hour]).mean().unstack()
    table.index.name = "month"
    table.columns.name = "hour"
    return table.reindex(index=range(1, 13), columns=range(24))


def autocorrelation(
    frame: pd.DataFrame, target: str, lags: list[int], timezone: str | None = None
) -> pd.DataFrame:
    """Autocorrelation of a target at the given lags (hours), with pair counts."""
    series = _local(frame, timezone or "UTC")[target].dropna()
    rows = [
        {
            "lag_h": int(lag),
            "acf": float(series.autocorr(lag)),
            "pairs": int(series.notna().sum() - lag) if lag < series.notna().sum() else 0,
        }
        for lag in lags
    ]
    return pd.DataFrame(rows)


def cloud_class_counts(frame: pd.DataFrame, target: str = "cloud_cover") -> pd.DataFrame:
    """Counts/percent of clear/partly/mostly/overcast hours (EVALUATION.md §4)."""
    values = frame[target].dropna().clip(0.0, 100.0)
    labels = pd.cut(values, bins=list(CLOUD_BINS), labels=list(CLOUD_LABELS), right=False)
    counts = labels.value_counts().reindex(CLOUD_LABELS, fill_value=0)
    total = int(len(values))
    return pd.DataFrame(
        {
            "class": list(CLOUD_LABELS),
            "count": counts.to_numpy(),
            "percent": (counts / total * 100).to_numpy() if total else 0.0,
        }
    )


def monthly_anomalies(frame: pd.DataFrame, target: str, timezone: str) -> pd.DataFrame:
    """Monthly mean anomaly vs that month's multi-year mean (rows year, columns month)."""
    local = _local(frame, timezone)[target].dropna()
    monthly = local.resample("MS").mean()
    anomaly = monthly - monthly.groupby(monthly.index.month).transform("mean")
    return pd.DataFrame(
        {"year": anomaly.index.year, "month": anomaly.index.month, "anomaly": anomaly.to_numpy()}
    ).pivot(index="year", columns="month", values="anomaly")


def yearly_means(frame: pd.DataFrame, target: str, timezone: str) -> pd.Series:
    """Annual mean target (hydrological years are out of scope; calendar years here)."""
    series = _local(frame, timezone)[target].dropna()
    result = series.resample("YS").mean()
    result.index = result.index.year
    result.index.name = "year"
    return result
