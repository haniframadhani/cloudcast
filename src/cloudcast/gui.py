"""Pure helpers for the local Streamlit inference GUI (TASKS.md T8.5).

Streamlit is an optional extra and is imported only inside ``gui_app.main`` so
this module and its tests work in the base install. All timestamps in the
forecast output remain UTC internally; presentation helpers convert them to the
selected site's configured timezone (IANA ``zoneinfo``, or a fixed longitude
offset when the site config says ``timezone: auto``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from cloudcast.features.calendar import fixed_utc_offset_hours
from cloudcast.packaging import BUNDLE_FILE, version_dir
from cloudcast.packaging import list_models as list_model_versions
from cloudcast.utils.config import SiteConfig, project_root

SEVEN_DAY_HORIZON_H = 168
DEFAULT_LAG_WARNING_HOURS = 1.0


@dataclass(frozen=True)
class ForecastDay:
    """One site-local calendar day of forecast rows for its own table and graph."""

    day: date
    label: str
    partial: bool
    hours: int
    table: pd.DataFrame
    chart: pd.DataFrame


def list_site_ids(root: Path | None = None) -> list[str]:
    """Return all site ids configured under ``configs/sites/*.yaml``."""
    base = Path(root) if root is not None else project_root()
    directory = base / "configs" / "sites"
    if not directory.is_dir():
        return []
    return sorted(path.stem for path in directory.glob("*.yaml") if path.is_file())


def site_tzinfo(site: SiteConfig) -> tzinfo:
    """Resolve the site's configured timezone.

    IANA names use ``zoneinfo.ZoneInfo``; ``auto`` falls back to the rounded
    longitude offset used by the calendar features (documented in PLANNING.md).
    """
    if site.timezone == "auto":
        offset = fixed_utc_offset_hours(site.timezone, site.longitude)
        total_minutes = int(round(offset * 60.0))
        sign = "+" if total_minutes >= 0 else "-"
        minutes = abs(total_minutes)
        name = f"UTC{sign}{minutes // 60:02d}:{minutes % 60:02d}"
        return timezone(timedelta(minutes=total_minutes), name=name)
    return ZoneInfo(site.timezone)


def site_timezone_label(site: SiteConfig) -> str:
    """Human-readable timezone label shown in the GUI."""
    if site.timezone == "auto":
        return f"{site_tzinfo(site).tzname(None)} (auto from longitude)"
    return site.timezone


def to_site_timestamp(value: Any, site: SiteConfig) -> pd.Timestamp:
    """Convert a UTC timestamp (or naive UTC string) to the site timezone."""
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        return timestamp
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp.tz_convert(site_tzinfo(site))


def format_site_timestamp(value: Any, site: SiteConfig) -> str:
    """Format one timestamp as site-local wall time (never machine local time).

    The numeric UTC offset is omitted from the displayed string; the site
    timezone is shown once next to the app heading.
    """
    timestamp = to_site_timestamp(value, site)
    if pd.isna(timestamp):
        return ""
    return timestamp.strftime("%Y-%m-%d %H:%M:%S")


def model_option_map(
    rows: list[dict[str, Any]],
    horizons_by_version: dict[str, tuple[int, ...] | list[int] | None] | None = None,
) -> dict[str, str]:
    """Map display labels to exported version ids for the model dropdown."""
    options: dict[str, str] = {}
    for row in rows:
        version = str(row.get("version") or "")
        if not version:
            continue
        parts = [version]
        if row.get("active"):
            parts.append("active")
        kind = row.get("kind") or "unknown"
        model = row.get("model") or "unknown"
        parts.append(f"{kind}/{model}")
        horizons = (horizons_by_version or {}).get(version)
        if horizons:
            horizon_text = format_horizons(horizons)
            if seven_day_supported(horizons):
                horizon_text += " (7-day)"
            parts.append(horizon_text)
        mae = row.get("validation_mae")
        if mae is not None:
            target = row.get("validation_target") or "validation"
            parts.append(f"{target} MAE {float(mae):.4f}")
        if row.get("error"):
            parts.append(f"error: {row.get('error')}")
        options[" — ".join(parts)] = version
    return options


def available_models(site_id: str, root: Path | None = None) -> list[dict[str, Any]]:
    """All exported model versions for one site (same source as ``list-models``)."""
    return list_model_versions(site_id, root)


def model_manifest(site_id: str, version: str, root: Path | None = None) -> dict[str, Any]:
    """Read the root manifest of one exported version without loading weights."""
    path = version_dir(site_id, version, root) / BUNDLE_FILE
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def model_horizons(site_id: str, version: str, root: Path | None = None) -> tuple[int, ...] | None:
    """Return the recorded horizon list for a version, if readable."""
    raw = model_manifest(site_id, version, root).get("horizons_h")
    if not isinstance(raw, (list, tuple)) or not raw:
        return None
    try:
        return tuple(sorted({int(value) for value in raw}))
    except (TypeError, ValueError):
        return None


def format_horizons(horizons: tuple[int, ...] | list[int] | None) -> str:
    """Compress horizons into ranges such as ``1-24 h`` or ``1-3, 24 h``."""
    if not horizons:
        return "none"
    values = sorted({int(value) for value in horizons})
    ranges: list[tuple[int, int]] = []
    start = previous = values[0]
    for value in values[1:]:
        if value == previous + 1:
            previous = value
            continue
        ranges.append((start, previous))
        start = previous = value
    ranges.append((start, previous))
    parts = [f"{low}-{high}" if low != high else str(low) for low, high in ranges]
    return ", ".join(parts) + " h"


def seven_day_supported(horizons: tuple[int, ...] | list[int] | None) -> bool:
    """Whether a bundle's horizons reach the full 7-day (168 h) lead time."""
    return bool(horizons) and max(int(value) for value in horizons) >= SEVEN_DAY_HORIZON_H


def horizon_support_message(horizons: tuple[int, ...] | list[int] | None) -> str | None:
    """Return a clear warning when the selected bundle cannot forecast 7 days."""
    if not horizons:
        return (
            "The selected bundle does not record its forecast horizons; available horizons are "
            "unknown and the 7-day view cannot be guaranteed."
        )
    if not seven_day_supported(horizons):
        highest = max(int(value) for value in horizons)
        return (
            f"The selected bundle predicts available horizons {format_horizons(horizons)} "
            f"(up to {highest} h). A 7-day forecast needs a 1-168 h model trained and exported "
            "for this site (e.g. `configs/*_7day.yaml`); only the bundle's available "
            "horizons are shown until then."
        )
    return None


def display_forecast_table(frame: pd.DataFrame, site: SiteConfig) -> pd.DataFrame:
    """Copy a forecast frame with every timestamp formatted in the site timezone."""
    out = frame.copy()
    for column in ("issue_time", "target_time"):
        if column in out.columns:
            out[column] = [format_site_timestamp(value, site) for value in out[column]]
    return out


def forecast_chart_spec(day: ForecastDay) -> dict[str, Any]:
    """Build the ECharts option for one daily forecast chart.

    The category x-axis has one labelled category per hour (``HH:MM``, site
    local time) and ``interval = 0`` on the axis labels, ticks and split lines
    so every hour gets a visible label and a full-height dotted grid line,
    matching the dotted horizontal grid lines.
    """
    source = day.chart.reset_index()
    source["hour"] = pd.to_datetime(source["target_time"]).dt.strftime("%H:%M")
    series = [
        {
            "type": "line",
            "name": str(column),
            "encode": {"x": "hour", "y": str(column)},
        }
        for column in day.chart.columns
    ]
    grid_line = {
        "type": "dotted",
        "width": 1,
        "color": "#8c8c8c",
        "opacity": 0.85,
    }
    return {
        "tooltip": {"trigger": "axis"},
        "legend": {"show": len(series) > 1},
        "dataset": {"source": source},
        "xAxis": {
            "type": "category",
            "name": "Site local time",
            "axisLabel": {
                "show": True,
                "interval": 0,
                "hideOverlap": False,
            },
            "axisTick": {
                "show": True,
                "interval": 0,
                "alignWithLabel": True,
            },
            "splitLine": {
                "show": True,
                "interval": 0,
                "lineStyle": grid_line,
            },
        },
        "yAxis": {
            "type": "value",
            "name": "Forecast (%)",
            "splitLine": {"show": True, "lineStyle": grid_line},
        },
        "series": series,
    }


def group_forecast_by_local_day(frame: pd.DataFrame, site: SiteConfig) -> list[ForecastDay]:
    """Group forecast rows by site-local calendar date for per-day tables/graphs."""
    if frame.empty or "target_time" not in frame.columns:
        return []
    work = frame.copy()
    local = pd.to_datetime(work["target_time"], utc=True).dt.tz_convert(site_tzinfo(site))
    work["_local_ts"] = local
    work["_local_date"] = local.dt.date
    days: list[ForecastDay] = []
    for day_value, group in work.groupby("_local_date", sort=True):
        unique_times = pd.DatetimeIndex(group["_local_ts"].unique()).sort_values()
        hours = int(len(unique_times))
        partial = hours < 24
        chart_source = group.copy()
        if "target" not in chart_source.columns:
            chart_source["target"] = "forecast"
        chart_source["y_pred"] = pd.to_numeric(chart_source["y_pred"], errors="coerce")
        chart_source["_local_label"] = chart_source["_local_ts"].dt.strftime("%Y-%m-%d %H:%M:%S")
        chart = chart_source.pivot_table(
            index="_local_label",
            columns="target",
            values="y_pred",
            aggfunc="mean",
        ).sort_index()
        chart.index.name = "target_time"
        chart.columns.name = None
        table = display_forecast_table(
            group.drop(columns=["_local_ts", "_local_date"]),
            site,
        )
        day = day_value if isinstance(day_value, date) else pd.Timestamp(day_value).date()
        label = f"{day.isoformat()} — partial day ({hours}/24 h)" if partial else day.isoformat()
        days.append(
            ForecastDay(
                day=day,
                label=label,
                partial=partial,
                hours=hours,
                table=table,
                chart=chart,
            )
        )
    return days


def issue_time_lag_warning(
    issue_time: Any,
    site: SiteConfig,
    *,
    now: Any | None = None,
    tolerance_hours: float = DEFAULT_LAG_WARNING_HOURS,
) -> str | None:
    """Warn when the newest available issue time is behind the current time."""
    issue_ts = pd.Timestamp(issue_time)
    if issue_ts.tzinfo is None:
        issue_ts = issue_ts.tz_localize("UTC")
    else:
        issue_ts = issue_ts.tz_convert("UTC")
    now_ts = pd.Timestamp(now) if now is not None else pd.Timestamp(datetime.now(UTC))
    now_ts = now_ts.tz_localize("UTC") if now_ts.tzinfo is None else now_ts.tz_convert("UTC")
    lag = now_ts - issue_ts
    if lag.total_seconds() <= float(tolerance_hours) * 3600.0:
        return None
    lag_hours = lag.total_seconds() / 3600.0
    return (
        f"Newest available issue time {format_site_timestamp(issue_ts, site)} is "
        f"{lag_hours:.1f} h behind current time {format_site_timestamp(now_ts, site)} "
        "(archive lag); the forecast starts from the latest available data."
    )


__all__ = [
    "DEFAULT_LAG_WARNING_HOURS",
    "ForecastDay",
    "SEVEN_DAY_HORIZON_H",
    "available_models",
    "display_forecast_table",
    "format_horizons",
    "format_site_timestamp",
    "group_forecast_by_local_day",
    "horizon_support_message",
    "issue_time_lag_warning",
    "list_site_ids",
    "model_horizons",
    "model_manifest",
    "model_option_map",
    "seven_day_supported",
    "site_timezone_label",
    "site_tzinfo",
    "to_site_timestamp",
]
