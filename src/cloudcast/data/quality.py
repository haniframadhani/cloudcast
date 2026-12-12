"""Data-quality report for one cleaned source table (TASKS.md T2.5).

The input is ``data/<site_id>/interim/<source>_hourly.parquet`` written by
``cloudcast clean``. The report covers the time index, missingness by year and
column, physical range checks, source consistency and the cloud-cover
distribution (clear/partly/mostly/overcast bins from ``EVALUATION.md`` §4).
It is written next to the parquet as ``<source>_quality.md`` and never changes
the data.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from cloudcast.utils.config import TARGETS, load_data, load_site, project_root

REPORT_VERSION = 1
TIME_COLUMN = "time_utc"

# EVALUATION.md §4 class bins (percent cloud cover).
CLOUD_BINS = (0.0, 25.0, 50.0, 87.5, 100.0001)
CLOUD_LABELS = ("clear", "partly", "mostly", "overcast")

# DATA_SPEC.md §6.4 and API units: cloud/RH are percentages, directions degrees.
PERCENT_COLUMNS = (*TARGETS, "relative_humidity_2m")
NON_NEGATIVE_PREFIXES = (
    "wind_speed",
    "wind_gusts",
    "precipitation",
    "rain",
    "sunshine_duration",
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "direct_normal_irradiance",
    "et0_fao_evapotranspiration",
    "soil_moisture",
    "boundary_layer_height",
    "total_column_integrated_water_vapour",
)
DIRECTION_COLUMNS = ("wind_direction_10m", "wind_direction_100m")
PRESSURE_COLUMNS = ("pressure_msl", "surface_pressure")


def expected_range(name: str) -> tuple[float | None, float | None] | None:
    """Physical range for a raw variable, or None when no check is defined."""
    if name in PERCENT_COLUMNS:
        return (0.0, 100.0)
    if name in DIRECTION_COLUMNS:
        return (0.0, 360.0)
    if name == "is_day":
        return (0.0, 1.0)
    if name in PRESSURE_COLUMNS:
        return (1.0, None)  # positive pressure in hPa
    if name.startswith(NON_NEGATIVE_PREFIXES):
        return (0.0, None)
    return None


def _format(value: Any, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    body = [
        "| " + " | ".join(_format(row.get(column)) for column in columns) + " |" for row in rows
    ]
    return "\n".join([header, divider, *body])


def time_index_summary(frame: pd.DataFrame) -> dict[str, Any]:
    """Continuity, duplicates and monotonicity of the hourly UTC index."""
    if TIME_COLUMN not in frame.columns:
        raise ValueError(f"missing {TIME_COLUMN!r} column")
    index = pd.DatetimeIndex(frame[TIME_COLUMN])
    if index.empty:
        raise ValueError("empty table: nothing to report")
    expected = pd.date_range(index.min(), index.max(), freq="h", tz=index.tz)
    return {
        "start_utc": index.min().isoformat(),
        "end_utc": index.max().isoformat(),
        "rows": int(len(index)),
        "expected_hours": int(len(expected)),
        "missing_hours": int(len(expected) - len(index)),
        "duplicates": int(index.duplicated().sum()),
        "monotonic": bool(index.is_monotonic_increasing),
    }


def missingness_by_year(
    frame: pd.DataFrame,
    focus: list[str] | None = None,
    timezone: str | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Missing counts per year (local calendar year when ``timezone`` is given).

    The default focus is every cloud target plus the five other columns with the
    most missing hours; the full per-column totals are in the overall table.
    """
    values = [name for name in frame.columns if name != TIME_COLUMN]
    if focus is None:
        targets = [name for name in values if name in TARGETS]
        gappy = [name for name in values if name not in targets and bool(frame[name].isna().any())]
        gappy.sort(key=lambda name: (-int(frame[name].isna().sum()), name))
        focus = [*targets, *gappy[:5]]
    focus = [name for name in focus if name in frame.columns]
    years = pd.DatetimeIndex(frame[TIME_COLUMN])
    if timezone is not None and years.tz is not None:
        years = years.tz_convert(timezone)
    years = years.year
    rows: list[dict[str, Any]] = []
    for year, group in frame.groupby(years, sort=True):
        row: dict[str, Any] = {
            "year": int(year),
            "rows": int(len(group)),
            "hours_with_nan": int(group[values].isna().any(axis=1).sum()),
            "all_nan_hours": int(group[values].isna().all(axis=1).sum()),
        }
        row.update({name: int(group[name].isna().sum()) for name in focus})
        rows.append(row)
    return pd.DataFrame(rows).set_index("year"), focus


def range_checks(frame: pd.DataFrame) -> pd.DataFrame:
    """Min/max/mean and out-of-range counts for every numeric column."""
    rows: list[dict[str, Any]] = []
    for name in frame.columns:
        if name == TIME_COLUMN or not pd.api.types.is_numeric_dtype(frame[name]):
            continue
        series = frame[name].dropna()
        bounds = expected_range(name)
        out_of_range = 0
        if bounds is not None and not series.empty:
            low, high = bounds
            outside = pd.Series(False, index=series.index)
            if low is not None:
                outside |= series < low
            if high is not None:
                outside |= series > high
            out_of_range = int(outside.sum())
        rows.append(
            {
                "column": name,
                "min": float(series.min()) if not series.empty else None,
                "max": float(series.max()) if not series.empty else None,
                "mean": float(series.mean()) if not series.empty else None,
                "out_of_range": out_of_range,
                "expected": _range_label(bounds),
            }
        )
    return pd.DataFrame(rows)


def _range_label(bounds: tuple[float | None, float | None] | None) -> str:
    if bounds is None:
        return "—"
    low, high = bounds
    if low is not None and high is not None:
        return f"{low:g}..{high:g}"
    if low is not None:
        return f">= {low:g}"
    return f"<= {high:g}"


def cloud_distribution(series: pd.Series) -> dict[str, Any]:
    """Summary and class-bin counts for one cloud-cover percentage series."""
    values = series.dropna().clip(0.0, 100.0)
    labels = pd.cut(values, bins=list(CLOUD_BINS), labels=list(CLOUD_LABELS), right=False)
    counts = labels.value_counts().reindex(CLOUD_LABELS, fill_value=0)
    total = int(len(values))
    quantiles = values.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).to_dict() if total else {}
    return {
        "count": total,
        "missing": int(series.isna().sum()),
        "mean": float(values.mean()) if total else None,
        "std": float(values.std()) if total else None,
        "min": float(values.min()) if total else None,
        "max": float(values.max()) if total else None,
        "p05": float(quantiles.get(0.05)) if total else None,
        "p25": float(quantiles.get(0.25)) if total else None,
        "p50": float(quantiles.get(0.5)) if total else None,
        "p75": float(quantiles.get(0.75)) if total else None,
        "p95": float(quantiles.get(0.95)) if total else None,
        "exactly_zero_pct": float((values == 0).mean() * 100) if total else None,
        "exactly_hundred_pct": float((values == 100).mean() * 100) if total else None,
        "classes": {
            label: {
                "count": int(counts[label]),
                "percent": float(counts[label] / total * 100) if total else None,
            }
            for label in CLOUD_LABELS
        },
    }


def build_report(
    frame: pd.DataFrame,
    source: str,
    site_id: str,
    clean_report: dict[str, Any] | None = None,
    timezone: str | None = None,
) -> dict[str, Any]:
    """Collect every section of the quality report into one JSON-ready dict."""
    by_year, focus = missingness_by_year(frame, timezone=timezone)
    values = [name for name in frame.columns if name != TIME_COLUMN]
    missing_by_column = {
        name: int(count) for name, count in frame[values].isna().sum().items() if count
    }
    return {
        "report_version": REPORT_VERSION,
        "site_id": site_id,
        "source": source,
        "timezone": timezone or "UTC",
        "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "time_index": time_index_summary(frame),
        "missing_by_column": missing_by_column,
        "missing_by_year": by_year.reset_index().to_dict(orient="records"),
        "missing_focus_columns": focus,
        "range_checks": range_checks(frame).to_dict(orient="records"),
        "cloud": {
            name: cloud_distribution(frame[name]) for name in TARGETS if name in frame.columns
        },
        "clean_report": clean_report or {},
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render a :func:`build_report` dict as a Markdown document."""
    index = report["time_index"]
    lines = [
        f"# Data quality report — {report['source']} — {report['site_id']}",
        "",
        f"Generated {report['generated_at_utc']} by `python -m cloudcast quality`.",
        "",
        "## Summary",
        "",
        f"- source: **{report['source']}** (one source per training table)",
        f"- rows: **{index['rows']:,}**",
        f"- period (UTC): {index['start_utc']} → {index['end_utc']}",
        f"- expected hours: {index['expected_hours']:,}; "
        f"missing hours: **{index['missing_hours']:,}**",
        f"- duplicate timestamps: {index['duplicates']}; "
        f"monotonic: {'yes' if index['monotonic'] else 'NO'}",
        f"- columns with NaN: {len(report['missing_by_column'])}",
        f"- calendar years in the by-year table: {report.get('timezone', 'UTC')} local time",
    ]

    clean = report.get("clean_report") or {}
    if clean:
        lines.extend(
            [
                f"- raw files: {len(clean.get('files', []))}; "
                f"duplicates dropped by clean: {clean.get('duplicates_dropped', 0)}; "
                f"clipped values: {sum(clean.get('clipped_counts', {}).values())}",
            ]
        )

    lines.extend(["", "## Missingness by year", ""])
    by_year = report["missing_by_year"]
    focus = report["missing_focus_columns"]
    if by_year:
        lines.append(
            "Shows all cloud targets plus the five other columns with the most missing "
            "hours; full per-column totals are in the next section."
        )
        lines.append("")
        columns = ["year", "rows", "hours_with_nan", "all_nan_hours", *focus]
        lines.append(_markdown_table(by_year, columns))
        missing_years = [row for row in by_year if row["hours_with_nan"]]
        if missing_years:
            lines.extend(
                [
                    "",
                    "Missing hours by year are listed above; years with no missing hours "
                    "are included for completeness.",
                ]
            )
        else:
            lines.extend(["", "No missing values in any year."])
    else:
        lines.append("No rows.")

    lines.extend(["", "## Missingness by column (overall)", ""])
    missing = sorted(report["missing_by_column"].items(), key=lambda item: (-item[1], item[0]))
    if missing:
        rows = [{"column": name, "missing": count} for name, count in missing]
        lines.append(_markdown_table(rows, ["column", "missing"]))
    else:
        lines.append("No missing values.")

    lines.extend(["", "## Range checks", ""])
    ranges = report["range_checks"]
    if ranges:
        flagged = [row for row in ranges if row["out_of_range"]]
        lines.append(
            _markdown_table(ranges, ["column", "min", "max", "mean", "out_of_range", "expected"])
        )
        if flagged:
            lines.extend(
                [
                    "",
                    "**Out-of-range values:** "
                    + ", ".join(f"`{row['column']}` ({row['out_of_range']})" for row in flagged),
                ]
            )
        else:
            lines.extend(["", "No values outside the physical range."])
    else:
        lines.append("No numeric columns.")

    lines.extend(["", "## Source changes", ""])
    files = clean.get("files", [])
    if len(files) > 1:
        lines.append(
            f"{len(files)} chunk files were merged; all are source **{report['source']}**, "
            "so there is no model/source switch inside the table."
        )
    else:
        lines.append(
            f"Single source **{report['source']}**; no source switching in this table. "
            "(`archive_best_match` would change over time and is not used for training.)"
        )

    lines.extend(["", "## Cloud-cover distribution", ""])
    if not report["cloud"]:
        lines.append("No cloud-cover targets in the table.")
    for name, stats in report["cloud"].items():
        lines.extend(
            [
                f"### `{name}`",
                "",
                f"- valid: {stats['count']:,}; missing: {stats['missing']:,}",
                f"- mean {_format(stats['mean'])} %, median {_format(stats['p50'])} %, "
                f"std {_format(stats['std'])} %",
                f"- p05 {_format(stats['p05'])} · p25 {_format(stats['p25'])} · "
                f"p75 {_format(stats['p75'])} · p95 {_format(stats['p95'])}",
                f"- exactly 0 %: {_format(stats['exactly_zero_pct'])} % of valid hours; "
                f"exactly 100 %: {_format(stats['exactly_hundred_pct'])} %",
                "",
            ]
        )
        rows = [
            {"class": label, "count": values["count"], "percent": values["percent"]}
            for label, values in stats["classes"].items()
        ]
        lines.append(_markdown_table(rows, ["class", "count", "percent"]))
        lines.append("")

    lines.extend(
        [
            "## Notes",
            "",
            "- Percentages are percent of valid (non-NaN) hours.",
            "- Class bins follow `EVALUATION.md` §4: clear 0–25, partly 25–50, "
            "mostly 50–87.5, overcast 87.5–100.",
            "- A U-shaped cloud-cover distribution (many clear and many overcast hours) "
            "is expected for total cloud cover.",
            "- Some sites changed UTC offset historically; a few boundary rows can therefore "
            "fall in the previous local calendar year (all modelling uses UTC).",
            "- Raw data is immutable: rerun `python -m cloudcast clean` then this report "
            "after a new download; existing raw files are never overwritten.",
        ]
    )
    return "\n".join(lines)


def write_report(report: dict[str, Any], path: Path) -> Path:
    """Write the Markdown report; also write the JSON next to it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_markdown(report) + "\n", encoding="utf-8", newline="\n")
    path.with_suffix(".json").write_text(
        json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8", newline="\n"
    )
    return path


def load_clean_report(path: Path) -> dict[str, Any] | None:
    """Read the ``<source>_hourly.json`` written by ``clean``, when present."""
    path = Path(path)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def build_site_report(site_id: str, root: Path | None = None) -> tuple[dict[str, Any], Path]:
    """Read the interim parquet for one site and write ``<source>_quality.md``."""
    base = Path(root) if root is not None else project_root()
    site = load_site(site_id, base)
    data = load_data(base)
    interim = base / data.interim_dir.format(site_id=site.site_id)
    parquet = interim / f"{data.source}_hourly.parquet"
    if not parquet.is_file():
        raise FileNotFoundError(
            f"{parquet} not found; run `python -m cloudcast clean --site {site.site_id}` first"
        )
    frame = pd.read_parquet(parquet)
    clean_report = load_clean_report(interim / f"{data.source}_hourly.json")
    timezone = site.timezone if site.timezone != "auto" else None
    report = build_report(frame, data.source, site.site_id, clean_report, timezone=timezone)
    path = write_report(report, interim / f"{data.source}_quality.md")
    return report, path
