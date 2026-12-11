"""Parse an Open-Meteo CSV export into metadata plus tidy per-source frames.

The export holds two tables with *different* headers: the hourly table first,
then a daily table whose rows use date-only timestamps (DATA_SPEC.md §1).
Values keep the unit written in the header (cloud cover in %). Times in the
file are local wall-clock; ``to_utc_index`` converts them to UTC.
"""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd

from cloudcast.utils.config import KNOWN_SOURCES

METADATA_KEYS = (
    "latitude",
    "longitude",
    "elevation",
    "utc_offset_seconds",
    "timezone",
    "timezone_abbreviation",
)
NUMERIC_METADATA = ("latitude", "longitude", "elevation", "utc_offset_seconds")

# Longest source first, so `ecmwf_ifs_analysis_long_window` wins over `ecmwf_ifs`
# and `era5_land`/`era5_ensemble` over `era5` (DATA_SPEC.md §3).
_SOURCE = "|".join(sorted(KNOWN_SOURCES, key=len, reverse=True))
COLUMN_PATTERN = re.compile(rf"^(?P<variable>.+?)_(?P<source>{_SOURCE}) \((?P<unit>[^()]*)\)$")

_HOURLY = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}")
_DAILY = re.compile(r"\d{4}-\d{2}-\d{2}")


class OpenMeteoParseError(ValueError):
    """The file does not look like an Open-Meteo CSV export."""


class Column(NamedTuple):
    """A parsed header: ``cloud_cover_low_era5 (%)`` -> (cloud_cover_low, era5, %)."""

    variable: str
    source: str
    unit: str


def parse_column(name: str) -> Column:
    """Split ``<variable>_<source> (<unit>)``; raise if the source is unknown."""
    match = COLUMN_PATTERN.match(name)
    if match is None:
        raise OpenMeteoParseError(
            f"cannot parse column {name!r} as '<variable>_<source> (<unit>)'; "
            f"known sources: {list(KNOWN_SOURCES)}"
        )
    return Column(match["variable"], match["source"], match["unit"])


def _read_lines(path: Path | str) -> list[str]:
    try:
        return Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise OpenMeteoParseError(f"cannot read {path}: {exc}") from exc


def _parse_metadata(lines: list[str], path: Path | str) -> dict[str, Any]:
    if len(lines) < 2:
        raise OpenMeteoParseError(f"{path}: missing the 2-line metadata header")
    header = next(csv.reader([lines[0]]))
    values = next(csv.reader([lines[1]]))
    if len(header) != len(values):
        raise OpenMeteoParseError(
            f"{path}: metadata header has {len(header)} fields, values have {len(values)}"
        )

    metadata: dict[str, Any] = {}
    for key, value in zip(header, values, strict=True):
        key, value = key.strip(), value.strip()
        if key not in NUMERIC_METADATA:
            metadata[key] = value
            continue
        try:
            metadata[key] = float(value)
        except ValueError as exc:
            raise OpenMeteoParseError(f"{path}: {key} must be a number, got {value!r}") from exc
    metadata["utc_offset_seconds"] = int(metadata["utc_offset_seconds"])

    missing = [key for key in METADATA_KEYS if key not in metadata]
    if missing:
        raise OpenMeteoParseError(f"{path}: metadata is missing {missing}")
    return metadata


def read_metadata(path: Path | str) -> dict[str, Any]:
    """Return lat/lon/elevation/utc_offset_seconds/timezone/timezone_abbreviation."""
    return _parse_metadata(_read_lines(path), path)


def parse_openmeteo_csv(path: Path | str) -> tuple[dict[str, Any], pd.DataFrame]:
    """Return (metadata, table) for one Open-Meteo CSV export.

    The table stacks every data block found (hourly first, daily last), so the
    columns of one block are NaN in the other. ``time`` stays the raw string;
    ``split_hourly_daily`` turns it into datetimes.
    """
    lines = _read_lines(path)
    metadata = _parse_metadata(lines, path)

    starts = [i for i, line in enumerate(lines) if line.split(",", 1)[0].strip() == "time"]
    if not starts:
        raise OpenMeteoParseError(f"{path}: no data table header (a line starting with 'time,')")

    frames = []
    for number, start in enumerate(starts):
        end = starts[number + 1] if number + 1 < len(starts) else len(lines)
        block = [line for line in lines[start:end] if line.strip()]
        frames.append(pd.read_csv(io.StringIO("\n".join(block))))
    table = pd.concat(frames, ignore_index=True, sort=False)
    # A repeated header row would appear as a row whose time is literally "time".
    table = table[table["time"].astype(str) != "time"].reset_index(drop=True)
    if table.empty:
        raise OpenMeteoParseError(f"{path}: the data table has no rows")
    return metadata, table


def split_hourly_daily(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by timestamp shape: ``YYYY-MM-DDTHH:MM`` hourly vs date-only daily.

    Columns that only exist in the other block are all NaN here and are dropped,
    so each frame carries its own variables with ``time`` parsed as datetime.
    """
    times = table["time"].astype(str)
    is_hourly = times.str.fullmatch(_HOURLY)
    is_daily = times.str.fullmatch(_DAILY)
    bad = ~(is_hourly | is_daily)
    if bad.any():
        raise OpenMeteoParseError(f"unexpected timestamps: {times[bad].head(3).tolist()}")
    return _with_datetime(table, is_hourly), _with_datetime(table, is_daily)


def _with_datetime(table: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    frame = table.loc[mask].copy()
    frame["time"] = pd.to_datetime(frame["time"], format="ISO8601")
    # Columns that only exist in the other block are NaN here, not real variables.
    frame = frame.dropna(axis=1, how="all")
    return frame.sort_values("time").reset_index(drop=True)


def drop_empty_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop columns that are NaN everywhere; ``time`` always stays (DATA_SPEC.md §6.1)."""
    keep = [name for name in frame.columns if name == "time" or frame[name].notna().any()]
    return frame.loc[:, keep]


def source_frame(table: pd.DataFrame, source: str) -> pd.DataFrame:
    """Wide frame for one source: plain variable names, empty columns dropped."""
    if source not in KNOWN_SOURCES:
        raise OpenMeteoParseError(f"unknown source {source!r}; allowed: {list(KNOWN_SOURCES)}")
    rename: dict[str, str] = {}
    for name in table.columns:
        if name == "time":
            continue
        column = parse_column(name)
        if column.source != source:
            continue
        if column.variable in rename.values():
            raise OpenMeteoParseError(f"duplicate variable {column.variable!r} for {source}")
        rename[name] = column.variable
    return drop_empty_columns(table[["time", *rename]].rename(columns=rename))


def availability(table: pd.DataFrame, variables: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Non-NaN count per source (index) and variable (columns), before dropping empties."""
    records = []
    for name in table.columns:
        if name == "time":
            continue
        column = parse_column(name)
        if variables is not None and column.variable not in variables:
            continue
        records.append((column.source, column.variable, int(table[name].notna().sum())))
    if not records:
        return pd.DataFrame()
    counts = pd.DataFrame(records, columns=["source", "variable", "count"])
    return counts.pivot(index="source", columns="variable", values="count").astype("int64")


def to_utc_index(frame: pd.DataFrame, utc_offset_seconds: int) -> pd.DataFrame:
    """Turn local wall-clock ``time`` into a UTC DatetimeIndex (sorted)."""
    index = pd.DatetimeIndex(frame["time"])
    if index.tz is not None:
        raise OpenMeteoParseError("time column is already timezone-aware; expected local time")
    utc = pd.DatetimeIndex(index - pd.Timedelta(seconds=int(utc_offset_seconds))).tz_localize("UTC")
    frame = frame.drop(columns="time").copy()
    frame.index = utc
    frame = frame.sort_index()
    if frame.index.has_duplicates:
        raise OpenMeteoParseError(
            f"duplicate UTC timestamps: {frame.index[frame.index.duplicated()][:3]}"
        )
    return frame


def validate_hourly_index(index: pd.DatetimeIndex) -> None:
    """Assert a tz-aware index is strictly increasing with exactly 1 h steps (no gaps)."""
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None:
        raise OpenMeteoParseError("expected a timezone-aware DatetimeIndex")
    if index.has_duplicates:
        raise OpenMeteoParseError("index has duplicate timestamps")
    if not index.is_monotonic_increasing:
        raise OpenMeteoParseError("index is not sorted")
    steps = pd.Series(index).diff().dropna()
    if not (steps == pd.Timedelta(hours=1)).all():
        raise OpenMeteoParseError(f"index is not hourly; steps found: {sorted(set(steps))[:3]}")
