"""External climate indices (ENSO/ONI and MJO RMM) for one site (TASKS.md T7.4).

Raw source files are downloaded verbatim into ``data/<site_id>/raw/climate/``
and never overwritten (AGENTS.md rule 6). Cleaning parses the files into a
site-level interim table with, for every record, a ``valid_time`` and a
conservative ``available_from`` release timestamp. Features are merged onto any
issue index with a backward-only ``merge_asof`` on ``available_from`` so an
index value is never used before it was published (AGENTS.md rule 1).
"""

from __future__ import annotations

import calendar
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cloudcast.utils.config import (
    ClimateConfig,
    ClimateSourceConfig,
    ConfigError,
    load_climate,
    load_site,
    project_root,
)

CLIMATE_FEATURE_COLUMNS = (
    "enso_oni",
    "enso_oni_anom",
    "mjo_rmm1",
    "mjo_rmm2",
    "mjo_amplitude",
    "mjo_phase_sin",
    "mjo_phase_cos",
)
INTERIM_TIME_COLUMN = "time_utc"


class ClimateError(ValueError):
    """A climate source file or climate table is missing or malformed."""


# NOAA CPC ONI season labels: (first month, last month); the middle month is the
# representative valid time and the last month's end is the conservative release
# anchor.
ONI_SEASONS: dict[str, tuple[int, int]] = {
    "DJF": (12, 2),
    "JFM": (1, 3),
    "FMA": (2, 4),
    "MAM": (3, 5),
    "AMJ": (4, 6),
    "MJJ": (5, 7),
    "JJA": (6, 8),
    "JAS": (7, 9),
    "ASO": (8, 10),
    "SON": (9, 11),
    "OND": (10, 12),
    "NDJ": (11, 1),
}
_MIDDLE_MONTH = {
    "DJF": 1,
    "JFM": 2,
    "FMA": 3,
    "MAM": 4,
    "AMJ": 5,
    "MJJ": 6,
    "JJA": 7,
    "JAS": 8,
    "ASO": 9,
    "SON": 10,
    "OND": 11,
    "NDJ": 12,
}
_END_MONTH = {
    "DJF": (2, 0),
    "JFM": (3, 0),
    "FMA": (4, 0),
    "MAM": (5, 0),
    "AMJ": (6, 0),
    "MJJ": (7, 0),
    "JJA": (8, 0),
    "JAS": (9, 0),
    "ASO": (10, 0),
    "SON": (11, 0),
    "OND": (12, 0),
    "NDJ": (12, 0),
}


def parse_oni(text: str, *, release_lag_days: int = 45) -> pd.DataFrame:
    """Parse the NOAA CPC ONI seasonal ASCII file into causal records.

    Returns columns ``valid_time`` (middle month of the 3-month season, UTC),
    ``available_from`` (end of the season + release lag, UTC), ``enso_oni``
    (3-month mean SST anomaly, °C) and ``enso_oni_anom`` (ONI anomaly, °C).
    """
    if release_lag_days < 0:
        raise ClimateError("release_lag_days must be >= 0")
    rows: list[dict[str, Any]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.replace(",", " ").split()
        if len(parts) < 4:
            continue
        season = parts[0].upper()
        if season not in ONI_SEASONS:
            continue
        try:
            year = int(parts[1])
            total = float(parts[2])
            anom = float(parts[3])
        except ValueError:
            continue
        middle_month = _MIDDLE_MONTH[season]
        end_month, year_offset = _END_MONTH[season]
        end_year = year + year_offset
        last_day = calendar.monthrange(end_year, end_month)[1]
        valid_time = pd.Timestamp(year, middle_month, 1, tz="UTC")
        # The seasonal index is only known after the season has ended; add the
        # conservative release lag on top of the first day after season end.
        available_from = pd.Timestamp(end_year, end_month, last_day, tz="UTC") + pd.Timedelta(
            days=1 + int(release_lag_days)
        )
        rows.append(
            {
                "valid_time": valid_time,
                "available_from": available_from,
                "enso_oni": total,
                "enso_oni_anom": anom,
            }
        )
    if not rows:
        raise ClimateError("no ONI records could be parsed")
    frame = pd.DataFrame(rows).sort_values("available_from").reset_index(drop=True)
    frame.attrs["source"] = "oni"
    return frame


def parse_mjo_rmm(text: str, *, release_lag_days: int = 1) -> pd.DataFrame:
    """Parse BoM RMM whitespace text (``YYYY MM DD RMM1 RMM2 [PHASE AMPLITUDE]``)."""
    if release_lag_days < 0:
        raise ClimateError("release_lag_days must be >= 0")
    rows: list[dict[str, Any]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.replace(",", " ").split()
        if len(parts) < 5:
            continue
        try:
            year, month, day = int(parts[0]), int(parts[1]), int(parts[2])
            rmm1, rmm2 = float(parts[3]), float(parts[4])
            phase = float(parts[5]) if len(parts) >= 6 else None
            amplitude = float(parts[6]) if len(parts) >= 7 else float(np.hypot(rmm1, rmm2))
        except ValueError:
            continue
        if not (1 <= month <= 12 and 1 <= day <= 31):
            continue
        # BoM marks missing rows with 1.E36 (or 9.999...E+35) and phase 999.
        values = [rmm1, rmm2, amplitude]
        if phase is not None:
            values.append(phase)
        if any((not np.isfinite(value)) or abs(value) >= 999.0 for value in values):
            continue
        valid_time = pd.Timestamp(year, month, day, tz="UTC")
        angle = float(np.arctan2(rmm2, rmm1))
        rows.append(
            {
                "valid_time": valid_time,
                "available_from": valid_time + pd.Timedelta(days=int(release_lag_days)),
                "mjo_rmm1": rmm1,
                "mjo_rmm2": rmm2,
                "mjo_amplitude": amplitude,
                "mjo_phase_sin": float(np.sin(angle)),
                "mjo_phase_cos": float(np.cos(angle)),
            }
        )
    if not rows:
        raise ClimateError("no MJO RMM records could be parsed")
    frame = pd.DataFrame(rows).drop_duplicates("valid_time").sort_values("available_from")
    frame.attrs["source"] = "mjo"
    return frame.reset_index(drop=True)


def raw_dir_for(site_id: str, config: ClimateConfig, root: Path | None = None) -> Path:
    """Directory holding immutable raw climate files for one site."""
    base = Path(root) if root is not None else project_root()
    return base / config.raw_dir.format(site_id=site_id)


def interim_path_for(site_id: str, config: ClimateConfig, root: Path | None = None) -> Path:
    """Interim climate parquet path for one site."""
    base = Path(root) if root is not None else project_root()
    return base / config.interim_dir.format(site_id=site_id) / config.output_file


CLIMATE_USER_AGENT = "cloudcast/0.1"


def _default_fetcher(url: str, *, retries: int, backoff_factor: float) -> str:
    """Fetch a text resource with simple retry/backoff (requests is a base dep)."""
    import requests

    last_error: Exception | None = None
    attempts = max(1, retries + 1)
    for attempt in range(attempts):
        try:
            # BoM rejects the default python-requests User-Agent with HTTP 403.
            response = requests.get(
                url,
                timeout=60,
                headers={"User-Agent": CLIMATE_USER_AGENT},
            )
            response.raise_for_status()
            return response.text
        except Exception as exc:  # pragma: no cover - network path
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(backoff_factor * (2**attempt))
    raise ClimateError(f"failed to download {url}: {last_error}") from last_error


def _source_raw_paths(raw_dir: Path, source: ClimateSourceConfig) -> list[Path]:
    """Return configured raw file plus any immutable refresh snapshots, oldest first."""
    base = raw_dir / source.filename
    paths: list[Path] = []
    if base.is_file():
        paths.append(base)
    snapshots = sorted(
        path
        for path in raw_dir.glob(f"{base.stem}.*{base.suffix}")
        if path.is_file() and path != base
    )
    paths.extend(snapshots)
    return paths


def _snapshot_path(raw_dir: Path, source: ClimateSourceConfig, *, now: datetime) -> Path:
    base = raw_dir / source.filename
    stamp = now.astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    candidate = base.with_name(f"{base.stem}.{stamp}{base.suffix}")
    counter = 1
    while candidate.exists():
        candidate = base.with_name(f"{base.stem}.{stamp}_{counter}{base.suffix}")
        counter += 1
    return candidate


def download_climate(
    site_id: str,
    root: Path | None = None,
    *,
    fetcher: Callable[[str], str] | None = None,
    sources: tuple[str, ...] | None = None,
    refresh: bool = False,
    now: datetime | None = None,
) -> list[Path]:
    """Download configured raw climate files; existing files are never overwritten.

    With ``refresh=True`` a source that already has raw files is fetched again
    and, if its content changed, written as a new immutable timestamped
    snapshot next to the original file (the original is never rewritten).
    """
    base = Path(root) if root is not None else project_root()
    load_site(site_id, base)
    config = load_climate(base)
    raw_dir = raw_dir_for(site_id, config, base)
    raw_dir.mkdir(parents=True, exist_ok=True)
    selected = tuple(sources) if sources else tuple(config.sources)
    unknown = sorted(set(selected) - set(config.sources))
    if unknown:
        raise ConfigError(
            f"unknown climate source(s) {unknown}; configured: {sorted(config.sources)}"
        )
    written: list[Path] = []
    current_time = now or datetime.now(UTC)
    for name in selected:
        source = config.sources[name]
        existing = _source_raw_paths(raw_dir, source)
        if existing and not refresh:
            continue
        if fetcher is not None:
            text = fetcher(source.url)
        else:
            text = _default_fetcher(source.url, retries=config_retries(base), backoff_factor=0.2)
        latest = existing[-1] if existing else None
        if latest is not None and latest.read_text(encoding="utf-8") == text:
            continue
        if latest is None:
            path = raw_dir / source.filename
        else:
            path = _snapshot_path(raw_dir, source, now=current_time)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8", newline="\n")
        tmp.replace(path)
        written.append(path)
    return written


def config_retries(root: Path) -> int:
    """Retry count from ``configs/nwp.yaml`` when present, otherwise 5."""
    path = Path(root) / "configs" / "nwp.yaml"
    if not path.is_file():
        return 5
    from cloudcast.utils.config import load_nwp

    try:
        return int(load_nwp(root).retries)
    except ConfigError:
        return 5


def _parse_source(text: str, source: ClimateSourceConfig) -> pd.DataFrame:
    if source.format == "oni":
        return parse_oni(text, release_lag_days=source.release_lag_days)
    if source.format == "bom":
        return parse_mjo_rmm(text, release_lag_days=source.release_lag_days)
    raise ClimateError(f"unsupported climate source format {source.format!r}")


def clean_climate(
    site_id: str,
    root: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], Path]:
    """Parse raw climate files into the interim record table and JSON report."""
    base = Path(root) if root is not None else project_root()
    load_site(site_id, base)
    config = load_climate(base)
    raw_dir = raw_dir_for(site_id, config, base)
    frames: list[pd.DataFrame] = []
    source_rows: dict[str, int] = {}
    for name, source in config.sources.items():
        paths = _source_raw_paths(raw_dir, source)
        if not paths:
            continue
        parsed_frames: list[pd.DataFrame] = []
        for path in paths:
            parsed = _parse_source(path.read_text(encoding="utf-8"), source)
            family = "oni" if source.format == "oni" else "mjo"
            parsed_frames.append(parsed.assign(source=parsed.attrs.get("source") or family))
        parsed_source = pd.concat(parsed_frames, ignore_index=True, sort=False)
        parsed_source = parsed_source.drop_duplicates(
            subset=["source", "valid_time"], keep="last"
        ).reset_index(drop=True)
        source_rows[name] = int(len(parsed_source))
        frames.append(parsed_source)
    if not frames:
        raise ClimateError(
            f"no raw climate files found in {raw_dir}; run "
            f"`python -m cloudcast download-climate --site {site_id}` first"
        )
    records = pd.concat(frames, ignore_index=True, sort=False)
    for column in CLIMATE_FEATURE_COLUMNS:
        if column not in records.columns:
            records[column] = np.nan
    records = (
        records[["source", "valid_time", "available_from", *CLIMATE_FEATURE_COLUMNS]]
        .sort_values(["available_from", "source"])
        .reset_index(drop=True)
    )
    path = interim_path_for(site_id, config, base)
    path.parent.mkdir(parents=True, exist_ok=True)
    records.to_parquet(path, index=False)
    report = {
        "site_id": site_id,
        "rows": int(len(records)),
        "sources": source_rows,
        "feature_names": list(CLIMATE_FEATURE_COLUMNS),
        "valid_start": records["valid_time"].min().isoformat(),
        "valid_end": records["valid_time"].max().isoformat(),
        "available_start": records["available_from"].min().isoformat(),
        "available_end": records["available_from"].max().isoformat(),
        "max_age_days": config.max_age_days,
    }
    path.with_suffix(".json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return records, report, path


def load_climate_records(site_id: str, root: Path | None = None) -> pd.DataFrame:
    """Read the interim climate records written by :func:`clean_climate`."""
    base = Path(root) if root is not None else project_root()
    config = load_climate(base)
    path = interim_path_for(site_id, config, base)
    if not path.is_file():
        raise ClimateError(
            f"{path} not found; run `python -m cloudcast build-climate --site {site_id}` first"
        )
    records = pd.read_parquet(path)
    for column in ("valid_time", "available_from"):
        if column not in records.columns:
            raise ClimateError(f"{path}: missing {column!r} column")
        records[column] = pd.to_datetime(records[column], utc=True)
    return records


def _merge_family(
    index: pd.DatetimeIndex,
    records: pd.DataFrame,
    columns: tuple[str, ...],
    max_age_days: int | None,
) -> pd.DataFrame:
    available_columns = [name for name in (*columns, "available_from") if name in records.columns]
    if not available_columns:
        return pd.DataFrame(index=index)
    right = records[available_columns].copy()
    right["available_from"] = pd.to_datetime(right["available_from"], utc=True)
    right = right.dropna(subset=["available_from"]).sort_values("available_from")
    right = right.drop_duplicates("available_from", keep="last")
    left = pd.DataFrame({INTERIM_TIME_COLUMN: index})
    merged = pd.merge_asof(
        left,
        right,
        left_on=INTERIM_TIME_COLUMN,
        right_on="available_from",
        direction="backward",
    )
    if max_age_days is not None:
        age_days = (
            merged[INTERIM_TIME_COLUMN] - pd.to_datetime(merged["available_from"], utc=True)
        ).dt.total_seconds() / 86400.0
        stale = age_days > float(max_age_days)
        for column in columns:
            if column in merged.columns:
                merged.loc[stale, column] = np.nan
    result = pd.DataFrame(index=index)
    for column in columns:
        result[column] = (
            merged[column].to_numpy(dtype=float)
            if column in merged.columns
            else np.full(len(index), np.nan)
        )
    return result


def build_climate_features(
    index: pd.DatetimeIndex,
    records: pd.DataFrame | None,
    *,
    max_age_days: int | None = None,
) -> pd.DataFrame:
    """Causally merge climate indices onto ``index`` (UTC issue/target times).

    Each record is only visible from its ``available_from`` timestamp onward;
    a backward-only merge guarantees no future value is read. ``max_age_days``
    optionally blanks records older than the limit at issue time.
    """
    idx = pd.DatetimeIndex(index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    elif str(idx.tz) != "UTC":
        idx = idx.tz_convert("UTC")
    if idx.has_duplicates:
        raise ClimateError("climate feature index must be unique")
    if records is None or len(records) == 0:
        return pd.DataFrame(
            index=idx,
            columns=list(CLIMATE_FEATURE_COLUMNS),
            dtype="float32",
        )
    # merge_asof requires sorted left keys; restore the caller's order afterwards.
    sort_order = np.argsort(idx.asi8, kind="mergesort")
    sorted_idx = idx[sort_order]
    frame = records.copy()
    if "source" in frame.columns:
        oni = frame[frame["source"] == "oni"]
        mjo = frame[frame["source"] == "mjo"]
        # Fall back to value-based detection when the source column is missing.
        if oni.empty and mjo.empty:
            oni = frame
            mjo = frame
    else:
        oni = frame
        mjo = frame
    oni_features = _merge_family(
        sorted_idx,
        oni,
        ("enso_oni", "enso_oni_anom"),
        max_age_days,
    )
    mjo_features = _merge_family(
        sorted_idx,
        mjo,
        ("mjo_rmm1", "mjo_rmm2", "mjo_amplitude", "mjo_phase_sin", "mjo_phase_cos"),
        max_age_days,
    )
    out = pd.concat([oni_features, mjo_features], axis=1).reindex(
        columns=list(CLIMATE_FEATURE_COLUMNS)
    )
    restore_order = np.argsort(sort_order)
    out = out.iloc[restore_order].copy()
    out.index = idx
    out.index.name = "time_utc"
    return out.astype("float32")


def maybe_site_climate_features(
    site_id: str,
    index: pd.DatetimeIndex,
    root: Path | None = None,
) -> pd.DataFrame | None:
    """Load and build climate features when config + interim data both exist.

    This keeps existing repositories, synthetic tests and sites without climate
    downloads on the original feature path (no climate columns).
    """
    base = Path(root) if root is not None else project_root()
    if not (base / "configs" / "climate.yaml").is_file():
        return None
    try:
        config = load_climate(base)
    except ConfigError:
        return None
    if not config.enabled:
        return None
    path = interim_path_for(site_id, config, base)
    if not path.is_file():
        return None
    records = load_climate_records(site_id, base)
    return build_climate_features(index, records, max_age_days=config.max_age_days)
