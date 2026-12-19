"""Open-Meteo Previous Runs NWP data and causal horizon features (TASKS.md T7.1).

Raw API responses are stored verbatim in immutable JSON chunks under
``data/<site_id>/raw/nwp/``. Cleaning converts the ``{variable}_previous_dayN``
fields into one hourly UTC parquet with columns
``nwp_<variable>_lead_<N>d``. A lead ``N`` is a model run available at
``valid_time - 24*N`` hours; for a forecast horizon ``h`` the smallest ``N``
with ``24*N >= h`` is selected, so every feature at issue time ``t0`` only uses
information available at or before ``t0`` (AGENTS.md rule 1).

Units are the Open-Meteo API units (cloud cover/RH %, temperature °C, pressure
hPa, wind km/h, precipitation mm, radiation W/m²). Timestamps are UTC.
"""

from __future__ import annotations

import contextlib
import json
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cloudcast.data.download import date_chunks
from cloudcast.utils.config import (
    ConfigError,
    NwpConfig,
    SiteConfig,
    load_nwp,
    load_site,
    project_root,
)

NWP_TIME_COLUMN = "time_utc"
NWP_REPORT_VERSION = 1
NWP_REQUEST_TIMEOUT_SECONDS = 180.0

# Variables clipped to [0, 100] and non-negative physical quantities (API units).
PERCENT_VARIABLES = (
    "cloud_cover",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "relative_humidity_2m",
)
NON_NEGATIVE_VARIABLES = (
    "wind_speed_10m",
    "wind_speed_100m",
    "wind_gusts_10m",
    "precipitation",
    "rain",
    "snowfall",
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "direct_normal_irradiance",
    "sunshine_duration",
)


class NwpError(ValueError):
    """NWP raw data, config or request plan is missing or malformed."""


@dataclass(frozen=True)
class NwpDownloadPlan:
    """Resolved Previous Runs download plan for one site."""

    site: SiteConfig
    config: NwpConfig
    start_date: date
    end_date: date
    chunk_days: int
    raw_dir: Path

    @property
    def requests(self) -> list[tuple[date, date]]:
        """Inclusive date chunks for the API requests."""
        return date_chunks(self.start_date, self.end_date, self.chunk_days)


def raw_dir_for(site_id: str, config: NwpConfig, root: Path | None = None) -> Path:
    """Directory holding immutable raw Previous Runs JSON chunks."""
    base = Path(root) if root is not None else project_root()
    return base / config.raw_dir.format(site_id=site_id)


def interim_path_for(site_id: str, config: NwpConfig, root: Path | None = None) -> Path:
    """Interim NWP parquet path for one site."""
    base = Path(root) if root is not None else project_root()
    return base / config.interim_dir.format(site_id=site_id) / config.output_file


def raw_chunk_path(raw_dir: Path, start: date, end: date) -> Path:
    """Deterministic immutable raw JSON path for one date chunk."""
    return Path(raw_dir) / f"nwp_{start.isoformat()}_{end.isoformat()}.json"


def plan_nwp_download(
    site_id: str,
    root: Path | None = None,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    chunk_days: int | None = None,
) -> NwpDownloadPlan:
    """Load site/NWP configs and resolve dates and chunks (no network)."""
    base = Path(root) if root is not None else project_root()
    site = load_site(site_id, base)
    config = load_nwp(base)
    start = start_date or config.start_date or site.start_date
    end = end_date or config.end_date or site.end_date
    if start > end:
        raise NwpError(f"start_date {start} is after end_date {end}")
    effective_chunk = config.chunk_days if chunk_days is None else int(chunk_days)
    if effective_chunk < 0:
        raise NwpError(f"chunk_days must be >= 0, got {effective_chunk}")
    # Validate the range/chunk combination before any request.
    date_chunks(start, end, effective_chunk)
    return NwpDownloadPlan(
        site=site,
        config=config,
        start_date=start,
        end_date=end,
        chunk_days=effective_chunk,
        raw_dir=raw_dir_for(site_id, config, base),
    )


def request_params(
    site: SiteConfig,
    config: NwpConfig,
    start: date,
    end: date,
) -> dict[str, Any]:
    """Open-Meteo Previous Runs query parameters for one date chunk.

    Every requested variable is expanded to ``{variable}_previous_dayN`` for
    every configured lead day. UTC is requested explicitly (AGENTS.md rule 7).
    """
    hourly = [
        f"{variable}_previous_day{int(lead)}"
        for variable in config.variables
        for lead in sorted(int(day) for day in config.lead_days)
    ]
    return {
        "latitude": site.latitude,
        "longitude": site.longitude,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "timezone": "UTC",
        "models": [config.model],
        "hourly": hourly,
    }


def _retry_delay(exc: BaseException, *, attempt: int, backoff_factor: float) -> float:
    """Exponential backoff, respecting a numeric ``Retry-After`` header if present."""
    delay = max(0.0, float(backoff_factor)) * (2**attempt)
    response = getattr(exc, "response", None)
    if response is not None:
        retry_after = getattr(response, "headers", {}).get("Retry-After")
        if retry_after:
            with contextlib.suppress(TypeError, ValueError):
                delay = max(delay, max(0.0, float(retry_after)))
    return delay


def _default_fetcher(
    url: str,
    params: dict[str, Any],
    *,
    retries: int,
    backoff_factor: float,
) -> dict[str, Any]:
    """GET a JSON response with rate-limit-aware retry/backoff (network path only)."""
    try:
        import requests
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise NwpError(
            'downloading NWP data needs `requests`; install with `pip install -e ".[download]"`'
        ) from exc
    last_error: Exception | None = None
    attempts = max(1, int(retries) + 1)
    for attempt in range(attempts):
        try:
            response = requests.get(
                url,
                params=params,
                timeout=NWP_REQUEST_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, Mapping):
                raise NwpError("Previous Runs API response is not a JSON object")
            return dict(payload)
        except Exception as exc:  # pragma: no cover - network path
            last_error = exc
            status = getattr(getattr(exc, "response", None), "status_code", None)
            retryable = status is None or status == 429 or status >= 500
            if retryable and attempt + 1 < attempts:
                delay = _retry_delay(exc, attempt=attempt, backoff_factor=backoff_factor)
                print(
                    f"  NWP request failed ({exc}); retrying in {delay:.1f}s "
                    f"(attempt {attempt + 2}/{attempts})",
                    file=sys.stderr,
                )
                if delay > 0:
                    time.sleep(delay)
                continue
            break
    raise NwpError(f"failed to download {url}: {last_error}") from last_error


def _response_payload(raw: Any) -> Mapping[str, Any]:
    """Accept a direct API response or a saved wrapper with ``response``."""
    if isinstance(raw, (str, bytes)):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise NwpError(f"NWP response is not valid JSON: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise NwpError("NWP response must be a JSON object")
    if "response" in raw and isinstance(raw["response"], Mapping):
        raw = raw["response"]
    if not isinstance(raw.get("hourly"), Mapping):
        raise NwpError("NWP response is missing the 'hourly' object")
    if "time" not in raw["hourly"]:
        raise NwpError("NWP response hourly block is missing 'time'")
    return raw


def download_nwp(
    site_id: str,
    root: Path | None = None,
    *,
    fetcher: Callable[[str, dict[str, Any]], Any] | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    chunk_days: int | None = None,
    sleep_seconds: float | None = None,
) -> list[Path]:
    """Download raw Previous Runs JSON chunks; existing files are immutable."""
    base = Path(root) if root is not None else project_root()
    plan = plan_nwp_download(
        site_id,
        base,
        start_date=start_date,
        end_date=end_date,
        chunk_days=chunk_days,
    )
    raw_dir = plan.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    chunks = plan.requests
    pause = plan.config.sleep_seconds if sleep_seconds is None else float(sleep_seconds)
    written: list[Path] = []
    for number, (start, end) in enumerate(chunks, 1):
        path = raw_chunk_path(raw_dir, start, end)
        if path.exists() and path.stat().st_size > 0:
            continue
        params = request_params(plan.site, plan.config, start, end)
        if fetcher is not None:
            response = fetcher(plan.config.api_url, params)
        else:
            response = _default_fetcher(
                plan.config.api_url,
                params,
                retries=plan.config.retries,
                backoff_factor=plan.config.backoff_factor,
            )
        response = dict(_response_payload(response))
        payload = {
            "site_id": site_id,
            "request": params,
            "response": response,
        }
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8", newline="\n")
        tmp.replace(path)
        written.append(path)
        if number < len(chunks) and pause > 0:
            time.sleep(pause)
    return written


def _nwp_column(variable: str, lead: int) -> str:
    return f"nwp_{variable}_lead_{int(lead)}d"


def _expected_columns(config: NwpConfig) -> list[str]:
    return [
        _nwp_column(variable, lead)
        for variable in config.variables
        for lead in sorted(int(day) for day in config.lead_days)
    ]


def parse_nwp_chunk(path: Path, config: NwpConfig) -> tuple[pd.DataFrame, list[str]]:
    """Parse one raw JSON chunk into a UTC hourly DataFrame indexed by valid time."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise NwpError(f"{path}: not valid JSON: {exc}") from exc
    response = _response_payload(payload)
    hourly = response["hourly"]
    try:
        index = pd.to_datetime(list(hourly["time"]), utc=True)
    except (TypeError, ValueError) as exc:
        raise NwpError(f"{path}: invalid hourly time values: {exc}") from exc
    data: dict[str, Any] = {NWP_TIME_COLUMN: index}
    missing: list[str] = []
    for variable in config.variables:
        for lead in sorted(int(day) for day in config.lead_days):
            field = f"{variable}_previous_day{lead}"
            column = _nwp_column(variable, lead)
            if field in hourly:
                values = pd.to_numeric(pd.Series(hourly[field]), errors="coerce").to_numpy(
                    dtype=float
                )
                if len(values) != len(index):
                    raise NwpError(
                        f"{path}: field {field!r} has {len(values)} values for {len(index)} times"
                    )
                data[column] = values
            else:
                data[column] = np.full(len(index), np.nan, dtype=float)
                missing.append(field)
    frame = pd.DataFrame(data).sort_values(NWP_TIME_COLUMN)
    frame = frame.drop_duplicates(NWP_TIME_COLUMN, keep="last").reset_index(drop=True)
    return frame, missing


def _clip_nwp_ranges(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    frame = frame.copy()
    clipped: dict[str, int] = {}
    for column in frame.columns:
        if not column.startswith("nwp_") or "_lead_" not in column:
            continue
        variable = column[len("nwp_") :].rsplit("_lead_", 1)[0]
        if variable in PERCENT_VARIABLES:
            before = frame[column]
            after = before.clip(0.0, 100.0)
        elif variable in NON_NEGATIVE_VARIABLES:
            before = frame[column]
            after = before.clip(lower=0.0)
        else:
            continue
        changed = int((before.notna() & (before != after)).sum())
        if changed:
            clipped[column] = changed
        frame[column] = after
    return frame, clipped


def clean_nwp(
    site_id: str,
    root: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], Path]:
    """Combine raw Previous Runs chunks into an hourly UTC interim parquet."""
    base = Path(root) if root is not None else project_root()
    load_site(site_id, base)
    config = load_nwp(base)
    raw_dir = raw_dir_for(site_id, config, base)
    if not raw_dir.is_dir():
        raise NwpError(
            f"raw NWP directory not found: {raw_dir}; run "
            f"`python -m cloudcast download-nwp --site {site_id}` first"
        )
    paths = sorted(
        path for path in raw_dir.glob("nwp_*.json") if path.is_file() and path.stat().st_size > 0
    )
    if not paths:
        raise NwpError(
            f"no raw NWP files found in {raw_dir}; run "
            f"`python -m cloudcast download-nwp --site {site_id}` first"
        )
    frames: list[pd.DataFrame] = []
    missing_fields: set[str] = set()
    for path in paths:
        frame, missing = parse_nwp_chunk(path, config)
        frames.append(frame)
        missing_fields.update(missing)
    combined = pd.concat(frames, ignore_index=True, sort=False)
    time_values = pd.to_datetime(combined[NWP_TIME_COLUMN], utc=True)
    combined = (
        combined.assign(**{NWP_TIME_COLUMN: time_values})
        .sort_values(NWP_TIME_COLUMN)
        .reset_index(drop=True)
    )
    duplicates = int(combined[NWP_TIME_COLUMN].duplicated().sum())
    combined = combined.drop_duplicates(NWP_TIME_COLUMN, keep="last").reset_index(drop=True)
    if combined.empty:
        raise NwpError(f"{raw_dir}: no NWP rows found")
    full = pd.date_range(
        combined[NWP_TIME_COLUMN].min(),
        combined[NWP_TIME_COLUMN].max(),
        freq="h",
        tz="UTC",
    )
    missing_hours = int(len(full) - len(combined))
    table = combined.set_index(NWP_TIME_COLUMN).reindex(full)
    table.index.name = NWP_TIME_COLUMN
    table = table.reset_index()
    expected = _expected_columns(config)
    for column in expected:
        if column not in table.columns:
            table[column] = np.nan
    ordered = [NWP_TIME_COLUMN, *expected]
    table = table[ordered]
    table, clipped = _clip_nwp_ranges(table)
    for column in expected:
        table[column] = pd.to_numeric(table[column], errors="coerce").astype("float64")

    path = interim_path_for(site_id, config, base)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    report: dict[str, Any] = {
        "nwp_report_version": NWP_REPORT_VERSION,
        "site_id": site_id,
        "model": config.model,
        "api_url": config.api_url,
        "variables": list(config.variables),
        "lead_days": [int(day) for day in config.lead_days],
        "files": [item.name for item in paths],
        "rows": int(len(table)),
        "columns": int(len(table.columns) - 1),
        "start_utc": table[NWP_TIME_COLUMN].iloc[0].isoformat(),
        "end_utc": table[NWP_TIME_COLUMN].iloc[-1].isoformat(),
        "missing_hours": missing_hours,
        "duplicates_dropped": duplicates,
        "missing_fields": sorted(missing_fields),
        "clipped_counts": clipped,
        "missing_by_column": {
            name: int(count)
            for name, count in table.isna().sum().items()
            if name != NWP_TIME_COLUMN and int(count)
        },
    }
    path.with_suffix(".json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return table, report, path


def load_nwp_table(site_id: str, root: Path | None = None) -> pd.DataFrame:
    """Read the interim NWP parquet written by :func:`clean_nwp`."""
    base = Path(root) if root is not None else project_root()
    config = load_nwp(base)
    path = interim_path_for(site_id, config, base)
    if not path.is_file():
        raise NwpError(
            f"{path} not found; run `python -m cloudcast clean-nwp --site {site_id}` first"
        )
    table = pd.read_parquet(path)
    if NWP_TIME_COLUMN not in table.columns:
        raise NwpError(f"{path}: missing {NWP_TIME_COLUMN!r} column")
    table[NWP_TIME_COLUMN] = pd.to_datetime(table[NWP_TIME_COLUMN], utc=True)
    table = table.set_index(NWP_TIME_COLUMN).sort_index()
    if not table.index.is_unique:
        raise NwpError(f"{path}: duplicate timestamps")
    return table


def select_lead_for_horizon(horizon_h: int, lead_days: Iterable[int]) -> int:
    """Smallest configured lead day whose release time is <= the issue time."""
    horizon = int(horizon_h)
    if horizon < 1:
        raise NwpError(f"horizon must be >= 1 hour, got {horizon_h!r}")
    available = sorted(int(day) for day in lead_days)
    if not available:
        raise NwpError("lead_days must not be empty")
    for lead in available:
        if 24 * lead >= horizon:
            return lead
    needed = (horizon + 23) // 24
    raise NwpError(
        f"horizon {horizon} h needs a previous-run lead >= {needed} days; "
        f"configured lead_days={available}"
    )


def nwp_feature_columns(variables: Iterable[str]) -> tuple[str, ...]:
    """Feature names emitted per horizon row for the configured NWP variables."""
    return tuple(f"nwp_{variable}" for variable in variables)


def build_nwp_horizon_features(
    nwp_table: pd.DataFrame,
    horizons: Iterable[int],
    variables: Iterable[str],
    lead_days: Iterable[int],
) -> pd.DataFrame:
    """Build a long ``(issue_time, horizon_h)`` frame of selected-lead features.

    For each horizon ``h`` the smallest lead ``N`` with ``24*N >= h`` is used;
    its forecast is valid at ``target_time = issue_time + h`` and was issued at
    ``target_time - 24*N <= issue_time``, so the merge is causal.
    """
    if not isinstance(nwp_table, pd.DataFrame):
        raise TypeError("nwp_table must be a DataFrame")
    table = nwp_table
    if not isinstance(table.index, pd.DatetimeIndex):
        if NWP_TIME_COLUMN in table.columns:
            table = table.copy()
            table[NWP_TIME_COLUMN] = pd.to_datetime(table[NWP_TIME_COLUMN], utc=True)
            table = table.set_index(NWP_TIME_COLUMN)
        else:
            raise NwpError("nwp_table must be indexed by UTC valid time")
    index = pd.DatetimeIndex(table.index)
    if index.tz is None:
        index = index.tz_localize("UTC")
    elif str(index.tz) != "UTC":
        index = index.tz_convert("UTC")
    if not index.is_unique or not index.is_monotonic_increasing:
        raise NwpError("nwp_table index must be unique and sorted (hourly UTC)")

    variable_list = tuple(str(variable) for variable in variables)
    if not variable_list:
        raise NwpError("variables must be non-empty")
    lead_list = sorted(int(day) for day in lead_days)
    chosen_horizons = tuple(int(h) for h in horizons)
    if not chosen_horizons:
        raise NwpError("horizons must be non-empty")
    frames: list[pd.DataFrame] = []
    for horizon in chosen_horizons:
        lead = select_lead_for_horizon(horizon, lead_list)
        block = pd.DataFrame(
            {
                "issue_time": index - pd.Timedelta(hours=horizon),
                "horizon_h": np.full(len(index), horizon, dtype=np.int32),
            }
        )
        for variable in variable_list:
            source = _nwp_column(variable, lead)
            if source not in table.columns:
                raise NwpError(
                    f"nwp table is missing {source!r}; run `download-nwp` and `clean-nwp` "
                    f"with lead_days including {lead}"
                )
            block[f"nwp_{variable}"] = table[source].to_numpy(dtype="float32")
        frames.append(block)
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["issue_time", "horizon_h"]).reset_index(drop=True)


def maybe_site_nwp_features(
    site_id: str,
    horizons: Iterable[int],
    root: Path | None = None,
) -> tuple[pd.DataFrame, NwpConfig] | None:
    """Load NWP config/table and build horizon features when both exist."""
    base = Path(root) if root is not None else project_root()
    if not (base / "configs" / "nwp.yaml").is_file():
        return None
    try:
        config = load_nwp(base)
    except ConfigError:
        return None
    path = interim_path_for(site_id, config, base)
    if not path.is_file():
        raise NwpError(
            f"use_nwp is true but {path} is missing; run "
            f"`python -m cloudcast download-nwp --site {site_id}` and "
            f"`python -m cloudcast clean-nwp --site {site_id}` first"
        )
    table = load_nwp_table(site_id, base)
    features = build_nwp_horizon_features(table, horizons, config.variables, config.lead_days)
    return features, config
