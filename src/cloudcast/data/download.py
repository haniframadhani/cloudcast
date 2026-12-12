"""Download Open-Meteo Historical Weather API data for one site.

Everything (site, dates, models, variables, output layout) comes from
``configs/sites/<site_id>.yaml`` and the variable presets referenced by
``configs/data.yaml``. The API is queried in date chunks (by default one year),
with an on-disk request cache and retry/backoff. Output is one CSV per kind and
layout under ``data/<site_id>/raw/api/``; existing files are **never rewritten**
(raw data is immutable, AGENTS.md rule 6).

Units are the API units: cloud cover and relative humidity in %, temperature and
dew point in °C, pressure in hPa, wind in km/h, precipitation in mm, radiation
in W/m², sunshine in s. Timestamps are stored in UTC (``time_utc``); the
site-local wall clock is written next to it for convenience but is not used
downstream (AGENTS.md rule 7).

The downloader needs the optional dependencies ``openmeteo-requests``,
``requests-cache`` and ``retry-requests`` (``pip install -e ".[download]"``).
Missing dependencies are reported only when a real request is about to start, so
``--dry-run`` and the unit tests work with the base install.
"""

from __future__ import annotations

import json
import time
import warnings
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from cloudcast.utils.config import (
    ConfigError,
    DataConfig,
    SiteConfig,
    load_data,
    load_site,
    project_root,
)

ARCHIVE_API_URL = "https://archive-api.open-meteo.com/v1/archive"
TIME_VARS = {"sunrise", "sunset"}  # daily variables returned as unix time (int64)
LAYOUTS = ("per_model", "long", "wide")
DOWNLOAD_VERSION = 1


class DownloadError(RuntimeError):
    """The download plan is invalid or the API response cannot be used."""


# --------------------------------------------------------------------------- plan
def load_presets(path: Path) -> dict[str, Any]:
    """Read ``configs/variables.yaml``; an empty mapping when the file is absent."""
    path = Path(path)
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def resolve_variables(spec: Any, presets: dict[str, Any], label: str) -> tuple[str, ...]:
    """Resolve a preset name, comma string or YAML list to a tuple of variables.

    A single token that is not a preset is treated as a variable name and a
    warning names the available presets, so a typo is visible in the output.
    """
    if spec in (None, "", "none", ()):
        return ()
    if isinstance(spec, str):
        tokens = tuple(part.strip() for part in spec.split(",") if part.strip())
    else:
        tokens = tuple(str(item) for item in spec)
    if len(tokens) == 1 and tokens[0] in presets:
        return tuple(str(item) for item in presets[tokens[0]])
    if len(tokens) == 1:
        warnings.warn(
            f"{label}: {tokens[0]!r} is not a preset (available: {sorted(presets)}); "
            "using it as a variable name",
            stacklevel=2,
        )
    return tokens


def date_chunks(start: date, end: date, chunk_days: int) -> list[tuple[date, date]]:
    """Split ``start..end`` into inclusive chunks of at most ``chunk_days``."""
    if start > end:
        raise DownloadError(f"start_date {start} is after end_date {end}")
    if chunk_days < 0:
        raise DownloadError(f"chunk_days must be >= 0, got {chunk_days}")
    if chunk_days == 0:
        return [(start, end)]
    chunks: list[tuple[date, date]] = []
    current = start
    while current <= end:
        stop = min(current + timedelta(days=chunk_days - 1), end)
        chunks.append((current, stop))
        current = stop + timedelta(days=1)
    return chunks


@dataclass(frozen=True)
class DownloadPlan:
    """Resolved download request; site facts come only from the site config."""

    site: SiteConfig
    hourly: tuple[str, ...]
    daily: tuple[str, ...]
    start_date: date
    end_date: date
    chunk_days: int
    sleep_seconds: float
    out_dir: Path
    cache_path: Path | None
    cache_expire_after: int
    retries: int
    backoff_factor: float

    @property
    def requests(self) -> list[tuple[date, date]]:
        return date_chunks(self.start_date, self.end_date, self.chunk_days)

    @property
    def tag(self) -> str:
        return f"{self.site.site_id}_{self.start_date}_{self.end_date}"

    def output_paths(self, layout: str | None = None) -> list[Path]:
        """CSV paths implied by the plan (plus the metadata file)."""
        layout = layout or self.site.layout
        names = self.site.models if layout == "per_model" else (layout,)
        paths = [
            self.out_dir / f"{self.tag}_{kind}_{name}.csv"
            for kind, variables in (("hourly", self.hourly), ("daily", self.daily))
            if variables
            for name in names
        ]
        return [*paths, self.out_dir / f"{self.tag}_meta.json"]


def plan_download(
    site_id: str,
    root: Path | None = None,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    chunk_days: int | None = None,
    no_cache: bool = False,
) -> DownloadPlan:
    """Load the site + data configs and resolve variables and request chunks."""
    base = Path(root) if root is not None else project_root()
    site = load_site(site_id, base)
    data = load_data(base)
    presets = load_presets(data.variables_file)

    hourly_spec = site.hourly or data.hourly
    daily_spec = site.daily or data.daily
    hourly = resolve_variables(hourly_spec, presets.get("hourly", {}), "hourly")
    daily = resolve_variables(daily_spec, presets.get("daily", {}), "daily")
    if not hourly and not daily:
        raise ConfigError("nothing to download: both hourly and daily are empty")

    start = start_date or site.start_date
    end = end_date or site.end_date
    effective_chunk_days = site.chunk_days if chunk_days is None else int(chunk_days)
    date_chunks(start, end, effective_chunk_days)  # validates the range and chunk size

    cache_path: Path | None = None
    if site.cache_enabled and not no_cache:
        cache_path = Path(site.cache_path).expanduser()
        if not cache_path.is_absolute():
            cache_path = base / cache_path

    return DownloadPlan(
        site=site,
        hourly=hourly,
        daily=daily,
        start_date=start,
        end_date=end,
        chunk_days=effective_chunk_days,
        sleep_seconds=site.sleep_seconds,
        out_dir=site.raw_dir(base),
        cache_path=cache_path,
        cache_expire_after=site.cache_expire_after,
        retries=site.retries,
        backoff_factor=site.backoff_factor,
    )


# --------------------------------------------------------------------------- client
def make_client(plan: DownloadPlan):
    """Open-Meteo client with optional on-disk cache and retry on error."""
    try:
        import openmeteo_requests
        from retry_requests import retry
    except ImportError as exc:  # pragma: no cover - depends on optional extras
        raise DownloadError(
            "downloading needs optional dependencies; install them with "
            '`pip install -e ".[download]"`'
        ) from exc

    if plan.cache_path is not None:
        try:
            import requests_cache
        except ImportError as exc:  # pragma: no cover - depends on optional extras
            raise DownloadError(
                'caching needs `requests-cache`; install with `pip install -e ".[download]"` '
                "or pass --no-cache"
            ) from exc
        plan.cache_path.parent.mkdir(parents=True, exist_ok=True)
        session = requests_cache.CachedSession(
            str(plan.cache_path), expire_after=plan.cache_expire_after
        )
    else:
        import requests

        session = requests.Session()
    session = retry(session, retries=plan.retries, backoff_factor=plan.backoff_factor)
    return openmeteo_requests.Client(session=session)


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def block_to_frame(block: Any, names: tuple[str, ...], tz: str) -> pd.DataFrame:
    """Convert an SDK hourly/daily block into a DataFrame, mapping variables by order."""
    if block.VariablesLength() != len(names):
        raise DownloadError(
            f"API returned {block.VariablesLength()} variables but {len(names)} were requested"
        )
    index = pd.date_range(
        start=pd.to_datetime(block.Time(), unit="s", utc=True),
        end=pd.to_datetime(block.TimeEnd(), unit="s", utc=True),
        freq=pd.Timedelta(seconds=block.Interval()),
        inclusive="left",
    )
    data: dict[str, Any] = {"time_utc": index}
    for position, name in enumerate(names):
        variable = block.Variables(position)
        if name in TIME_VARS:
            data[name] = pd.to_datetime(variable.ValuesInt64AsNumpy(), unit="s", utc=True)
        else:
            data[name] = variable.ValuesAsNumpy()
    frame = pd.DataFrame(data)
    frame.insert(
        1, "time_local", frame["time_utc"].dt.tz_convert(tz).dt.strftime("%Y-%m-%dT%H:%M:%S")
    )
    return frame


# --------------------------------------------------------------------------- fetch
def _request_params(plan: DownloadPlan, start: date, end: date, variables: dict) -> dict:
    site = plan.site
    params: dict[str, Any] = {
        "latitude": site.latitude,
        "longitude": site.longitude,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "models": list(site.models),
        "timezone": site.timezone,
    }
    if variables["hourly"]:
        params["hourly"] = list(variables["hourly"])
    if variables["daily"]:
        params["daily"] = list(variables["daily"])
    return params


def fetch(
    plan: DownloadPlan,
    *,
    client: Any | None = None,
    sleep_seconds: float | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict[str, dict[str, Any]]]:
    """Query the archive API; return (hourly_by_model, daily_by_model, metadata)."""
    client = client or make_client(plan)
    models = plan.site.models
    variables = {"hourly": plan.hourly, "daily": plan.daily}
    parts: dict[str, dict[str, list[pd.DataFrame]]] = {
        "hourly": {model: [] for model in models},
        "daily": {model: [] for model in models},
    }
    meta: dict[str, dict[str, Any]] = {}
    chunks = plan.requests
    pause = plan.sleep_seconds if sleep_seconds is None else sleep_seconds

    for number, (start, end) in enumerate(chunks, 1):
        params = _request_params(plan, start, end, variables)
        print(f"[{number}/{len(chunks)}] requesting {start} .. {end}")
        responses = client.weather_api(ARCHIVE_API_URL, params=params)
        if len(responses) != len(models):
            raise DownloadError(
                f"expected {len(models)} responses (one per model), got {len(responses)}"
            )
        for model, response in zip(models, responses, strict=False):
            tz = _text(response.Timezone())
            meta.setdefault(
                model,
                {
                    "grid_latitude": float(response.Latitude()),
                    "grid_longitude": float(response.Longitude()),
                    "elevation_m": float(response.Elevation()),
                    "timezone": tz,
                    "timezone_abbreviation": _text(response.TimezoneAbbreviation()),
                    "utc_offset_seconds": int(response.UtcOffsetSeconds()),
                },
            )
            if plan.hourly:
                parts["hourly"][model].append(block_to_frame(response.Hourly(), plan.hourly, tz))
            if plan.daily:
                parts["daily"][model].append(block_to_frame(response.Daily(), plan.daily, tz))
        if number < len(chunks) and pause > 0:
            time.sleep(pause)

    hourly = {model: _merge(frames) for model, frames in parts["hourly"].items() if frames}
    daily = {model: _merge(frames) for model, frames in parts["daily"].items() if frames}
    return hourly, daily, meta


def _merge(frames: list[pd.DataFrame]) -> pd.DataFrame:
    frame = pd.concat(frames, ignore_index=True)
    return frame.drop_duplicates("time_utc").sort_values("time_utc").reset_index(drop=True)


# --------------------------------------------------------------------------- write
VALUE_SKIP = {"time_utc", "time_local"}


def drop_empty(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Drop columns that are entirely NaN (e.g. variables a model does not provide)."""
    empty = [name for name in frame.columns if name not in VALUE_SKIP and frame[name].isna().all()]
    return frame.drop(columns=empty), empty


def csv_ready(frame: pd.DataFrame) -> pd.DataFrame:
    """Format tz-aware datetime columns as ISO-8601 UTC strings."""
    frame = frame.copy()
    for name in frame.columns:
        if pd.api.types.is_datetime64_any_dtype(frame[name]):
            frame[name] = frame[name].dt.tz_convert("UTC").dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return frame


def write_csv(frame: pd.DataFrame, path: Path) -> bool:
    """Write one CSV atomically; skip an existing file (raw data is immutable)."""
    if path.exists():
        print(f"  exists, skipped (raw data is never overwritten): {path}")
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    csv_ready(frame).to_csv(tmp, index=False, encoding="utf-8", lineterminator="\n")
    tmp.replace(path)
    print(f"  wrote {path}  ({len(frame)} rows, {frame.shape[1]} columns)")
    return True


def layout_frames(frames: dict[str, pd.DataFrame], layout: str) -> dict[str, pd.DataFrame]:
    """Map output-name -> DataFrame according to the chosen layout."""
    if layout == "per_model":
        return dict(frames)
    if layout == "long":
        long = pd.concat(
            [frame.assign(model=model) for model, frame in frames.items()], ignore_index=True
        )
        return {"long": long[["model", *[c for c in long.columns if c != "model"]]]}
    local = pd.concat(frames.values())[["time_utc", "time_local"]].drop_duplicates("time_utc")
    local = local.set_index("time_utc")
    wide = pd.concat(
        [
            frame.drop(columns="time_local").set_index("time_utc").add_suffix(f"_{model}")
            for model, frame in frames.items()
        ],
        axis=1,
        join="outer",
    ).sort_index()
    wide.insert(0, "time_local", local.reindex(wide.index)["time_local"])
    return {"wide": wide.reset_index()}


def save(
    plan: DownloadPlan,
    hourly: dict[str, pd.DataFrame],
    daily: dict[str, pd.DataFrame],
    meta: dict[str, dict[str, Any]],
) -> list[Path]:
    """Write CSVs and a metadata JSON; return the files actually written."""
    written: list[Path] = []
    dropped: dict[str, list[str]] = {}
    for kind, by_model in (("hourly", hourly), ("daily", daily)):
        cleaned: dict[str, pd.DataFrame] = {}
        for model, frame in by_model.items():
            if plan.site.drop_empty_columns:
                frame, empty = drop_empty(frame)
                dropped[f"{kind}/{model}"] = empty
            if frame.shape[1] <= len(VALUE_SKIP):
                print(f"  WARNING: {kind}/{model} returned no data, nothing written")
                continue
            cleaned[model] = frame
        if not cleaned:
            continue
        for name, frame in layout_frames(cleaned, plan.site.layout).items():
            path = plan.out_dir / f"{plan.tag}_{kind}_{name}.csv"
            if write_csv(frame, path):
                written.append(path)

    meta_path = plan.out_dir / f"{plan.tag}_meta.json"
    if not meta_path.exists():
        files = [
            str(path) for path in plan.output_paths() if path.suffix == ".csv" and path.is_file()
        ]
        info = {
            "download_version": DOWNLOAD_VERSION,
            "site_id": plan.site.site_id,
            "request": {
                "latitude": plan.site.latitude,
                "longitude": plan.site.longitude,
                "start_date": plan.start_date.isoformat(),
                "end_date": plan.end_date.isoformat(),
                "models": list(plan.site.models),
                "timezone": plan.site.timezone,
                "layout": plan.site.layout,
                "chunk_days": plan.chunk_days,
                "api_url": ARCHIVE_API_URL,
            },
            "variables": {"hourly": list(plan.hourly), "daily": list(plan.daily)},
            "per_model_grid_info": meta,
            "dropped_empty_columns": dropped,
            "files": files,
            "downloaded_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        plan.out_dir.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(
            json.dumps(info, indent=2, default=str) + "\n", encoding="utf-8", newline="\n"
        )
        print(f"  wrote {meta_path}")
        written.append(meta_path)
    return written


def run(plan: DownloadPlan, *, client: Any | None = None) -> list[Path]:
    """Fetch and save one plan; return the written paths.

    When every expected file already exists, no request is made: raw data is
    immutable and re-downloading the same range would only waste API calls.
    """
    expected = plan.output_paths()
    if expected and all(path.is_file() and path.stat().st_size > 0 for path in expected):
        print(f"  all {len(expected)} files exist; nothing to download")
        return []
    hourly, daily, meta = fetch(plan, client=client)
    return save(plan, hourly, daily, meta)


def data_source_warning(site: SiteConfig, data: DataConfig) -> str | None:
    """Warn when the cleaning source is not part of this site's download."""
    if data.source not in site.models:
        return (
            f"configs/data.yaml source={data.source!r} is not in the site's models "
            f"{list(site.models)}; `clean` will not find its files"
        )
    return None
