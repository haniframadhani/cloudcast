#!/usr/bin/env python3
"""Configurable Open-Meteo Historical Weather downloader that saves CSV files.

Everything (site, dates, models, variables, output layout) comes from a YAML site
config; any value can be overridden on the command line.

Examples
--------
    python fetch_open_meteo.py --config configs/sites/<site_id>.yaml
    python fetch_open_meteo.py --config configs/sites/<site_id>.yaml \
        --start-date 2020-01-01 --end-date 2020-12-31 --models era5 --layout wide
    python fetch_open_meteo.py --config <site.yaml> --dry-run     # no network

Output is git-ignored (`data/<site_id>/raw/api/`) so the repo stays slim.
Works on Linux, Windows and macOS (pathlib, UTF-8, "\\n" line endings in every CSV).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yaml

API_URL = "https://archive-api.open-meteo.com/v1/archive"
TIME_VARS = {"sunrise", "sunset"}  # daily variables returned as unix time (int64)
LAYOUTS = ("per_model", "long", "wide")

DEFAULTS: dict = {
    "site_id": None,
    "latitude": None,
    "longitude": None,
    "start_date": None,  # YYYY-MM-DD
    "end_date": None,  # YYYY-MM-DD
    "timezone": "auto",  # IANA name or "auto" (the site config sets it; never hard-code a site)
    "models": ["era5"],
    "hourly": "ml_core",  # preset name, comma list, or YAML list
    "daily": [],  # same; empty = no daily data
    "variables_file": "../variables.yaml",  # relative to the site config file
    "chunk_days": 365,  # split long ranges into requests of this many days (0 = one request)
    "sleep_seconds": 0.5,  # pause between requests (be polite to the free API)
    "layout": "per_model",  # per_model | long | wide
    "drop_empty_columns": True,  # drop columns that are entirely NaN for a model
    "output_dir": "data/{site_id}/raw/api",
    "overwrite": False,  # raw data is immutable: skip files that already exist
    "api_url": API_URL,
    "retries": 5,
    "backoff_factor": 0.2,
    "cache": {"enabled": True, "path": ".cache/openmeteo", "expire_after": -1},
}


# --------------------------------------------------------------------------- config
def parse_date(value, name: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):  # PyYAML turns unquoted 2026-11-24 into a date
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError as exc:
        raise SystemExit(f"{name} must be YYYY-MM-DD, got {value!r}") from exc


def load_presets(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def resolve_vars(spec, presets: dict, label: str) -> list[str]:
    """Preset name, comma-separated string, or list -> list of variable names."""
    if spec in (None, "", "none", []):
        return []
    if isinstance(spec, str):
        if spec in presets:
            return list(presets[spec])
        items = [s.strip() for s in spec.split(",") if s.strip()]
        if len(items) == 1:
            print(
                f"NOTE: {label}: {spec!r} is not a preset; using it as a variable name "
                f"(presets: {sorted(presets)})"
            )
        return items
    return [str(s) for s in spec]


def build_config(args: argparse.Namespace) -> tuple[dict, dict]:
    cfg_path = Path(args.config).expanduser().resolve()
    with cfg_path.open(encoding="utf-8") as fh:
        file_cfg = yaml.safe_load(fh) or {}
    cfg = {**DEFAULTS, **file_cfg}
    cfg["cache"] = {**DEFAULTS["cache"], **(file_cfg.get("cache") or {})}

    overrides = {
        "site_id": args.site_id,
        "latitude": args.latitude,
        "longitude": args.longitude,
        "start_date": args.start_date,
        "end_date": args.end_date,
        "timezone": args.timezone,
        "models": args.models,
        "hourly": args.hourly,
        "daily": args.daily,
        "layout": args.layout,
        "output_dir": args.output_dir,
        "chunk_days": args.chunk_days,
    }
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    if args.overwrite:
        cfg["overwrite"] = True
    if args.no_cache:
        cfg["cache"]["enabled"] = False

    cfg["site_id"] = cfg["site_id"] or cfg_path.stem
    for key in ("latitude", "longitude", "start_date", "end_date"):
        if cfg[key] is None:
            raise SystemExit(f"Missing required setting: {key}")
    cfg["latitude"], cfg["longitude"] = float(cfg["latitude"]), float(cfg["longitude"])
    cfg["start_date"] = parse_date(cfg["start_date"], "start_date")
    cfg["end_date"] = parse_date(cfg["end_date"], "end_date")
    if cfg["start_date"] > cfg["end_date"]:
        raise SystemExit("start_date is after end_date")
    if isinstance(cfg["models"], str):
        cfg["models"] = [m.strip() for m in cfg["models"].split(",") if m.strip()]
    if not cfg["models"]:
        raise SystemExit("models must not be empty")
    if cfg["layout"] not in LAYOUTS:
        raise SystemExit(f"layout must be one of {LAYOUTS}")

    presets = load_presets((cfg_path.parent / cfg["variables_file"]).resolve())
    hourly = resolve_vars(cfg["hourly"], presets.get("hourly", {}), "hourly")
    daily = resolve_vars(cfg["daily"], presets.get("daily", {}), "daily")
    if not hourly and not daily:
        raise SystemExit("Nothing to download: both hourly and daily are empty")
    return cfg, {"hourly": hourly, "daily": daily}


# --------------------------------------------------------------------------- fetching
def date_chunks(start: date, end: date, chunk_days: int):
    if chunk_days <= 0:
        yield start, end
        return
    cur = start
    while cur <= end:
        stop = min(cur + timedelta(days=chunk_days - 1), end)
        yield cur, stop
        cur = stop + timedelta(days=1)


def make_client(cfg: dict):
    """Open-Meteo client with optional on-disk cache and retry on error."""
    import openmeteo_requests  # imported lazily so --dry-run needs no network libs
    from retry_requests import retry

    cache = cfg["cache"]
    if cache["enabled"]:
        import requests_cache

        Path(cache["path"]).parent.mkdir(parents=True, exist_ok=True)
        session = requests_cache.CachedSession(cache["path"], expire_after=cache["expire_after"])
    else:
        import requests

        session = requests.Session()
    session = retry(session, retries=cfg["retries"], backoff_factor=cfg["backoff_factor"])
    return openmeteo_requests.Client(session=session)


def _text(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def block_to_frame(block, names: list[str], tz: str) -> pd.DataFrame:
    """Convert an SDK hourly/daily block into a DataFrame, mapping variables by order."""
    if block.VariablesLength() != len(names):
        raise RuntimeError(
            f"API returned {block.VariablesLength()} variables but {len(names)} were requested"
        )
    index = pd.date_range(
        start=pd.to_datetime(block.Time(), unit="s", utc=True),
        end=pd.to_datetime(block.TimeEnd(), unit="s", utc=True),
        freq=pd.Timedelta(seconds=block.Interval()),
        inclusive="left",
    )
    data: dict = {"time_utc": index}
    for i, name in enumerate(names):
        var = block.Variables(i)
        if name in TIME_VARS:
            data[name] = pd.to_datetime(var.ValuesInt64AsNumpy(), unit="s", utc=True)
        else:
            data[name] = var.ValuesAsNumpy()
    df = pd.DataFrame(data)
    df.insert(1, "time_local", df["time_utc"].dt.tz_convert(tz).dt.strftime("%Y-%m-%dT%H:%M:%S"))
    return df


def download(cfg: dict, variables: dict, client=None) -> tuple[dict, dict, dict]:
    """Return (hourly_by_model, daily_by_model, metadata_by_model)."""
    client = client or make_client(cfg)
    models = cfg["models"]
    parts = {"hourly": {m: [] for m in models}, "daily": {m: [] for m in models}}
    meta: dict = {}
    chunks = list(date_chunks(cfg["start_date"], cfg["end_date"], int(cfg["chunk_days"])))
    for n, (s, e) in enumerate(chunks, 1):
        params = {
            "latitude": cfg["latitude"],
            "longitude": cfg["longitude"],
            "start_date": s.isoformat(),
            "end_date": e.isoformat(),
            "models": models,
            "timezone": cfg["timezone"],
        }
        if variables["hourly"]:
            params["hourly"] = variables["hourly"]
        if variables["daily"]:
            params["daily"] = variables["daily"]
        print(f"[{n}/{len(chunks)}] requesting {s} .. {e}")
        responses = client.weather_api(cfg["api_url"], params=params)
        if len(responses) != len(models):
            raise RuntimeError(
                f"Expected {len(models)} responses (one per model), got {len(responses)}"
            )
        for model, resp in zip(models, responses):  # responses follow the order of `models`
            tz = _text(resp.Timezone())
            meta.setdefault(
                model,
                {
                    "grid_latitude": float(resp.Latitude()),
                    "grid_longitude": float(resp.Longitude()),
                    "elevation_m": float(resp.Elevation()),
                    "timezone": tz,
                    "timezone_abbreviation": _text(resp.TimezoneAbbreviation()),
                    "utc_offset_seconds": int(resp.UtcOffsetSeconds()),
                },
            )
            if variables["hourly"]:
                parts["hourly"][model].append(
                    block_to_frame(resp.Hourly(), variables["hourly"], tz)
                )
            if variables["daily"]:
                parts["daily"][model].append(block_to_frame(resp.Daily(), variables["daily"], tz))
        if n < len(chunks):
            time.sleep(float(cfg["sleep_seconds"]))

    out = {"hourly": {}, "daily": {}}
    for kind in out:
        for model, frames in parts[kind].items():
            if frames:
                df = pd.concat(frames, ignore_index=True)
                df = df.drop_duplicates("time_utc").sort_values("time_utc").reset_index(drop=True)
                out[kind][model] = df
    return out["hourly"], out["daily"], meta


# --------------------------------------------------------------------------- writing
VALUE_SKIP = {"time_utc", "time_local"}


def drop_empty(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    empty = [c for c in df.columns if c not in VALUE_SKIP and df[c].isna().all()]
    return df.drop(columns=empty), empty


def csv_ready(df: pd.DataFrame) -> pd.DataFrame:
    """Format tz-aware datetime columns as ISO-8601 UTC strings (e.g. 2026-11-24T00:00:00Z)."""
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = df[col].dt.tz_convert("UTC").dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return df


def write_csv(df: pd.DataFrame, path: Path, overwrite: bool) -> bool:
    if path.exists() and not overwrite:
        print(f"  exists, skipped (use --overwrite): {path}")
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    csv_ready(df).to_csv(tmp, index=False, encoding="utf-8", lineterminator="\n")
    tmp.replace(path)
    print(f"  wrote {path}  ({len(df)} rows, {df.shape[1]} columns)")
    return True


def layout_frames(frames: dict, layout: str) -> dict:
    """Map output-name -> DataFrame according to the chosen layout."""
    if layout == "per_model":
        return dict(frames)
    if layout == "long":
        return {
            "long": pd.concat(
                [df.assign(model=m) for m, df in frames.items()], ignore_index=True
            ).pipe(lambda d: d[["model"] + [c for c in d.columns if c != "model"]])
        }
    local = pd.concat(frames.values())[["time_utc", "time_local"]].drop_duplicates("time_utc")
    local = local.set_index("time_utc")
    wide = pd.concat(
        [
            df.drop(columns="time_local").set_index("time_utc").add_suffix(f"_{m}")
            for m, df in frames.items()
        ],
        axis=1,
        join="outer",
    ).sort_index()
    wide.insert(0, "time_local", local.reindex(wide.index)["time_local"])
    return {"wide": wide.reset_index()}


def save_all(cfg, variables, hourly, daily, meta) -> list[Path]:
    out_dir = Path(cfg["output_dir"].format(site_id=cfg["site_id"]))
    tag = f"{cfg['site_id']}_{cfg['start_date']}_{cfg['end_date']}"
    written: list[Path] = []
    dropped: dict = {}
    for kind, by_model in (("hourly", hourly), ("daily", daily)):
        cleaned = {}
        for model, df in by_model.items():
            if cfg["drop_empty_columns"]:
                df, empty = drop_empty(df)
                dropped[f"{kind}/{model}"] = empty
            if df.shape[1] <= len(VALUE_SKIP):
                print(f"  WARNING: {kind}/{model} returned no data, nothing written")
                continue
            cleaned[model] = df
        if not cleaned:
            continue
        for name, df in layout_frames(cleaned, cfg["layout"]).items():
            path = out_dir / f"{tag}_{kind}_{name}.csv"
            if write_csv(df, path, cfg["overwrite"]):
                written.append(path)
    info = {
        "site_id": cfg["site_id"],
        "request": {
            k: (str(v) if isinstance(v, date) else v) for k, v in cfg.items() if k != "cache"
        },
        "variables": variables,
        "per_model_grid_info": meta,
        "dropped_empty_columns": dropped,
        "files": [str(p) for p in written],
        "downloaded_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    meta_path = out_dir / f"{tag}_meta.json"
    if not meta_path.exists() or cfg["overwrite"]:
        out_dir.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(
            json.dumps(info, indent=2, default=str), encoding="utf-8", newline="\n"
        )
        print(f"  wrote {meta_path}")
        written.append(meta_path)
    return written


# --------------------------------------------------------------------------- CLI
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--config", required=True, help="site YAML file")
    p.add_argument("--site-id")
    p.add_argument("--latitude", type=float)
    p.add_argument("--longitude", type=float)
    p.add_argument("--start-date")
    p.add_argument("--end-date")
    p.add_argument("--timezone")
    p.add_argument("--models", nargs="+", help="e.g. era5 best_match ecmwf_ifs")
    p.add_argument("--hourly", help="preset name or comma-separated variables ('none' to skip)")
    p.add_argument("--daily", help="preset name or comma-separated variables ('none' to skip)")
    p.add_argument("--layout", choices=LAYOUTS)
    p.add_argument("--output-dir")
    p.add_argument("--chunk-days", type=int)
    p.add_argument("--overwrite", action="store_true", help="replace existing CSV files")
    p.add_argument("--no-cache", action="store_true", help="disable the on-disk request cache")
    p.add_argument("--dry-run", action="store_true", help="print the plan, make no requests")
    return p.parse_args(argv)


def main(argv=None, client=None) -> list[Path]:
    args = parse_args(argv)
    cfg, variables = build_config(args)
    chunks = list(date_chunks(cfg["start_date"], cfg["end_date"], int(cfg["chunk_days"])))
    print(
        f"site={cfg['site_id']}  lat={cfg['latitude']} lon={cfg['longitude']}  tz={cfg['timezone']}"
    )
    print(
        f"dates={cfg['start_date']}..{cfg['end_date']}  requests={len(chunks)}  models={cfg['models']}"
    )
    print(
        f"hourly vars={len(variables['hourly'])}  daily vars={len(variables['daily'])}  layout={cfg['layout']}"
    )
    if cfg["end_date"] > date.today() - timedelta(days=5):
        print("NOTE: the newest ~5 days may be incomplete in the archive API (values can be NaN).")
    if args.dry_run:
        print("dry run: no requests made")
        return []
    hourly, daily, meta = download(cfg, variables, client=client)
    return save_all(cfg, variables, hourly, daily, meta)


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
