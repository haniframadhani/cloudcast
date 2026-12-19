"""Validate model forecasts against station or satellite cloud observations (T7.3).

The training target is a model/reanalysis field. This module optionally joins a
run's ``predictions.parquet`` with independent observation files (CSV or
parquet), reports model-vs-observation and reanalysis-vs-observation point
metrics per split and horizon, and reuses :mod:`cloudcast.probabilistic` for
quantile/classification prediction columns by replacing the label with the
observed cloud cover. All timestamps are UTC; cloud cover is percent (0-100).

Human-run: the agent implements this module, the human runs
``python -m cloudcast validate-observations`` (AGENTS.md rule 11).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from cloudcast.probabilistic import (
    TASK_CLASSIFICATION,
    TASK_QUANTILE,
    probabilistic_block,
    probabilistic_markdown_lines,
)
from cloudcast.utils.config import (
    ObservationsConfig,
    ObservationSourceConfig,
    load_observations,
    load_site,
    project_root,
)
from cloudcast.utils.metrics import CLASS_BINS, CLASS_LABELS, bias, mae, rmse

DEFAULT_TARGET = "cloud_cover"
PREDICTIONS_FILE = "predictions.parquet"
METRICS_FILE = "metrics.json"
REQUIRED_PREDICTION_COLUMNS = (
    "target_time",
    "horizon_h",
    "y_true",
    "y_pred",
    "split",
    "target",
)
OBSERVATION_TIME_COLUMN = "time_utc"
OBSERVATION_CLOUD_COLUMN = "cloud_cover"
EARTH_RADIUS_KM = 6371.0088


class ObservationValidationError(ValueError):
    """Observation data, predictions or config are missing or malformed."""


def haversine_distance_km(
    lat1: float | np.ndarray,
    lon1: float | np.ndarray,
    lat2: float | np.ndarray,
    lon2: float | np.ndarray,
) -> np.ndarray | float:
    """Great-circle distance in km between two lat/lon points (degrees)."""
    lat1_rad = np.radians(np.asarray(lat1, dtype=float))
    lon1_rad = np.radians(np.asarray(lon1, dtype=float))
    lat2_rad = np.radians(np.asarray(lat2, dtype=float))
    lon2_rad = np.radians(np.asarray(lon2, dtype=float))
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    distance = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))
    if np.ndim(distance) == 0:
        return float(distance)
    return distance


def _read_observation_file(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    try:
        if suffix == ".parquet":
            return pd.read_parquet(path)
        if suffix == ".csv":
            return pd.read_csv(path)
        if suffix in (".tsv", ".txt"):
            return pd.read_csv(path, sep="\t")
    except Exception as exc:  # pragma: no cover - backend-specific parse errors
        raise ObservationValidationError(f"failed to read observations {path}: {exc}") from exc
    raise ObservationValidationError(
        f"unsupported observation file type {suffix!r} for {path}; use .csv or .parquet"
    )


def _source_config(config: ObservationsConfig, source_name: str) -> ObservationSourceConfig:
    if source_name not in config.sources:
        raise ObservationValidationError(
            f"unknown observation source {source_name!r}; configured: {sorted(config.sources)}"
        )
    return config.sources[source_name]


def load_observation_table(
    site_id: str,
    source_name: str,
    root: Path | None = None,
    *,
    observations_config: ObservationsConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and normalise one observation source to hourly UTC cloud cover (%).

    Returns a frame with unique timestamps (columns ``time_utc`` and
    ``cloud_cover``) and a report of the applied filters. ``cloud_unit`` may be
    ``percent`` or ``fraction`` (converted ×100). Duplicate timestamps after the
    optional distance filter are averaged. Values outside 0..100 are clipped
    and counted.
    """
    base = Path(root) if root is not None else project_root()
    config = observations_config or load_observations(base)
    source = _source_config(config, source_name)
    site = load_site(site_id, base)

    path = base / source.path.format(site_id=site_id)
    if not path.is_file():
        raise ObservationValidationError(
            f"observation file not found: {path}; place the observation export there "
            f"or update sources.{source_name}.path in configs/observations.yaml"
        )
    raw = _read_observation_file(path)
    report: dict[str, Any] = {
        "source": source_name,
        "path": str(path),
        "format": path.suffix.lower().lstrip("."),
        "cloud_unit": source.cloud_unit,
        "fraction_converted": source.cloud_unit == "fraction",
        "rows_raw": int(len(raw)),
    }
    required = [source.time_column, source.cloud_column]
    if source.max_distance_km is not None:
        if not source.latitude_column or not source.longitude_column:
            raise ObservationValidationError(
                f"source {source_name!r} sets max_distance_km but not latitude_column/"
                "longitude_column"
            )
        required.extend([source.latitude_column, source.longitude_column])
    missing = [name for name in required if name not in raw.columns]
    if missing:
        raise ObservationValidationError(
            f"{path}: missing required column(s): {missing}; found {list(raw.columns)}"
        )

    work = pd.DataFrame(
        {
            "time_utc": pd.to_datetime(raw[source.time_column], utc=True, errors="coerce"),
            "cloud_cover": pd.to_numeric(raw[source.cloud_column], errors="coerce"),
        }
    )
    if source.max_distance_km is not None:
        assert source.latitude_column is not None and source.longitude_column is not None
        work["latitude"] = pd.to_numeric(raw[source.latitude_column], errors="coerce")
        work["longitude"] = pd.to_numeric(raw[source.longitude_column], errors="coerce")

    finite = work["time_utc"].notna() & np.isfinite(work["cloud_cover"].to_numpy(dtype=float))
    work = work.loc[finite].copy()
    report["rows_valid"] = int(len(work))
    if work.empty:
        raise ObservationValidationError(f"{path}: no finite observation rows after parsing")

    if source.cloud_unit == "fraction":
        work["cloud_cover"] = work["cloud_cover"] * 100.0
    clipped = work["cloud_cover"].lt(0.0) | work["cloud_cover"].gt(100.0)
    report["clipped_count"] = int(clipped.sum())
    work["cloud_cover"] = work["cloud_cover"].clip(0.0, 100.0)

    if source.max_distance_km is not None:
        coords_ok = np.isfinite(work["latitude"].to_numpy(dtype=float)) & np.isfinite(
            work["longitude"].to_numpy(dtype=float)
        )
        report["rows_missing_coordinates"] = int((~coords_ok).sum())
        work = work.loc[coords_ok].copy()
        distances = haversine_distance_km(
            site.latitude,
            site.longitude,
            work["latitude"].to_numpy(dtype=float),
            work["longitude"].to_numpy(dtype=float),
        )
        distances = np.asarray(distances, dtype=float)
        within = distances <= float(source.max_distance_km)
        report["distance_filter"] = {
            "enabled": True,
            "max_distance_km": float(source.max_distance_km),
            "rows_before": int(len(work)),
            "rows_after": int(within.sum()),
            "max_distance_km_observed": (float(np.nanmax(distances)) if distances.size else None),
        }
        work = work.loc[within].copy()
    else:
        report["distance_filter"] = {"enabled": False, "max_distance_km": None}

    if work.empty:
        raise ObservationValidationError(
            f"{path}: no observations remain after distance filtering "
            f"(max_distance_km={source.max_distance_km})"
        )

    duplicate_rows = int(work["time_utc"].duplicated().sum())
    report["duplicate_timestamp_rows_averaged"] = duplicate_rows
    if duplicate_rows:
        work = work.groupby("time_utc", as_index=False, sort=True)["cloud_cover"].mean()
    else:
        work = work[["time_utc", "cloud_cover"]].sort_values("time_utc").reset_index(drop=True)
    report["rows"] = int(len(work))
    report["start_utc"] = work["time_utc"].min().isoformat()
    report["end_utc"] = work["time_utc"].max().isoformat()
    return work, report


def _load_predictions(run_dir: Path, target: str) -> pd.DataFrame:
    path = run_dir / PREDICTIONS_FILE
    if not path.is_file():
        raise ObservationValidationError(
            f"{path} not found; run `python -m cloudcast train` first and keep the "
            "predictions.parquet file"
        )
    frame = pd.read_parquet(path)
    missing = [name for name in REQUIRED_PREDICTION_COLUMNS if name not in frame.columns]
    if missing:
        raise ObservationValidationError(
            f"{path}: predictions are missing columns: {', '.join(missing)}"
        )
    frame = frame.copy()
    frame["target_time"] = pd.to_datetime(frame["target_time"], utc=True)
    horizon = pd.to_numeric(frame["horizon_h"], errors="coerce")
    if not np.isfinite(horizon.to_numpy(dtype=float)).all():
        raise ObservationValidationError(f"{path}: non-finite horizon_h values")
    frame["horizon_h"] = horizon.astype("int64")
    for column in ("y_true", "y_pred"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    selected = frame.loc[frame["target"].astype(str) == str(target)].copy()
    if selected.empty:
        available = sorted(frame["target"].astype(str).unique())
        raise ObservationValidationError(
            f"{path}: no prediction rows for target {target!r}; available: {available}"
        )
    return selected.reset_index(drop=True)


def _run_metadata(run_dir: Path, predictions: pd.DataFrame) -> dict[str, Any]:
    """Read task/quantiles from metrics/config, falling back to prediction columns."""
    metrics: dict[str, Any] = {}
    metrics_path = run_dir / METRICS_FILE
    if metrics_path.is_file():
        try:
            loaded = json.loads(metrics_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                metrics = loaded
        except json.JSONDecodeError:
            metrics = {}
    config: dict[str, Any] = {}
    config_path = run_dir / "config.yaml"
    if config_path.is_file():
        try:
            loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                config = loaded
        except yaml.YAMLError:
            config = {}
    model_config = config.get("model") if isinstance(config.get("model"), dict) else {}

    task = metrics.get("task") or model_config.get("task") or config.get("task")
    raw_quantiles = (
        metrics.get("quantiles") or model_config.get("quantiles") or config.get("quantiles") or ()
    )
    quantiles = tuple(float(level) for level in raw_quantiles)
    columns = {str(column) for column in predictions.columns}
    if task is None:
        if any(column.startswith("y_prob_") for column in columns):
            task = TASK_CLASSIFICATION
        elif (
            any(column.startswith("y_q") for column in columns)
            or model_config.get("loss") == "pinball"
        ):
            task = TASK_QUANTILE
        else:
            task = "regression"
    if task == TASK_QUANTILE and not quantiles:
        levels = sorted(
            float(match.group(1)) / 100.0
            for column in columns
            if (match := re.fullmatch(r"y_q(\d+(?:\.\d+)?)", column)) is not None
        )
        quantiles = tuple(levels)
    return {"task": str(task), "quantiles": quantiles, "metrics": metrics}


def join_observations(
    predictions: pd.DataFrame,
    observations: pd.DataFrame,
    *,
    tolerance_minutes: int = 0,
) -> pd.DataFrame:
    """Join prediction target times with observations (exact or nearest tolerance).

    Rows whose prediction has no observation within ``tolerance_minutes`` are
    dropped. The result adds ``observation_time``, ``y_obs`` and
    ``time_diff_minutes`` to the prediction frame.
    """
    if tolerance_minutes < 0:
        raise ObservationValidationError("time_tolerance_minutes must be >= 0")
    pred = predictions.copy()
    pred["target_time"] = pd.to_datetime(pred["target_time"], utc=True)
    obs = observations.rename(
        columns={
            OBSERVATION_TIME_COLUMN: "observation_time",
            OBSERVATION_CLOUD_COLUMN: "y_obs",
        }
    ).copy()
    obs["observation_time"] = pd.to_datetime(obs["observation_time"], utc=True)
    obs = obs[["observation_time", "y_obs"]].dropna(subset=["observation_time"])
    obs = obs.sort_values("observation_time", kind="mergesort").reset_index(drop=True)
    if obs["observation_time"].duplicated().any():
        raise ObservationValidationError("observations must have unique timestamps")

    if tolerance_minutes == 0:
        joined = pred.merge(
            obs,
            left_on="target_time",
            right_on="observation_time",
            how="inner",
            validate="many_to_one",
        )
    else:
        ordered = pred.assign(_row_order=np.arange(len(pred), dtype=np.int64)).sort_values(
            "target_time", kind="mergesort"
        )
        joined = pd.merge_asof(
            ordered,
            obs,
            left_on="target_time",
            right_on="observation_time",
            direction="nearest",
            tolerance=pd.Timedelta(minutes=int(tolerance_minutes)),
            allow_exact_matches=True,
        )
        joined = (
            joined.dropna(subset=["observation_time"])
            .sort_values("_row_order", kind="mergesort")
            .drop(columns="_row_order")
        )
    joined = joined.dropna(subset=["y_obs"]).reset_index(drop=True)
    joined["time_diff_minutes"] = (
        joined["target_time"] - joined["observation_time"]
    ).abs().dt.total_seconds() / 60.0
    return joined


def _finite_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def _point_metrics(actual: pd.Series, forecast: pd.Series) -> dict[str, Any]:
    a = pd.to_numeric(actual, errors="coerce").to_numpy(dtype=float)
    f = pd.to_numeric(forecast, errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(a) & np.isfinite(f)
    return {
        "mae": _finite_or_none(mae(a, f)),
        "rmse": _finite_or_none(rmse(a, f)),
        "bias": _finite_or_none(bias(a, f)),
        "n": int(valid.sum()),
    }


def _skill_vs_reanalysis(model_block: dict[str, Any], reanalysis_block: dict[str, Any]):
    model_mae = model_block.get("mae")
    reanalysis_mae = reanalysis_block.get("mae")
    if model_mae is None or reanalysis_mae is None or reanalysis_mae == 0:
        return None
    return _finite_or_none(1.0 - float(model_mae) / float(reanalysis_mae))


def _split_block(
    frame: pd.DataFrame,
    *,
    task: str,
    quantiles: tuple[float, ...],
) -> dict[str, Any]:
    model = _point_metrics(frame["y_obs"], frame["y_pred"])
    reanalysis = _point_metrics(frame["y_obs"], frame["y_true"])
    per_horizon: list[dict[str, Any]] = []
    for horizon, group in frame.groupby("horizon_h", sort=True):
        model_block = _point_metrics(group["y_obs"], group["y_pred"])
        reanalysis_block = _point_metrics(group["y_obs"], group["y_true"])
        per_horizon.append(
            {
                "horizon_h": int(horizon),
                "model": model_block,
                "reanalysis": reanalysis_block,
                "skill_vs_reanalysis": _skill_vs_reanalysis(model_block, reanalysis_block),
            }
        )
    block: dict[str, Any] = {
        "matched_rows": int(len(frame)),
        "model": model,
        "reanalysis": reanalysis,
        "skill_vs_reanalysis": _skill_vs_reanalysis(model, reanalysis),
        "per_horizon": per_horizon,
    }
    if task in (TASK_QUANTILE, TASK_CLASSIFICATION):
        prob_frame = frame.copy()
        prob_frame["y_true"] = frame["y_obs"]
        try:
            probabilistic = probabilistic_block(
                prob_frame,
                task,
                quantiles=quantiles,
                bins=CLASS_BINS,
                labels=CLASS_LABELS,
            )
        except ValueError as exc:
            raise ObservationValidationError(
                f"could not compute probabilistic observation metrics: {exc}"
            ) from exc
        if probabilistic is not None:
            block["probabilistic"] = probabilistic
    return block


def build_observation_validation_report(
    site_id: str,
    run_id: str,
    predictions: pd.DataFrame,
    observations: pd.DataFrame,
    *,
    source_name: str,
    observation_report: dict[str, Any],
    target: str = DEFAULT_TARGET,
    task: str = "regression",
    quantiles: tuple[float, ...] = (),
    tolerance_minutes: int = 0,
) -> dict[str, Any]:
    """Join predictions/observations and build the JSON-serialisable report."""
    joined = join_observations(
        predictions,
        observations,
        tolerance_minutes=tolerance_minutes,
    )
    if joined.empty:
        raise ObservationValidationError(
            "predictions and observations share no target timestamps"
            + (f" within ±{tolerance_minutes} min" if tolerance_minutes else "")
        )
    splits: dict[str, Any] = {}
    for split_name in ("val", "test"):
        subset = joined.loc[joined["split"].astype(str) == split_name]
        if subset.empty:
            continue
        splits[str(split_name)] = _split_block(
            subset,
            task=task,
            quantiles=tuple(quantiles),
        )
    for split_name in sorted(set(joined["split"].astype(str)) - {"val", "test"}):
        subset = joined.loc[joined["split"].astype(str) == split_name]
        if not subset.empty:
            splits[split_name] = _split_block(
                subset,
                task=task,
                quantiles=tuple(quantiles),
            )
    if not splits:
        raise ObservationValidationError("no prediction rows matched supported splits")
    return {
        "site_id": site_id,
        "run_id": run_id,
        "target": target,
        "source": source_name,
        "task": task,
        "quantiles": list(quantiles),
        "time_tolerance_minutes": int(tolerance_minutes),
        "prediction_rows": int(len(predictions)),
        "matched_rows": int(len(joined)),
        "observations": observation_report,
        "splits": splits,
    }


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(number):
        return "n/a"
    return f"{number:.{digits}f}"


def render_observation_markdown(report: dict[str, Any]) -> str:
    """Render a concise Markdown summary of an observation validation report."""
    lines = [
        f"# Observation validation — {report['site_id']} — {report['run_id']}",
        "",
        f"- Source: `{report['source']}` (`{report['observations']['path']}`)",
        f"- Target: `{report['target']}` · task `{report['task']}`",
        f"- Prediction rows: {report['prediction_rows']} · "
        f"matched with observations: {report['matched_rows']}",
    ]
    observations = report["observations"]
    lines.append(
        f"- Observation rows: {observations['rows_raw']} raw, "
        f"{observations.get('rows_valid', 0)} valid, {observations['rows']} used; "
        f"clipped {observations.get('clipped_count', 0)}, "
        f"duplicate timestamps averaged "
        f"{observations.get('duplicate_timestamp_rows_averaged', 0)}"
    )
    distance = observations.get("distance_filter") or {}
    if distance.get("enabled"):
        lines.append(
            f"- Distance filter: <= {distance['max_distance_km']} km from the site "
            f"({distance['rows_before']} → {distance['rows_after']} rows)"
        )
    if report.get("time_tolerance_minutes"):
        lines.append(f"- Time tolerance: ±{report['time_tolerance_minutes']} min (nearest)")
    lines.append("")
    for split_name, block in report["splits"].items():
        lines.append(f"## `{split_name}` (n={block['matched_rows']})")
        model = block["model"]
        reanalysis = block["reanalysis"]
        lines.append(
            f"- **Model vs observations**: MAE {_fmt(model['mae'])} · "
            f"RMSE {_fmt(model['rmse'])} · bias {_fmt(model['bias'])} · n {model['n']}"
        )
        lines.append(
            f"- **Reanalysis vs observations**: MAE {_fmt(reanalysis['mae'])} · "
            f"RMSE {_fmt(reanalysis['rmse'])} · bias {_fmt(reanalysis['bias'])} · "
            f"n {reanalysis['n']}"
        )
        lines.append(
            "- Skill of model vs reanalysis (1 − model MAE / reanalysis MAE; "
            f"positive = model closer to observations): {_fmt(block['skill_vs_reanalysis'])}"
        )
        lines.append("")
        lines.append("| h | model MAE | reanalysis MAE | model bias | reanalysis bias | n |")
        lines.append("|---|---|---|---|---|---|")
        for row in block["per_horizon"]:
            lines.append(
                f"| {row['horizon_h']} | {_fmt(row['model']['mae'], 2)} | "
                f"{_fmt(row['reanalysis']['mae'], 2)} | {_fmt(row['model']['bias'], 2)} | "
                f"{_fmt(row['reanalysis']['bias'], 2)} | {row['model']['n']} |"
            )
        lines.append("")
        probabilistic = block.get("probabilistic")
        if probabilistic is not None:
            lines.extend(
                probabilistic_markdown_lines(
                    report["target"],
                    split_name,
                    probabilistic,
                    report["task"],
                )
            )
            lines.append("")
    lines.append(
        "Point metrics are in percent cloud-cover units. Observations are independent "
        "of the reanalysis training target; treat matched-row counts as the effective "
        "sample size."
    )
    return "\n".join(lines) + "\n"


def validate_observations(
    site_id: str,
    run_id: str,
    root: Path | None = None,
    *,
    source: str | None = None,
    target: str = DEFAULT_TARGET,
) -> dict[str, Any]:
    """Validate one run against an observation source; write JSON + Markdown.

    Outputs go to
    ``experiments/<site_id>/<run_id>/observation_validation_<source>.{json,md}``.
    """
    base = Path(root) if root is not None else project_root()
    load_site(site_id, base)
    observations_config = load_observations(base)
    source_name = source or observations_config.default_source
    if not source_name:
        raise ObservationValidationError(
            "no observation source given and default_source is not set in configs/observations.yaml"
        )
    source_config = _source_config(observations_config, source_name)
    run_dir = base / "experiments" / site_id / run_id
    if not run_dir.is_dir():
        raise ObservationValidationError(
            f"run directory not found: {run_dir}; run `python -m cloudcast train` first"
        )
    predictions = _load_predictions(run_dir, target)
    observations, observation_report = load_observation_table(
        site_id,
        source_name,
        base,
        observations_config=observations_config,
    )
    metadata = _run_metadata(run_dir, predictions)
    report = build_observation_validation_report(
        site_id,
        run_id,
        predictions,
        observations,
        source_name=source_name,
        observation_report=observation_report,
        target=target,
        task=metadata["task"],
        quantiles=tuple(metadata["quantiles"]),
        tolerance_minutes=source_config.time_tolerance_minutes,
    )

    json_path = run_dir / f"observation_validation_{source_name}.json"
    md_path = run_dir / f"observation_validation_{source_name}.md"
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(
        render_observation_markdown(report),
        encoding="utf-8",
        newline="\n",
    )
    return report
