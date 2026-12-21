"""Package-driven inference for exported cloudcast models (Phase 8).

``run_prediction`` loads and verifies one exported bundle under
``models/<site_id>/<version>/`` and produces forecasts from a cleaned interim
table.  It never fits, fine-tunes or updates a model, and never writes to
``models/`` or ``experiments/``.  Sequence bundles run through the portable
ONNX runtime when exported (falling back to saved PyTorch weights only for
legacy pre-ONNX bundles); tabular bundles use native LightGBM/Ridge files.

All prediction commands are human-run (AGENTS.md rule 11).
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cloudcast.data.clean import build_table, write_interim
from cloudcast.data.climate import clean_climate, download_climate, maybe_site_climate_features
from cloudcast.data.download import plan_download
from cloudcast.data.download import run as download_run
from cloudcast.data.nwp import maybe_site_nwp_features
from cloudcast.features.build import load_interim
from cloudcast.features.dataset import HORIZON_COLUMN, build_direct_dataset
from cloudcast.features.lags import build_issue_features
from cloudcast.features.windows import build_sequence_channels, build_target_features
from cloudcast.models.sequence_bundle import BundleError as SequenceBundleError
from cloudcast.models.sequence_bundle import SequenceModelBundle
from cloudcast.models.tabular_bundle import BundleError as TabularBundleError
from cloudcast.models.tabular_bundle import TabularModelBundle
from cloudcast.packaging import (
    CONFIG_FILE,
    METRICS_FILE,
    PackagingError,
    library_version_warnings,
    resolve_model_path,
    verify_package,
)
from cloudcast.utils.config import (
    FEATURE_GROUPS,
    FeaturesConfig,
    load_data,
    load_site,
    project_root,
)
from cloudcast.utils.metrics import CLASS_LABELS, quantile_column

FORECAST_VERSION = 1
FORECAST_CSV = "forecast.csv"
FORECAST_JSON = "forecast.json"
FORECAST_MD = "forecast.md"
BASE_COLUMNS = (
    "issue_time",
    "target_time",
    "horizon_h",
    "target",
    "target_role",
    "is_primary",
    "y_pred",
)


class InferenceError(ValueError):
    """The bundle, snapshot config, interim data or forecast request is invalid."""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise InferenceError(f"file not found: {path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise InferenceError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise InferenceError(f"{path}: expected a JSON object")
    return payload


def _read_config(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - base dependency
        raise InferenceError("PyYAML is required to read the package config snapshot") from exc
    try:
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise InferenceError(f"bundle config snapshot not found: {path}") from exc
    except (OSError, yaml.YAMLError) as exc:
        raise InferenceError(f"cannot read bundle config snapshot {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise InferenceError(f"{path}: expected a YAML mapping")
    return payload


def _iso(value: Any) -> str:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp.isoformat()


def parse_issue_time(value: str | pd.Timestamp) -> pd.Timestamp:
    """Parse an ISO-8601 issue time as UTC; naive values are taken as UTC."""
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise InferenceError(
            f"invalid issue time {value!r}; use an ISO-8601 UTC timestamp"
        ) from exc
    if pd.isna(timestamp):
        raise InferenceError(f"invalid issue time {value!r}")
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def select_issue_time(
    table: pd.DataFrame,
    issue_time: str | pd.Timestamp | None = None,
) -> pd.Timestamp:
    """Return the explicit issue time or the latest row with any non-NaN value."""
    if len(table.index) == 0:
        raise InferenceError("interim table is empty; cannot select an issue time")
    if len(table.columns) == 0:
        raise InferenceError("interim table has no value columns")
    index = pd.DatetimeIndex(table.index)
    if index.tz is None:
        index = index.tz_localize("UTC")
    elif str(index.tz) != "UTC":
        index = index.tz_convert("UTC")
    if issue_time is not None:
        timestamp = parse_issue_time(issue_time)
        if timestamp not in index:
            raise InferenceError(
                f"issue time {timestamp.isoformat()} not found in interim table "
                f"({index.min().isoformat()} .. {index.max().isoformat()})"
            )
        return timestamp
    values = table.to_numpy(dtype=float, na_value=np.nan)
    valid_rows = np.isfinite(values).any(axis=1)
    if not bool(valid_rows.any()):
        raise InferenceError("interim table has no valid (non-NaN) rows")
    position = int(np.flatnonzero(valid_rows)[-1])
    return index[position]


REFRESH_OVERLAP_DAYS = 7


def _latest_known_timestamp(site: Any, source: str, base: Path) -> pd.Timestamp | None:
    """Latest UTC timestamp present in existing raw CSVs or the interim parquet."""
    latest: pd.Timestamp | None = None
    interim = base / "data" / site.site_id / "interim" / f"{source}_hourly.parquet"
    try:
        data = load_data(base)
        interim = base / data.interim_dir.format(site_id=site.site_id) / f"{source}_hourly.parquet"
    except Exception:  # pragma: no cover - config already loaded by caller
        pass
    if interim.is_file():
        try:
            frame = pd.read_parquet(interim, columns=["time_utc"])
            timestamps = pd.to_datetime(frame["time_utc"], utc=True)
            if len(timestamps):
                latest = timestamps.max()
        except Exception:  # pragma: no cover - corrupt interim falls back to raw files
            pass
    raw_dir = site.raw_dir(base)
    for path in sorted(raw_dir.glob(f"*_hourly_{source}.csv")):
        try:
            frame = pd.read_csv(path, usecols=["time_utc"])
            timestamps = pd.to_datetime(frame["time_utc"], utc=True)
            if len(timestamps):
                candidate = timestamps.max()
                if latest is None or candidate > latest:
                    latest = candidate
        except Exception:
            continue
    return latest


def _bundle_uses_climate(config: dict[str, Any]) -> bool:
    if config.get("climate_features"):
        return True
    candidates = [config.get("feature_groups")]
    features = config.get("features")
    if isinstance(features, dict):
        candidates.append(features.get("feature_groups"))
    model = config.get("model")
    if isinstance(model, dict):
        candidates.append(model.get("feature_groups"))
    for group_map in candidates:
        if isinstance(group_map, dict) and bool(group_map.get("climate")):
            return True
    return False


def refresh_site_data(
    site_id: str,
    root: Path | None = None,
    *,
    end_date: date | None = None,
    refresh_climate: bool = False,
) -> Path:
    """Download the newest missing history and rebuild the interim parquet.

    Raw files stay immutable: a new tail request is written under its own
    date-tagged filename and cleaning deduplicates overlapping hours in favour
    of the newer file. When ``refresh_climate`` is true, changed climate index
    files are also written as immutable snapshots and re-cleaned.
    """
    base = Path(root) if root is not None else project_root()
    site = load_site(site_id, base)
    data = load_data(base)
    today_utc = datetime.now(UTC).date()
    end = end_date if end_date is not None else max(today_utc, site.end_date)
    raw_dir = site.raw_dir(base)
    has_raw = bool(sorted(raw_dir.glob(f"*_hourly_{data.source}.csv")))
    plan = None
    if not has_raw:
        plan = plan_download(site_id, base, start_date=site.start_date, end_date=end)
        download_run(plan)
    else:
        latest_ts = _latest_known_timestamp(site, data.source, base)
        latest = latest_ts.date() if latest_ts is not None else site.end_date
        if latest < end:
            start = max(site.start_date, latest - timedelta(days=REFRESH_OVERLAP_DAYS))
            plan = plan_download(site_id, base, start_date=start, end_date=end)
            download_run(plan)
    if refresh_climate and (base / "configs" / "climate.yaml").is_file():
        download_climate(site_id, base, refresh=True)
        clean_climate(site_id, base)
    table, report = build_table(site.raw_dir(base), data.source)
    interim_dir = base / data.interim_dir.format(site_id=site_id)
    return write_interim(table, report, interim_dir)


def _int_tuple(value: Any, name: str) -> tuple[int, ...]:
    if value in (None, ""):
        return ()
    if not isinstance(value, (list, tuple)):
        raise InferenceError(f"bundle config snapshot: {name} must be a list of integers")
    try:
        numbers = tuple(int(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise InferenceError(f"bundle config snapshot: {name} must contain integers") from exc
    return numbers


def _feature_config_from_snapshot(
    config: dict[str, Any],
) -> tuple[FeaturesConfig, dict[str, bool]]:
    """Rebuild the training FeaturesConfig and effective feature groups from config.yaml."""
    raw = config.get("features")
    if not isinstance(raw, dict):
        raise InferenceError("bundle config snapshot is missing the 'features' mapping")
    raw_targets = raw.get("targets") if raw.get("targets") is not None else config.get("targets")
    targets = tuple(str(name) for name in (raw_targets or ()))
    raw_horizons = (
        raw.get("horizons_h") if raw.get("horizons_h") is not None else config.get("horizons_h")
    )
    horizons = _int_tuple(raw_horizons, "horizons_h")
    lags = _int_tuple(raw.get("lags_h"), "lags_h")
    rolling_windows = _int_tuple(raw.get("rolling_windows_h"), "rolling_windows_h")
    exogenous_lags = _int_tuple(raw.get("exogenous_lags_h"), "exogenous_lags_h")
    rolling_stats_raw = raw.get("rolling_stats")
    if rolling_stats_raw in (None, ""):
        rolling_stats = ("mean", "std")
    elif isinstance(rolling_stats_raw, str):
        rolling_stats = tuple(part.strip() for part in rolling_stats_raw.split(",") if part.strip())
    elif isinstance(rolling_stats_raw, (list, tuple)):
        rolling_stats = tuple(str(item) for item in rolling_stats_raw)
    else:
        raise InferenceError("bundle config snapshot: rolling_stats must be a list")
    if not targets:
        raise InferenceError("bundle config snapshot is missing target names")
    if not horizons or min(horizons) < 1:
        raise InferenceError("bundle config snapshot is missing positive horizons_h")
    if not lags or min(lags) < 1:
        raise InferenceError("bundle config snapshot is missing positive lags_h")
    if any(value < 1 for value in rolling_windows):
        raise InferenceError("bundle config snapshot: rolling_windows_h must be >= 1")
    if any(value < 1 for value in exogenous_lags):
        raise InferenceError("bundle config snapshot: exogenous_lags_h must be >= 1")

    raw_groups = raw.get("feature_groups") or {}
    if not isinstance(raw_groups, dict):
        raise InferenceError("bundle config snapshot: features.feature_groups must be a mapping")
    unknown = sorted(set(raw_groups) - set(FEATURE_GROUPS))
    if unknown:
        raise InferenceError(f"bundle config snapshot: unknown feature group(s): {unknown}")
    # Older snapshots pre-date the climate group: missing keys mean disabled so
    # inference never adds features the model was not trained with.
    groups = {name: bool(raw_groups.get(name, False)) for name in FEATURE_GROUPS}

    def apply_overrides(value: Any, label: str) -> None:
        if value in (None, ""):
            return
        if not isinstance(value, dict):
            raise InferenceError(f"bundle config snapshot: {label} must be a mapping")
        unknown_names = sorted(set(value) - set(FEATURE_GROUPS))
        if unknown_names:
            raise InferenceError(
                f"bundle config snapshot: unknown feature group(s) in {label}: {unknown_names}"
            )
        groups.update({str(name): bool(enabled) for name, enabled in value.items()})

    apply_overrides(config.get("feature_groups"), "feature_groups")
    model_cfg = config.get("model") if isinstance(config.get("model"), dict) else {}
    apply_overrides(model_cfg.get("feature_groups"), "model.feature_groups")

    features = FeaturesConfig(
        targets=targets,
        horizons_h=horizons,
        lags_h=lags,
        rolling_windows_h=rolling_windows,
        rolling_stats=rolling_stats,
        exogenous_lags_h=exogenous_lags,
        feature_groups=groups,
    )
    return features, dict(groups)


def _climate_features(
    site_id: str,
    index: pd.DatetimeIndex,
    root: Path,
    config: dict[str, Any],
    groups: dict[str, bool],
) -> pd.DataFrame | None:
    if not groups.get("climate", False):
        return None
    climate = maybe_site_climate_features(site_id, index, root)
    if climate is None and config.get("climate_features"):
        raise InferenceError(
            "bundle was trained with climate features but interim climate data was not found; "
            f"run `python -m cloudcast build-climate --site {site_id}` first"
        )
    return climate


def _nwp_features(
    site_id: str,
    horizons: list[int],
    root: Path,
    config: dict[str, Any],
    *,
    needs_nwp: bool,
) -> pd.DataFrame | None:
    if not needs_nwp:
        return None
    result = maybe_site_nwp_features(site_id, horizons, root)
    if result is None:
        raise InferenceError(
            "bundle uses NWP horizon features but configs/nwp.yaml was not found; "
            f"run `python -m cloudcast download-nwp --site {site_id}` and "
            f"`python -m cloudcast clean-nwp --site {site_id}` first"
        )
    nwp, _ = result
    expected = config.get("nwp_horizon_features")
    if isinstance(expected, list) and expected:
        missing = sorted(set(str(name) for name in expected) - set(nwp.columns))
        if missing:
            raise InferenceError(f"NWP interim features are missing columns: {missing}")
    return nwp


def _source_snapshot(config: dict[str, Any], manifest: dict[str, Any]) -> str | None:
    data = config.get("data") if isinstance(config.get("data"), dict) else {}
    source = data.get("source") or manifest.get("source")
    return None if source in (None, "") else str(source)


def _primary_targets(
    manifest: dict[str, Any],
    config: dict[str, Any],
    metrics: dict[str, Any],
    fallback: tuple[str, ...],
) -> set[str]:
    for candidate in (
        manifest.get("primary_targets"),
        metrics.get("primary_targets"),
        config.get("primary_targets"),
    ):
        if isinstance(candidate, (list, tuple)) and candidate:
            return {str(name) for name in candidate}
    return set(fallback)


def _target_role(target: str, primary: set[str]) -> tuple[str, bool]:
    is_primary = target in primary
    return ("primary" if is_primary else "auxiliary", is_primary)


def _tabular_bundles(
    model_path: Path,
    manifest: dict[str, Any],
    site: Any,
) -> list[tuple[int, TabularModelBundle]]:
    components = (manifest.get("components") or {}).get("tabular")
    if not isinstance(components, list) or not components:
        raise InferenceError("tabular bundle manifest has no component list")
    base = model_path.resolve()
    loaded: list[tuple[int, TabularModelBundle]] = []
    for component in components:
        if not isinstance(component, dict):
            raise InferenceError("tabular manifest component must be a mapping")
        relative = str(component.get("path") or "").strip()
        if not relative:
            raise InferenceError("tabular manifest component is missing a path")
        candidate = (model_path / relative).resolve()
        try:
            candidate.relative_to(base)
        except ValueError as exc:
            raise InferenceError(
                f"tabular component path escapes the bundle directory: {relative!r}"
            ) from exc
        try:
            bundle = TabularModelBundle.load(
                candidate,
                expected_site_id=site.site_id,
                expected_latitude=site.latitude,
                expected_longitude=site.longitude,
            )
        except TabularBundleError as exc:
            raise InferenceError(f"invalid tabular bundle at {candidate}: {exc}") from exc
        declared_horizon = component.get("horizon_h")
        horizon = (
            int(declared_horizon)
            if declared_horizon is not None
            else int(bundle.horizons[0])
            if bundle.horizons
            else -1
        )
        if bundle.horizons and horizon not in bundle.horizons:
            raise InferenceError(
                f"tabular bundle {candidate} horizon {horizon} is not in {bundle.horizons}"
            )
        if horizon < 1:
            raise InferenceError(f"tabular bundle {candidate} has no valid horizon")
        if str(component.get("target") or bundle.target) != bundle.target:
            raise InferenceError(
                f"tabular manifest target {component.get('target')!r} does not match "
                f"bundle target {bundle.target!r}"
            )
        loaded.append((horizon, bundle))
    return loaded


def _feature_matrix(
    dataset: Any,
    bundle: TabularModelBundle,
    *,
    horizon: int,
) -> pd.DataFrame:
    frame = dataset.frame
    subset = frame[frame[HORIZON_COLUMN].astype(int) == int(horizon)]
    if len(subset) != 1:
        raise InferenceError(
            f"expected one feature row for target {bundle.target!r} horizon {horizon}, "
            f"got {len(subset)}"
        )
    dataset_names = set(dataset.feature_names)
    bundle_names = set(bundle.feature_names)
    missing = sorted(bundle_names - dataset_names)
    extra = sorted(dataset_names - bundle_names)
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing {missing}")
        if extra:
            details.append(f"unexpected {extra}")
        raise InferenceError(
            f"feature mismatch for target {bundle.target!r} horizon {horizon}: "
            + "; ".join(details)
        )
    matrix = subset[list(bundle.feature_names)].to_numpy(dtype=np.float32)
    return pd.DataFrame(matrix, columns=list(bundle.feature_names))


def _predict_tabular(
    site_id: str,
    site: Any,
    model_path: Path,
    manifest: dict[str, Any],
    config: dict[str, Any],
    metrics: dict[str, Any],
    table: pd.DataFrame,
    source: str,
    issue_time: pd.Timestamp,
    features: FeaturesConfig,
    groups: dict[str, bool],
    root: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    del source
    bundles = _tabular_bundles(model_path, manifest, site)
    target_order: list[str] = []
    for name in manifest.get("targets") or ():
        if str(name) not in target_order:
            target_order.append(str(name))
    for _, bundle in bundles:
        if bundle.target not in target_order:
            target_order.append(bundle.target)
    horizons = sorted({horizon for horizon, _ in bundles})
    history = table.loc[:issue_time]
    issue_features, _ = build_issue_features(
        history,
        features,
        site,
        feature_groups=groups,
        climate_features=_climate_features(site_id, history.index, root, config, groups),
    )
    needs_nwp = (
        bool((config.get("model") or {}).get("use_nwp", False))
        or bool(config.get("nwp_horizon_features"))
        or any(
            str(name).startswith("nwp_") for _, bundle in bundles for name in bundle.feature_names
        )
    )
    nwp = _nwp_features(site_id, horizons, root, config, needs_nwp=needs_nwp)
    targets = [name for name in target_order if any(b.target == name for _, b in bundles)]
    dataset = build_direct_dataset(
        issue_features,
        history,
        features,
        site,
        horizons,
        issue_index=pd.DatetimeIndex([issue_time]),
        targets=targets,
        feature_groups=groups,
        drop_missing_labels=False,
        horizon_features=nwp,
    )
    primary = _primary_targets(manifest, config, metrics, tuple(targets))
    order = {name: index for index, name in enumerate(targets)}
    bundles.sort(key=lambda item: (order.get(item[1].target, len(order)), item[0]))
    rows: list[dict[str, Any]] = []
    kinds: list[str] = []
    for horizon, bundle in bundles:
        X = _feature_matrix(dataset, bundle, horizon=horizon)
        role, is_primary = _target_role(bundle.target, primary)
        row: dict[str, Any] = {
            "issue_time": _iso(issue_time),
            "target_time": _iso(issue_time + pd.Timedelta(hours=int(horizon))),
            "horizon_h": int(horizon),
            "target": bundle.target,
            "target_role": role,
            "is_primary": is_primary,
            "y_pred": float(np.asarray(bundle.predict(X), dtype=float)[0]),
        }
        if bundle.kind == "lightgbm_quantile":
            values = np.asarray(bundle.predict_quantiles(X), dtype=float)[0]
            levels = tuple(float(level) for level in bundle.quantiles)
            if len(values) != len(levels):
                raise InferenceError(
                    f"target {bundle.target!r} horizon {horizon}: quantile count mismatch"
                )
            for level, value in zip(levels, values, strict=True):
                row[quantile_column(level)] = float(value)
        elif bundle.kind == "lightgbm_classifier":
            probabilities = np.asarray(bundle.predict_proba(X), dtype=float)[0]
            labels = tuple(bundle.class_labels or CLASS_LABELS)
            if len(labels) != len(probabilities):
                raise InferenceError(
                    f"target {bundle.target!r} horizon {horizon}: class probability mismatch"
                )
            for label, probability in zip(labels, probabilities, strict=True):
                row[f"y_prob_{label}"] = float(probability)
            row["y_class_pred"] = str(labels[int(np.argmax(probabilities))])
        kinds.append(bundle.kind)
        rows.append(row)
    frame = pd.DataFrame(rows)
    if not frame.empty:
        extra_columns = [name for name in frame.columns if name not in BASE_COLUMNS]
        frame = frame[list(BASE_COLUMNS) + extra_columns]
    meta = {
        "backend": "native",
        "bundles": len(bundles),
        "kinds": sorted(set(kinds)),
    }
    return frame, meta


def _predict_sequence(
    site_id: str,
    site: Any,
    model_path: Path,
    manifest: dict[str, Any],
    config: dict[str, Any],
    metrics: dict[str, Any],
    table: pd.DataFrame,
    source: str,
    issue_time: pd.Timestamp,
    features: FeaturesConfig,
    groups: dict[str, bool],
    root: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    del source
    sequence_dir = model_path / "sequence"
    try:
        bundle = SequenceModelBundle.load(
            sequence_dir,
            expected_site_id=site.site_id,
            expected_latitude=site.latitude,
            expected_longitude=site.longitude,
            backend="auto",
        )
    except SequenceBundleError as exc:
        raise InferenceError(f"invalid sequence bundle at {sequence_dir}: {exc}") from exc

    window_h = int(bundle.window_h)
    window_index = pd.date_range(end=issue_time, periods=window_h, freq="h", tz="UTC")
    history = table.loc[:issue_time]
    available = pd.DatetimeIndex(history.index)
    if not window_index.isin(available).all():
        raise InferenceError(
            f"not enough contiguous hourly history ending at {issue_time.isoformat()} "
            f"for window_h={window_h}"
        )
    window_table = history.loc[window_index]
    climate = _climate_features(site_id, window_index, root, config, groups)
    channel_frame, _ = build_sequence_channels(
        window_table,
        features,
        site,
        feature_groups=groups,
        climate_features=climate,
    )
    expected_channels = list(bundle.channel_names)
    missing_channels = sorted(set(expected_channels) - set(channel_frame.columns))
    extra_channels = sorted(set(channel_frame.columns) - set(expected_channels))
    if missing_channels or extra_channels:
        details = []
        if missing_channels:
            details.append(f"missing {missing_channels}")
        if extra_channels:
            details.append(f"unexpected {extra_channels}")
        raise InferenceError("sequence channel mismatch: " + "; ".join(details))
    channels = channel_frame[expected_channels]
    if channels.shape != (window_h, len(expected_channels)):
        raise InferenceError(
            f"sequence channel shape {channels.shape} does not match "
            f"({window_h}, {len(expected_channels)})"
        )

    horizons = tuple(int(h) for h in bundle.horizons)
    target_index = pd.DatetimeIndex(
        [issue_time + pd.Timedelta(hours=horizon) for horizon in horizons]
    )
    try:
        target_frame = build_target_features(
            target_index,
            features,
            site,
            feature_groups=groups,
        )
    except ValueError as exc:
        raise InferenceError(f"cannot build target-time features: {exc}") from exc
    expected_target_features = list(bundle.target_feature_names)
    missing_tf = sorted(set(expected_target_features) - set(target_frame.columns))
    extra_tf = sorted(set(target_frame.columns) - set(expected_target_features))
    if missing_tf or extra_tf:
        details = []
        if missing_tf:
            details.append(f"missing {missing_tf}")
        if extra_tf:
            details.append(f"unexpected {extra_tf}")
        raise InferenceError("sequence target-feature mismatch: " + "; ".join(details))
    tf = target_frame[expected_target_features].to_numpy(dtype=np.float32)
    if tf.shape != (len(horizons), len(expected_target_features)):
        raise InferenceError(
            f"target-feature shape {tf.shape} does not match "
            f"({len(horizons)}, {len(expected_target_features)})"
        )
    try:
        prediction = np.asarray(
            bundle.predict(
                channels.to_numpy(dtype=np.float32).reshape(1, window_h, len(expected_channels)),
                tf.reshape(1, len(horizons), len(expected_target_features)),
            ),
            dtype=float,
        )
    except SequenceBundleError as exc:
        raise InferenceError(f"sequence prediction failed: {exc}") from exc
    n_targets = len(bundle.target_names)
    expected_shape = (1, n_targets, len(horizons))
    if bundle.quantile_levels:
        expected_shape += (len(bundle.quantile_levels),)
    if prediction.shape != expected_shape:
        raise InferenceError(
            f"sequence prediction shape {prediction.shape} does not match {expected_shape}"
        )

    targets = tuple(bundle.target_names)
    primary = _primary_targets(manifest, config, metrics, targets)
    median_index: int | None = None
    if bundle.quantile_levels:
        matches = [
            index
            for index, level in enumerate(bundle.quantile_levels)
            if abs(float(level) - 0.5) <= 1e-9
        ]
        if not matches:
            raise InferenceError("quantile sequence bundle has no 0.5 median level")
        median_index = matches[0]
    rows: list[dict[str, Any]] = []
    for target_pos, target in enumerate(targets):
        role, is_primary = _target_role(target, primary)
        for horizon_pos, horizon in enumerate(horizons):
            if median_index is None:
                y_pred = float(prediction[0, target_pos, horizon_pos])
            else:
                y_pred = float(prediction[0, target_pos, horizon_pos, median_index])
            row: dict[str, Any] = {
                "issue_time": _iso(issue_time),
                "target_time": _iso(issue_time + pd.Timedelta(hours=horizon)),
                "horizon_h": int(horizon),
                "target": target,
                "target_role": role,
                "is_primary": is_primary,
                "y_pred": y_pred,
            }
            if bundle.quantile_levels:
                for q_pos, level in enumerate(bundle.quantile_levels):
                    row[quantile_column(level)] = float(
                        prediction[0, target_pos, horizon_pos, q_pos]
                    )
            rows.append(row)
    frame = pd.DataFrame(rows)
    if not frame.empty:
        extra_columns = [name for name in frame.columns if name not in BASE_COLUMNS]
        frame = frame[list(BASE_COLUMNS) + extra_columns]
    meta = {
        "backend": bundle.backend,
        "window_h": window_h,
        "channels": len(expected_channels),
        "target_features": len(expected_target_features),
    }
    return frame, meta


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if value is None or value is pd.NA:
        return None
    if isinstance(value, pd.Timestamp):
        return _iso(value)
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, np.generic):
        return value.item()
    return value


def _cell(value: Any, column: str) -> str:
    if value is None or value is pd.NA:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "yes" if bool(value) else "no"
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not np.isfinite(number):
            return ""
        if column.startswith("y_prob_"):
            return f"{number:.4f}"
        if column == "horizon_h":
            return str(int(number))
        return f"{number:.2f}"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return str(value)


def _render_markdown(metadata: dict[str, Any], frame: pd.DataFrame) -> str:
    lines = [
        f"# Forecast — `{metadata.get('site_id')}` — `{metadata.get('version')}`",
        "",
        f"- Issue time (UTC): `{metadata.get('issue_time')}`",
        f"- Model: `{metadata.get('model')}` ({metadata.get('kind')}); source: "
        f"`{metadata.get('source')}`; backend: `{metadata.get('backend')}`",
        f"- Generated (UTC): `{metadata.get('generated_utc')}`",
        f"- Rows: {len(frame)}",
    ]
    warnings = metadata.get("warnings") or []
    if warnings:
        lines.append("- Library-version warnings:")
        lines.extend(f"  - {warning}" for warning in warnings)
    lines.append("")
    if frame.empty:
        lines.append("_No forecast rows were produced._")
        return "\n".join(lines) + "\n"
    columns = list(frame.columns)
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("| " + " | ".join("---" for _ in columns) + " |")
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(_cell(row[column], column) for column in columns) + " |")
    lines.append("")
    return "\n".join(lines)


def write_forecast_outputs(
    frame: pd.DataFrame,
    metadata: dict[str, Any],
    out_dir: Path,
) -> dict[str, Path]:
    """Write forecast CSV, JSON and Markdown files to ``out_dir``."""
    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    csv_path = destination / FORECAST_CSV
    json_path = destination / FORECAST_JSON
    md_path = destination / FORECAST_MD
    frame.to_csv(csv_path, index=False, lineterminator="\n")
    payload = {
        "forecast_version": FORECAST_VERSION,
        **metadata,
        "n_rows": int(len(frame)),
        "columns": list(frame.columns),
        "rows": [_jsonable(record) for record in frame.to_dict(orient="records")],
    }
    json_path.write_text(
        json.dumps(_jsonable(payload), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(_render_markdown(metadata, frame), encoding="utf-8", newline="\n")
    return {"csv": csv_path, "json": json_path, "markdown": md_path}


def run_prediction(
    site_id: str,
    *,
    model: str | Path | None = None,
    root: Path | None = None,
    refresh: bool = False,
    issue_time: str | pd.Timestamp | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Forecast from a verified exported bundle without training.

    ``model`` may be a bundle directory, a version id under
    ``models/<site_id>/`` or ``None``/``latest`` for the promoted active
    version. ``refresh`` downloads missing raw data and rebuilds the interim
    table first. Returns a payload with the forecast frame, output paths and
    metadata; never writes weights or experiment records.
    """
    base = Path(root) if root is not None else project_root()
    site = load_site(site_id, base)
    version, model_path = resolve_model_path(site_id, model, base)
    manifest = verify_package(
        model_path,
        expected_site_id=site.site_id,
        expected_latitude=site.latitude,
        expected_longitude=site.longitude,
    )
    config = _read_config(model_path / CONFIG_FILE)
    metrics = _read_json(model_path / METRICS_FILE)
    warnings = library_version_warnings(manifest.get("library_versions"))
    recorded_source = _source_snapshot(config, manifest)
    recorded_metrics_source = metrics.get("source")
    if (
        recorded_source is not None
        and recorded_metrics_source is not None
        and str(recorded_source) != str(recorded_metrics_source)
    ):
        warnings.append(
            f"bundle config records source {recorded_source!r} but metrics.json records "
            f"{recorded_metrics_source!r}"
        )

    if refresh:
        try:
            if _bundle_uses_climate(config):
                refresh_site_data(site_id, base, refresh_climate=True)
            else:
                refresh_site_data(site_id, base)
        except PackagingError:
            raise
        except Exception as exc:
            raise InferenceError(f"data refresh failed for site {site_id!r}: {exc}") from exc

    table, source = load_interim(site_id, base)
    if recorded_source is not None and str(recorded_source) != str(source):
        raise InferenceError(
            f"bundle was trained on source {recorded_source!r}, but the interim table is "
            f"source {source!r}; check configs/data.yaml or re-run clean for that source"
        )
    features, groups = _feature_config_from_snapshot(config)
    selected_issue_time = select_issue_time(table, issue_time)
    kind = str(manifest.get("kind"))
    if kind == "sequence":
        frame, model_meta = _predict_sequence(
            site_id,
            site,
            model_path,
            manifest,
            config,
            metrics,
            table,
            source,
            selected_issue_time,
            features,
            groups,
            base,
        )
    elif kind == "tabular":
        frame, model_meta = _predict_tabular(
            site_id,
            site,
            model_path,
            manifest,
            config,
            metrics,
            table,
            source,
            selected_issue_time,
            features,
            groups,
            base,
        )
    else:  # pragma: no cover - verify_package already rejects unknown kinds
        raise InferenceError(f"unsupported bundle kind {kind!r}")

    generated = datetime.now(UTC).isoformat()
    metadata: dict[str, Any] = {
        "site_id": site_id,
        "version": version,
        "model": manifest.get("model"),
        "kind": kind,
        "source": source,
        "issue_time": selected_issue_time.isoformat(),
        "generated_utc": generated,
        "warnings": list(warnings),
        **model_meta,
    }
    destination = Path(out_dir) if out_dir is not None else base / "forecasts" / site_id / version
    files = write_forecast_outputs(frame, metadata, destination)
    return {
        "site_id": site_id,
        "version": version,
        "model_path": model_path,
        "issue_time": selected_issue_time.isoformat(),
        "out_dir": destination,
        "files": files,
        "warnings": list(warnings),
        "metadata": metadata,
        "frame": frame,
    }


__all__ = [
    "BASE_COLUMNS",
    "FORECAST_CSV",
    "FORECAST_JSON",
    "FORECAST_MD",
    "FORECAST_VERSION",
    "InferenceError",
    "parse_issue_time",
    "refresh_site_data",
    "run_prediction",
    "select_issue_time",
    "write_forecast_outputs",
]
