"""Typed configuration loading for one site and the shared pipeline configs.

Units: cloud cover is percent (0-100); horizons, lags and windows are hours.
Dates are calendar dates as written in the site config.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml

from cloudcast.models.sequence_params import (
    LOSSES,
    OUTPUT_MODES,
    SEQUENCE_MODELS,
    resolve_architecture_params,
)

# Source suffixes documented in DATA_SPEC.md §2. `best_match` is the Open-Meteo
# API name for the `archive_best_match` blend (see `cloudcast.data.download`).
KNOWN_SOURCES = (
    "archive_best_match",
    "best_match",
    "ecmwf_ifs",
    "ecmwf_ifs_analysis_long_window",
    "era5_seamless",
    "era5",
    "era5_land",
    "era5_ensemble",
)
TARGETS = ("cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high")
LAYOUTS = ("per_model", "long", "wide")
DEVICES = ("auto", "cpu", "gpu")
MODELS = ("ridge", "lightgbm")
MODEL_TASKS = ("regression", "quantile", "classification")
CALIBRATION_MODES = ("none", "temperature")
MULTI_HORIZON_MODES = ("per_horizon", "long")
FEATURE_GROUPS = (
    "cloud_history",
    "thermo",
    "pressure",
    "wind",
    "moisture",
    "precip",
    "radiation",
    "calendar",
    "solar",
    "climate",
)
ROLLING_STATS = ("mean", "std", "min", "max")
# Non-cloud targets that must be declared explicitly for sequence multi-task runs.
AUXILIARY_TARGETS = (
    "precipitation",
    "rain",
    "snowfall",
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "direct_normal_irradiance",
    "sunshine_duration",
)
DEFAULT_TARGET_RANGES: dict[str, tuple[float, float]] = {
    "cloud_cover": (0.0, 100.0),
    "cloud_cover_low": (0.0, 100.0),
    "cloud_cover_mid": (0.0, 100.0),
    "cloud_cover_high": (0.0, 100.0),
    "precipitation": (0.0, 100.0),
    "rain": (0.0, 100.0),
    "snowfall": (0.0, 100.0),
    "shortwave_radiation": (0.0, 1500.0),
    "direct_radiation": (0.0, 1200.0),
    "diffuse_radiation": (0.0, 600.0),
    "direct_normal_irradiance": (0.0, 1200.0),
    "sunshine_duration": (0.0, 3600.0),
}


class ConfigError(ValueError):
    """A config file is missing, malformed or internally inconsistent."""


def project_root(start: Path | None = None) -> Path:
    """Return the repository root (the directory holding pyproject.toml).

    Walks up from ``start`` (default: the current working directory), so it does
    not depend on the OS or on where the package is installed.
    """
    here = Path(start or Path.cwd()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise ConfigError(f"pyproject.toml not found in {here} or any parent directory")


def load_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML mapping; raise ConfigError when missing or not a mapping."""
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"config file must contain a mapping: {path}")
    return data


def _as_date(value: Any, key: str, path: Path) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError as exc:
        raise ConfigError(f"{path}: {key} must be YYYY-MM-DD, got {value!r}") from exc


def _as_float(value: Any, key: str, path: Path) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{path}: {key} must be a number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ConfigError(f"{path}: {key} must be finite, got {value!r}")
    return number


def _as_int(value: Any, key: str, path: Path) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{path}: {key} must be an integer, got {value!r}") from exc


def _as_bool(value: Any, key: str, path: Path) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1"}:
            return True
        if lowered in {"false", "no", "0"}:
            return False
    raise ConfigError(f"{path}: {key} must be a boolean, got {value!r}")


def _as_variable_spec(value: Any) -> tuple[str, ...]:
    """Normalise a preset name, comma string, YAML list or None to a tuple."""
    if value in (None, "", "none"):
        return ()
    if isinstance(value, str):
        return tuple(part.strip() for part in value.split(",") if part.strip())
    return tuple(str(item) for item in value)


@dataclass(frozen=True)
class SiteConfig:
    """Site facts, read only from ``configs/sites/<site_id>.yaml`` (AGENTS.md rule 8)."""

    site_id: str
    latitude: float
    longitude: float
    elevation_m: float | None
    timezone: str
    start_date: date
    end_date: date
    models: tuple[str, ...]
    hourly: tuple[str, ...]
    daily: tuple[str, ...]
    layout: str
    output_dir: str
    # Download behaviour (data/<site_id>/raw/api is immutable; never overwritten).
    chunk_days: int = 365
    sleep_seconds: float = 0.5
    drop_empty_columns: bool = True
    retries: int = 5
    backoff_factor: float = 0.2
    cache_enabled: bool = True
    cache_path: str = ".cache/openmeteo"
    cache_expire_after: int = -1

    @property
    def source(self) -> str | None:
        """The single training source, or None when the download mixes sources."""
        return self.models[0] if len(self.models) == 1 else None

    def raw_dir(self, root: Path) -> Path:
        """Directory for immutable raw downloads of this site."""
        return root / self.output_dir.format(site_id=self.site_id)


def load_site(site_id: str, root: Path | None = None) -> SiteConfig:
    """Load and validate ``configs/sites/<site_id>.yaml``."""
    base = Path(root) if root is not None else project_root()
    path = base / "configs" / "sites" / f"{site_id}.yaml"
    if not path.is_file():
        available = sorted(p.stem for p in (base / "configs" / "sites").glob("*.yaml"))
        raise ConfigError(f"site config not found: {path} (available: {available or 'none'})")
    raw = load_yaml(path)

    raw_site_id = str(raw.get("site_id") or "").strip()
    if not raw_site_id:
        raise ConfigError(f"{path}: site_id is required")
    if raw_site_id != site_id:
        raise ConfigError(f"{path}: site_id {raw_site_id!r} does not match file name {site_id!r}")

    latitude = _as_float(raw.get("latitude"), "latitude", path)
    longitude = _as_float(raw.get("longitude"), "longitude", path)
    if not -90.0 <= latitude <= 90.0:
        raise ConfigError(f"{path}: latitude must be in [-90, 90], got {latitude}")
    if not -180.0 <= longitude <= 180.0:
        raise ConfigError(f"{path}: longitude must be in [-180, 180], got {longitude}")

    elevation = raw.get("elevation_m")
    elevation_m = None if elevation is None else _as_float(elevation, "elevation_m", path)

    timezone = str(raw.get("timezone") or "").strip()
    if timezone != "auto":
        if not timezone:
            raise ConfigError(f"{path}: timezone is required (IANA name or 'auto')")
        try:
            ZoneInfo(timezone)
        except ZoneInfoNotFoundError as exc:
            raise ConfigError(f"{path}: unknown IANA timezone {timezone!r}") from exc

    start_date = _as_date(raw.get("start_date"), "start_date", path)
    end_date = _as_date(raw.get("end_date"), "end_date", path)
    if start_date > end_date:
        raise ConfigError(f"{path}: start_date {start_date} is after end_date {end_date}")

    models = tuple(str(model).strip() for model in raw.get("models") or ())
    if not models:
        raise ConfigError(f"{path}: models must list at least one Open-Meteo source")
    unknown = sorted(set(models) - set(KNOWN_SOURCES))
    if unknown:
        raise ConfigError(f"{path}: unknown source(s) {unknown}; allowed: {list(KNOWN_SOURCES)}")

    layout = str(raw.get("layout") or "per_model")
    if layout not in LAYOUTS:
        raise ConfigError(f"{path}: layout must be one of {LAYOUTS}, got {layout!r}")

    chunk_days = _as_int(raw.get("chunk_days", 365), "chunk_days", path)
    if chunk_days < 0:
        raise ConfigError(f"{path}: chunk_days must be >= 0 (0 = one request), got {chunk_days}")
    sleep_seconds = _as_float(raw.get("sleep_seconds", 0.5), "sleep_seconds", path)
    if sleep_seconds < 0:
        raise ConfigError(f"{path}: sleep_seconds must be >= 0, got {sleep_seconds}")
    retries = _as_int(raw.get("retries", 5), "retries", path)
    if retries < 0:
        raise ConfigError(f"{path}: retries must be >= 0, got {retries}")
    backoff_factor = _as_float(raw.get("backoff_factor", 0.2), "backoff_factor", path)
    if backoff_factor < 0:
        raise ConfigError(f"{path}: backoff_factor must be >= 0, got {backoff_factor}")
    cache = raw.get("cache") or {}
    if not isinstance(cache, dict):
        raise ConfigError(f"{path}: cache must be a mapping, got {cache!r}")

    return SiteConfig(
        site_id=raw_site_id,
        latitude=latitude,
        longitude=longitude,
        elevation_m=elevation_m,
        timezone=timezone,
        start_date=start_date,
        end_date=end_date,
        models=models,
        hourly=_as_variable_spec(raw.get("hourly")),
        daily=_as_variable_spec(raw.get("daily")),
        layout=layout,
        output_dir=str(raw.get("output_dir") or "data/{site_id}/raw/api"),
        chunk_days=chunk_days,
        sleep_seconds=sleep_seconds,
        drop_empty_columns=_as_bool(
            raw.get("drop_empty_columns", True), "drop_empty_columns", path
        ),
        retries=retries,
        backoff_factor=backoff_factor,
        cache_enabled=_as_bool(cache.get("enabled", True), "cache.enabled", path),
        cache_path=str(cache.get("path") or ".cache/openmeteo"),
        cache_expire_after=_as_int(cache.get("expire_after", -1), "cache.expire_after", path),
    )


@dataclass(frozen=True)
class DataConfig:
    """Data-pipeline defaults: exactly one source per training table."""

    source: str
    hourly: tuple[str, ...]
    daily: tuple[str, ...]
    variables_file: Path
    raw_dir: str
    interim_dir: str
    processed_dir: str


def load_data(root: Path | None = None) -> DataConfig:
    """Load and validate ``configs/data.yaml``."""
    base = Path(root) if root is not None else project_root()
    path = base / "configs" / "data.yaml"
    raw = load_yaml(path)

    source = str(raw.get("source") or "").strip()
    if source not in KNOWN_SOURCES:
        raise ConfigError(f"{path}: source must be one of {list(KNOWN_SOURCES)}, got {source!r}")

    variables_file = Path(str(raw.get("variables_file") or "configs/variables.yaml"))
    if not variables_file.is_absolute():
        variables_file = base / variables_file
    presets = load_yaml(variables_file) if variables_file.is_file() else {}
    if not presets:
        raise ConfigError(f"{path}: variable presets file is missing or empty: {variables_file}")

    paths = raw.get("paths") or {}
    return DataConfig(
        source=source,
        hourly=_as_variable_spec(raw.get("hourly")),
        daily=_as_variable_spec(raw.get("daily")),
        variables_file=variables_file,
        raw_dir=str(paths.get("raw") or "data/{site_id}/raw"),
        interim_dir=str(paths.get("interim") or "data/{site_id}/interim"),
        processed_dir=str(paths.get("processed") or "data/{site_id}/processed"),
    )


@dataclass(frozen=True)
class FeaturesConfig:
    """Feature horizons, lags, rolling windows and feature groups.

    ``rolling_stats`` and ``exogenous_lags_h`` are validated against known
    values; ``feature_groups`` maps each group name to ``True``/``False``.
    """

    targets: tuple[str, ...]
    horizons_h: tuple[int, ...]
    lags_h: tuple[int, ...]
    rolling_windows_h: tuple[int, ...]
    rolling_stats: tuple[str, ...]
    exogenous_lags_h: tuple[int, ...]
    feature_groups: dict[str, bool]

    @property
    def purge_gap_h(self) -> int:
        """Minimum split gap: max horizon + max lag (AGENTS.md rule 2)."""
        extra = max(self.exogenous_lags_h) if self.exogenous_lags_h else 0
        return max(max(self.horizons_h) + max(self.lags_h), max(self.horizons_h) + extra)


def _as_positive_ints(value: Any, key: str, path: Path) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ConfigError(f"{path}: {key} must be a non-empty list of positive integers")
    try:
        items = tuple(int(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{path}: {key} must contain integers, got {value!r}") from exc
    if min(items) < 1:
        raise ConfigError(f"{path}: {key} must be >= 1 hour, got {items}")
    return items


def _as_horizons(value: Any, key: str, path: Path) -> tuple[int, ...] | None:
    """Parse an optional per-model horizon override.

    Accepts a non-empty list of positive integers or strings such as
    ``"1..168"``, ``"1-168"`` and ``"1, 6, 24"``. ``None``/empty means use the
    global ``configs/features.yaml`` horizons.
    """
    if value in (None, ""):
        return None
    if isinstance(value, str):
        text = value.strip()
        range_match = re.fullmatch(r"(\d+)\s*(?:\.\.|-|:)\s*(\d+)", text)
        if range_match:
            start, end = int(range_match.group(1)), int(range_match.group(2))
            if start < 1 or end < 1:
                raise ConfigError(f"{path}: {key} must be >= 1 hour, got {value!r}")
            if start > end:
                raise ConfigError(f"{path}: {key} range start {start} is after end {end}")
            return tuple(range(start, end + 1))
        if "," in text:
            items_raw: Any = [part.strip() for part in text.split(",") if part.strip()]
        else:
            raise ConfigError(
                f"{path}: {key} must be a list of hours or a range like '1..168', got {value!r}"
            )
    elif isinstance(value, (list, tuple)):
        items_raw = value
    else:
        raise ConfigError(
            f"{path}: {key} must be a non-empty list of positive integers or a range, got {value!r}"
        )
    items = _as_positive_ints(items_raw, key, path)
    if len(set(items)) != len(items):
        raise ConfigError(f"{path}: {key} must not contain duplicate horizons, got {items}")
    return items


def _as_non_negative_ints(value: Any, key: str, path: Path) -> tuple[int, ...]:
    if value in (None, ""):
        return ()
    if not isinstance(value, (list, tuple)):
        raise ConfigError(f"{path}: {key} must be a list of non-negative integers")
    try:
        items = tuple(int(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{path}: {key} must contain integers, got {value!r}") from exc
    if min(items, default=0) < 1:
        raise ConfigError(f"{path}: {key} must be >= 1 hour, got {items}")
    return items


def _as_stats(value: Any, path: Path) -> tuple[str, ...]:
    if value in (None, ""):
        return ("mean", "std")
    if isinstance(value, str):
        stats = tuple(part.strip() for part in value.split(",") if part.strip())
    elif isinstance(value, (list, tuple)):
        stats = tuple(str(item).strip() for item in value)
    else:
        raise ConfigError(f"{path}: rolling_stats must be a list, got {value!r}")
    unknown = sorted(set(stats) - set(ROLLING_STATS))
    if not stats or unknown:
        raise ConfigError(f"{path}: rolling_stats must be a subset of {list(ROLLING_STATS)}")
    return stats


def _as_feature_groups(value: Any, path: Path) -> dict[str, bool]:
    groups = {name: True for name in FEATURE_GROUPS}
    if value in (None, ""):
        return groups
    if not isinstance(value, dict):
        raise ConfigError(f"{path}: feature_groups must be a mapping, got {value!r}")
    unknown = sorted(set(value) - set(FEATURE_GROUPS))
    if unknown:
        raise ConfigError(
            f"{path}: unknown feature group(s) {unknown}; allowed: {list(FEATURE_GROUPS)}"
        )
    for name, enabled in value.items():
        groups[name] = _as_bool(enabled, f"feature_groups.{name}", path)
    return groups


def _as_feature_overrides(value: Any, path: Path) -> dict[str, bool]:
    """Only the groups explicitly listed in a model config (no defaults)."""
    if value in (None, ""):
        return {}
    if not isinstance(value, dict):
        raise ConfigError(f"{path}: feature_groups must be a mapping, got {value!r}")
    unknown = sorted(set(value) - set(FEATURE_GROUPS))
    if unknown:
        raise ConfigError(
            f"{path}: unknown feature group(s) {unknown}; allowed: {list(FEATURE_GROUPS)}"
        )
    return {
        str(name): _as_bool(enabled, f"feature_groups.{name}", path)
        for name, enabled in value.items()
    }


def load_features(root: Path | None = None) -> FeaturesConfig:
    """Load and validate ``configs/features.yaml``."""
    base = Path(root) if root is not None else project_root()
    path = base / "configs" / "features.yaml"
    raw = load_yaml(path)

    targets = tuple(str(target).strip() for target in raw.get("targets") or ())
    unknown = sorted(set(targets) - set(TARGETS))
    if not targets or unknown:
        raise ConfigError(f"{path}: targets must be a subset of {list(TARGETS)}, got {targets}")

    return FeaturesConfig(
        targets=targets,
        horizons_h=_as_positive_ints(raw.get("horizons_h"), "horizons_h", path),
        lags_h=_as_positive_ints(raw.get("lags_h"), "lags_h", path),
        rolling_windows_h=_as_positive_ints(
            raw.get("rolling_windows_h"), "rolling_windows_h", path
        ),
        rolling_stats=_as_stats(raw.get("rolling_stats"), path),
        exogenous_lags_h=_as_non_negative_ints(
            raw.get("exogenous_lags_h"), "exogenous_lags_h", path
        ),
        feature_groups=_as_feature_groups(raw.get("feature_groups"), path),
    )


@dataclass(frozen=True)
class TrainConfig:
    """Run defaults: seed, requested device, CPU threads and split sizes."""

    seed: int
    device: str
    val_years: int
    test_years: int
    num_threads: int = 4


def load_train(root: Path | None = None) -> TrainConfig:
    """Load and validate ``configs/train.yaml``."""
    base = Path(root) if root is not None else project_root()
    path = base / "configs" / "train.yaml"
    raw = load_yaml(path)

    try:
        seed = int(raw.get("seed", 0))
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{path}: seed must be an integer") from exc
    if not 0 <= seed < 2**32:
        raise ConfigError(f"{path}: seed must be in [0, 2**32), got {seed}")

    device = str(raw.get("device") or "auto")
    if device not in DEVICES:
        raise ConfigError(f"{path}: device must be one of {DEVICES}, got {device!r}")

    try:
        val_years = int(raw.get("val_years", 2))
        test_years = int(raw.get("test_years", 2))
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{path}: val_years and test_years must be integers") from exc
    if val_years < 1 or test_years < 1:
        raise ConfigError(f"{path}: val_years and test_years must be >= 1")

    try:
        num_threads = int(raw.get("num_threads", 4))
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{path}: num_threads must be an integer") from exc
    if num_threads < 1:
        raise ConfigError(f"{path}: num_threads must be >= 1, got {num_threads}")

    return TrainConfig(
        seed=seed,
        device=device,
        val_years=val_years,
        test_years=test_years,
        num_threads=num_threads,
    )


@dataclass(frozen=True)
class ModelConfig:
    """One tabular model run (TASKS.md T4.4/T4.5, Phase 6).

    ``targets`` empty means every target from ``configs/features.yaml``. The
    ``feature_groups`` mapping overrides the feature config for ablations.
    ``task`` selects point regression, quantile regression (``quantiles`` are
    levels in ``(0, 1)`` including ``0.5`` for the point forecast) or class
    classification with optional validation-fitted temperature calibration.
    """

    model: str
    targets: tuple[str, ...]
    multi_horizon: str
    alpha: float
    params: dict[str, Any]
    num_boost_round: int
    early_stopping_rounds: int
    search: dict[str, Any]
    feature_groups: dict[str, bool]
    max_train_rows: int | None
    importance_type: str
    seed: int | None
    shap_max_rows: int | None = None
    calibrate_bias: bool = False
    name: str | None = None
    task: str = "regression"
    quantiles: tuple[float, ...] = ()
    calibration: str = "none"
    use_nwp: bool = False
    horizons_h: tuple[int, ...] | None = None

    @property
    def experiment_name(self) -> str:
        """Grouping label for multi-seed comparison reports."""
        return self.name or self.model


def _as_quantiles(value: Any, key: str, path: Path) -> tuple[float, ...]:
    """Parse an optional strictly increasing list of quantile levels in (0, 1)."""
    if value in (None, "", []):
        return ()
    if not isinstance(value, (list, tuple)):
        raise ConfigError(f"{path}: {key} must be a list of numbers in (0, 1)")
    levels = tuple(_as_float(item, key, path) for item in value)
    if not levels:
        return ()
    if any(level <= 0.0 or level >= 1.0 for level in levels):
        raise ConfigError(f"{path}: {key} must lie strictly inside (0, 1), got {levels}")
    if any(right <= left for left, right in zip(levels, levels[1:], strict=False)):
        raise ConfigError(f"{path}: {key} must be strictly increasing, got {levels}")
    return levels


def _as_int_or_none(value: Any, key: str, path: Path) -> int | None:
    if value in (None, ""):
        return None
    number = _as_int(value, key, path)
    if number < 1:
        raise ConfigError(f"{path}: {key} must be >= 1 or null, got {number}")
    return number


def load_model_config(path: Path, root: Path | None = None) -> ModelConfig:
    """Load and validate a model run config (``configs/*_baseline.yaml``)."""
    base = Path(root) if root is not None else project_root()
    path = Path(path)
    if not path.is_absolute():
        path = base / path
    raw = load_yaml(path)

    model = str(raw.get("model") or "").strip()
    if model not in MODELS:
        raise ConfigError(f"{path}: model must be one of {list(MODELS)}, got {model!r}")

    name_value = raw.get("name")
    name = None if name_value in (None, "") else str(name_value).strip()
    if name == "":
        raise ConfigError(f"{path}: name must be a non-empty string or null")

    task = str(raw.get("task") or "regression").strip().lower()
    if task not in MODEL_TASKS:
        raise ConfigError(f"{path}: task must be one of {list(MODEL_TASKS)}, got {task!r}")
    quantiles = _as_quantiles(raw.get("quantiles"), "quantiles", path)
    calibration = str(raw.get("calibration") or "none").strip().lower()
    if calibration not in CALIBRATION_MODES:
        raise ConfigError(
            f"{path}: calibration must be one of {list(CALIBRATION_MODES)}, got {calibration!r}"
        )
    if task != "regression" and model != "lightgbm":
        raise ConfigError(f"{path}: task {task!r} is only supported for model: lightgbm")
    if task == "quantile":
        if not quantiles:
            raise ConfigError(f"{path}: quantiles are required for task: quantile")
        if not any(abs(level - 0.5) <= 1e-9 for level in quantiles):
            raise ConfigError(f"{path}: quantiles must include 0.5 for the point forecast")
    elif quantiles:
        raise ConfigError(f"{path}: quantiles are only valid for task: quantile")
    if task != "classification" and calibration != "none":
        raise ConfigError(f"{path}: calibration is only supported for task: classification")

    targets = tuple(str(t).strip() for t in raw.get("targets") or ())
    unknown = sorted(set(targets) - set(TARGETS))
    if unknown:
        raise ConfigError(f"{path}: targets must be a subset of {list(TARGETS)}, got {targets}")

    multi_horizon = str(raw.get("multi_horizon") or "per_horizon")
    if multi_horizon not in MULTI_HORIZON_MODES:
        raise ConfigError(
            f"{path}: multi_horizon must be one of {list(MULTI_HORIZON_MODES)}, "
            f"got {multi_horizon!r}"
        )

    alpha = _as_float(raw.get("alpha", 10.0), "alpha", path)
    if alpha < 0:
        raise ConfigError(f"{path}: alpha must be >= 0, got {alpha}")

    params = raw.get("params") or {}
    if not isinstance(params, dict):
        raise ConfigError(f"{path}: params must be a mapping, got {params!r}")

    num_boost_round = _as_int(raw.get("num_boost_round", 1000), "num_boost_round", path)
    early_stopping_rounds = _as_int(
        raw.get("early_stopping_rounds", 100), "early_stopping_rounds", path
    )
    if num_boost_round < 1 or early_stopping_rounds < 1:
        raise ConfigError(f"{path}: num_boost_round and early_stopping_rounds must be >= 1")

    search = raw.get("search") or {}
    if not isinstance(search, dict):
        raise ConfigError(f"{path}: search must be a mapping, got {search!r}")
    if search:
        search = dict(search)
        search["enabled"] = _as_bool(search.get("enabled", False), "search.enabled", path)
        search["n_trials"] = _as_int(search.get("n_trials", 8), "search.n_trials", path)
        if search["n_trials"] < 1:
            raise ConfigError(f"{path}: search.n_trials must be >= 1")
        horizons = search.get("horizons_h") or [1, 6, 24]
        search["horizons_h"] = list(_as_positive_ints(horizons, "search.horizons_h", path))
        grid = search.get("param_grid") or {}
        if not isinstance(grid, dict):
            raise ConfigError(f"{path}: search.param_grid must be a mapping")
        for key, values in grid.items():
            if not isinstance(values, list) or not values:
                raise ConfigError(f"{path}: search.param_grid.{key} must be a non-empty list")
        search["param_grid"] = {str(key): list(values) for key, values in grid.items()}
        if search["enabled"] and task != "regression":
            raise ConfigError(f"{path}: search is only supported for task: regression")

    feature_groups = _as_feature_groups(raw.get("feature_groups"), path)

    importance = str(raw.get("importance_type") or "gain")
    if importance not in ("gain", "split"):
        raise ConfigError(f"{path}: importance_type must be 'gain' or 'split'")

    seed_value = raw.get("seed")
    seed = None if seed_value is None else _as_int(seed_value, "seed", path)

    calibrate_bias = _as_bool(raw.get("calibrate_bias", False), "calibrate_bias", path)
    if calibrate_bias and task != "regression":
        raise ConfigError(f"{path}: calibrate_bias is only supported for task: regression")
    use_nwp = _as_bool(raw.get("use_nwp", False), "use_nwp", path)
    horizons_h = _as_horizons(raw.get("horizons_h"), "horizons_h", path)

    return ModelConfig(
        model=model,
        targets=targets,
        multi_horizon=multi_horizon,
        alpha=alpha,
        params=params,
        num_boost_round=num_boost_round,
        early_stopping_rounds=early_stopping_rounds,
        search=search,
        feature_groups=feature_groups,
        max_train_rows=_as_int_or_none(raw.get("max_train_rows"), "max_train_rows", path),
        importance_type=importance,
        seed=seed,
        shap_max_rows=_as_int_or_none(raw.get("shap_max_rows"), "shap_max_rows", path),
        calibrate_bias=calibrate_bias,
        name=name,
        task=task,
        quantiles=quantiles,
        calibration=calibration,
        use_nwp=use_nwp,
        horizons_h=horizons_h,
    )


@dataclass(frozen=True)
class DeepModelConfig:
    """One sequence-model run (TASKS.md Phase 5).

    Cross-checked against ``configs/features.yaml`` for targets/horizons and
    ``configs/train.yaml`` for seeds/device defaults. ``targets`` empty means
    every target from ``configs/features.yaml``. ``params`` holds only
    architecture hyper-parameters (validated by ``resolve_architecture_params``).
    """

    model: str
    name: str | None
    targets: tuple[str, ...]
    window_h: int
    output: str
    loss: str
    huber_delta: float
    batch_size: int
    max_epochs: int
    learning_rate: float
    weight_decay: float
    gradient_clip_norm: float | None
    early_stopping_patience: int
    early_stopping_min_delta: float
    lr_scheduler: dict[str, Any]
    num_threads: int
    num_workers: int
    max_train_windows: int | None
    train_stride_h: int
    shuffle: bool
    params: dict[str, Any]
    feature_groups: dict[str, bool]
    seed: int | None
    quantiles: tuple[float, ...] = ()
    auxiliary_targets: tuple[str, ...] = ()
    target_ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    target_weights: dict[str, float] = field(default_factory=dict)
    horizons_h: tuple[int, ...] | None = None

    @property
    def experiment_name(self) -> str:
        """Grouping label for multi-seed comparison reports."""
        return self.name or self.model


def resolve_config_path(path: Path, root: Path | None = None) -> Path:
    """Resolve a config path relative to the repository root when needed."""
    base = Path(root) if root is not None else project_root()
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = base / candidate
    return candidate


def load_config_mapping(path: Path, root: Path | None = None) -> dict[str, Any]:
    """Load a raw model-run YAML mapping without interpreting its model field."""
    return load_yaml(resolve_config_path(path, root))


def read_model_name(path: Path, root: Path | None = None) -> str:
    """Return the ``model`` field from a model-run config."""
    raw = load_config_mapping(path, root)
    model = str(raw.get("model") or "").strip()
    if not model:
        raise ConfigError(f"{resolve_config_path(path, root)}: model is required")
    return model


def _as_target_ranges(value: Any, path: Path) -> dict[str, tuple[float, float]]:
    """Parse optional ``target -> (low, high)`` output ranges."""
    if value in (None, ""):
        return {}
    if not isinstance(value, dict):
        raise ConfigError(f"{path}: target_ranges must be a mapping, got {value!r}")
    known = set(TARGETS) | set(AUXILIARY_TARGETS)
    ranges: dict[str, tuple[float, float]] = {}
    for name, bounds in value.items():
        target = str(name).strip()
        if target not in known:
            raise ConfigError(
                f"{path}: unknown target {target!r} in target_ranges; allowed: {sorted(known)}"
            )
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ConfigError(f"{path}: target_ranges.{target} must be [low, high], got {bounds!r}")
        low = _as_float(bounds[0], f"target_ranges.{target}[0]", path)
        high = _as_float(bounds[1], f"target_ranges.{target}[1]", path)
        if not low < high:
            raise ConfigError(
                f"{path}: target_ranges.{target} must satisfy low < high, got ({low}, {high})"
            )
        ranges[target] = (low, high)
    return ranges


def _as_target_weights(value: Any, path: Path) -> dict[str, float]:
    """Parse optional positive per-target loss weights."""
    if value in (None, ""):
        return {}
    if not isinstance(value, dict):
        raise ConfigError(f"{path}: target_weights must be a mapping, got {value!r}")
    known = set(TARGETS) | set(AUXILIARY_TARGETS)
    weights: dict[str, float] = {}
    for name, raw_weight in value.items():
        target = str(name).strip()
        if target not in known:
            raise ConfigError(
                f"{path}: unknown target {target!r} in target_weights; allowed: {sorted(known)}"
            )
        weight = _as_float(raw_weight, f"target_weights.{target}", path)
        if weight <= 0:
            raise ConfigError(f"{path}: target_weights.{target} must be > 0, got {weight}")
        weights[target] = weight
    return weights


def resolve_target_ranges(
    config: DeepModelConfig, target_names: tuple[str, ...] | list[str]
) -> dict[str, tuple[float, float]]:
    """Return output ranges for every requested target (defaults by name)."""
    resolved: dict[str, tuple[float, float]] = {}
    for name in target_names:
        configured = config.target_ranges.get(name)
        if configured is not None:
            resolved[name] = (float(configured[0]), float(configured[1]))
        elif name in DEFAULT_TARGET_RANGES:
            low, high = DEFAULT_TARGET_RANGES[name]
            resolved[name] = (float(low), float(high))
        else:
            resolved[name] = (0.0, 100.0)
    return resolved


def resolve_target_weights(
    config: DeepModelConfig, target_names: tuple[str, ...] | list[str]
) -> dict[str, float]:
    """Return loss weights for every requested target (default 1.0)."""
    return {name: float(config.target_weights.get(name, 1.0)) for name in target_names}


@dataclass(frozen=True)
class NwpConfig:
    """Phase 7 NWP post-processing config (Open-Meteo Previous Runs API)."""

    api_url: str
    model: str
    variables: tuple[str, ...]
    lead_days: tuple[int, ...]
    start_date: date | None
    end_date: date | None
    chunk_days: int
    sleep_seconds: float
    retries: int
    backoff_factor: float
    raw_dir: str
    interim_dir: str
    output_file: str


def load_nwp(root: Path | None = None) -> NwpConfig:
    """Load and validate ``configs/nwp.yaml``."""
    base = Path(root) if root is not None else project_root()
    path = base / "configs" / "nwp.yaml"
    raw = load_yaml(path)

    api_url = str(
        raw.get("api_url") or "https://previous-runs-api.open-meteo.com/v1/forecast"
    ).strip()
    model = str(raw.get("model") or "best_match").strip()
    if not model:
        raise ConfigError(f"{path}: model is required")
    variables = tuple(str(v).strip() for v in raw.get("variables") or ())
    if not variables:
        raise ConfigError(f"{path}: variables must be a non-empty list")
    leads = _as_positive_ints(raw.get("lead_days"), "lead_days", path)
    if max(leads) > 7:
        raise ConfigError(f"{path}: lead_days must be <= 7 (previous_day1..7), got {leads}")
    start_date = (
        None
        if raw.get("start_date") in (None, "")
        else _as_date(raw["start_date"], "start_date", path)
    )
    end_date = (
        None if raw.get("end_date") in (None, "") else _as_date(raw["end_date"], "end_date", path)
    )
    chunk_days = _as_int(raw.get("chunk_days", 365), "chunk_days", path)
    if chunk_days < 0:
        raise ConfigError(f"{path}: chunk_days must be >= 0, got {chunk_days}")
    sleep_seconds = _as_float(raw.get("sleep_seconds", 5.0), "sleep_seconds", path)
    if sleep_seconds < 0:
        raise ConfigError(f"{path}: sleep_seconds must be >= 0")
    retries = _as_int(raw.get("retries", 5), "retries", path)
    if retries < 0:
        raise ConfigError(f"{path}: retries must be >= 0")
    backoff = _as_float(raw.get("backoff_factor", 5.0), "backoff_factor", path)
    if backoff < 0:
        raise ConfigError(f"{path}: backoff_factor must be >= 0")
    paths = raw.get("paths") or {}
    return NwpConfig(
        api_url=api_url,
        model=model,
        variables=variables,
        lead_days=leads,
        start_date=start_date,
        end_date=end_date,
        chunk_days=chunk_days,
        sleep_seconds=sleep_seconds,
        retries=retries,
        backoff_factor=backoff,
        raw_dir=str(paths.get("raw") or "data/{site_id}/raw/nwp"),
        interim_dir=str(paths.get("interim") or "data/{site_id}/interim"),
        output_file=str(paths.get("output_file") or "nwp_hourly.parquet"),
    )


@dataclass(frozen=True)
class ClimateSourceConfig:
    """One external index source (ONI or MJO RMM)."""

    name: str
    format: str
    url: str
    release_lag_days: int
    filename: str


@dataclass(frozen=True)
class ClimateConfig:
    """External climate-index config (T4.4/T7.4)."""

    enabled: bool
    sources: dict[str, ClimateSourceConfig]
    max_age_days: int | None
    raw_dir: str
    interim_dir: str
    output_file: str


def load_climate(root: Path | None = None) -> ClimateConfig:
    """Load and validate ``configs/climate.yaml``."""
    base = Path(root) if root is not None else project_root()
    path = base / "configs" / "climate.yaml"
    raw = load_yaml(path)
    enabled = _as_bool(raw.get("enabled", True), "enabled", path)
    raw_sources = raw.get("sources") or {}
    if not isinstance(raw_sources, dict) or not raw_sources:
        raise ConfigError(f"{path}: sources must be a non-empty mapping")
    sources: dict[str, ClimateSourceConfig] = {}
    for name, source in raw_sources.items():
        key = str(name).strip()
        if not isinstance(source, dict):
            raise ConfigError(f"{path}: sources.{key} must be a mapping")
        fmt = str(source.get("format") or key).strip().lower()
        if fmt not in ("oni", "bom"):
            raise ConfigError(f"{path}: sources.{key}.format must be oni or bom, got {fmt!r}")
        url = str(source.get("url") or "").strip()
        if not url:
            raise ConfigError(f"{path}: sources.{key}.url is required")
        lag = _as_int(
            source.get("release_lag_days", 30 if fmt == "oni" else 1),
            f"sources.{key}.release_lag_days",
            path,
        )
        if lag < 0:
            raise ConfigError(f"{path}: sources.{key}.release_lag_days must be >= 0")
        filename = str(source.get("filename") or f"{key}.raw.txt").strip()
        sources[key] = ClimateSourceConfig(
            name=key,
            format=fmt,
            url=url,
            release_lag_days=lag,
            filename=filename,
        )
    max_age_value = raw.get("max_age_days")
    max_age = None if max_age_value in (None, "") else _as_int(max_age_value, "max_age_days", path)
    if max_age is not None and max_age < 1:
        raise ConfigError(f"{path}: max_age_days must be >= 1 or null")
    paths = raw.get("paths") or {}
    return ClimateConfig(
        enabled=enabled,
        sources=sources,
        max_age_days=max_age,
        raw_dir=str(paths.get("raw") or "data/{site_id}/raw/climate"),
        interim_dir=str(paths.get("interim") or "data/{site_id}/interim"),
        output_file=str(paths.get("output_file") or "climate_indices.parquet"),
    )


@dataclass(frozen=True)
class ObservationSourceConfig:
    """One observation source definition for T7.3 validation."""

    name: str
    path: str
    time_column: str
    cloud_column: str
    cloud_unit: str
    latitude_column: str | None
    longitude_column: str | None
    max_distance_km: float | None
    time_tolerance_minutes: int


@dataclass(frozen=True)
class ObservationsConfig:
    """Named observation sources for validation (T7.3)."""

    default_source: str | None
    sources: dict[str, ObservationSourceConfig]


def load_observations(root: Path | None = None) -> ObservationsConfig:
    """Load and validate ``configs/observations.yaml``."""
    base = Path(root) if root is not None else project_root()
    path = base / "configs" / "observations.yaml"
    raw = load_yaml(path)
    raw_sources = raw.get("sources") or {}
    if not isinstance(raw_sources, dict) or not raw_sources:
        raise ConfigError(f"{path}: sources must be a non-empty mapping")
    sources: dict[str, ObservationSourceConfig] = {}
    for name, source in raw_sources.items():
        key = str(name).strip()
        if not isinstance(source, dict):
            raise ConfigError(f"{path}: sources.{key} must be a mapping")
        source_path = str(source.get("path") or "").strip()
        if not source_path:
            raise ConfigError(f"{path}: sources.{key}.path is required")
        unit = str(source.get("cloud_unit") or "percent").strip().lower()
        if unit not in ("percent", "fraction"):
            raise ConfigError(
                f"{path}: sources.{key}.cloud_unit must be percent or fraction, got {unit!r}"
            )
        distance = source.get("max_distance_km")
        max_distance = (
            None
            if distance in (None, "")
            else _as_float(distance, f"sources.{key}.max_distance_km", path)
        )
        if max_distance is not None and max_distance <= 0:
            raise ConfigError(f"{path}: sources.{key}.max_distance_km must be > 0 or null")
        tolerance = _as_int(
            source.get("time_tolerance_minutes", 0),
            f"sources.{key}.time_tolerance_minutes",
            path,
        )
        if tolerance < 0:
            raise ConfigError(f"{path}: sources.{key}.time_tolerance_minutes must be >= 0")
        sources[key] = ObservationSourceConfig(
            name=key,
            path=source_path,
            time_column=str(source.get("time_column") or "time_utc").strip(),
            cloud_column=str(source.get("cloud_column") or "cloud_cover").strip(),
            cloud_unit=unit,
            latitude_column=(
                None
                if source.get("latitude_column") in (None, "")
                else str(source.get("latitude_column")).strip()
            ),
            longitude_column=(
                None
                if source.get("longitude_column") in (None, "")
                else str(source.get("longitude_column")).strip()
            ),
            max_distance_km=max_distance,
            time_tolerance_minutes=tolerance,
        )
    default_value = raw.get("default_source")
    default_source = None if default_value in (None, "") else str(default_value).strip()
    if default_source is not None and default_source not in sources:
        raise ConfigError(
            f"{path}: default_source {default_source!r} is not in sources {sorted(sources)}"
        )
    return ObservationsConfig(default_source=default_source, sources=sources)


def _as_optional_positive_int(value: Any, key: str, path: Path) -> int | None:
    if value in (None, ""):
        return None
    number = _as_int(value, key, path)
    if number < 1:
        raise ConfigError(f"{path}: {key} must be >= 1 or null, got {number}")
    return number


def _parse_scheduler(value: Any, path: Path, *, default_t_max: int = 10) -> dict[str, Any]:
    if value in (None, ""):
        return {"type": "none"}
    if isinstance(value, str):
        value = {"type": value}
    if not isinstance(value, dict):
        raise ConfigError(f"{path}: lr_scheduler must be a mapping, got {value!r}")
    kind = str(value.get("type") or "none").strip().lower()
    if kind not in ("none", "plateau", "cosine"):
        raise ConfigError(
            f"{path}: lr_scheduler.type must be none, plateau or cosine, got {kind!r}"
        )
    if kind == "none":
        return {"type": "none"}
    if kind == "plateau":
        factor = _as_float(value.get("factor", 0.5), "lr_scheduler.factor", path)
        if not 0.0 < factor < 1.0:
            raise ConfigError(f"{path}: lr_scheduler.factor must be in (0, 1), got {factor}")
        patience = _as_int(value.get("patience", 2), "lr_scheduler.patience", path)
        if patience < 0:
            raise ConfigError(f"{path}: lr_scheduler.patience must be >= 0, got {patience}")
        min_lr = _as_float(value.get("min_lr", 0.0), "lr_scheduler.min_lr", path)
        if min_lr < 0:
            raise ConfigError(f"{path}: lr_scheduler.min_lr must be >= 0, got {min_lr}")
        return {
            "type": "plateau",
            "factor": factor,
            "patience": patience,
            "min_lr": min_lr,
        }
    t_max = _as_int(value.get("t_max", default_t_max), "lr_scheduler.t_max", path)
    if t_max < 1:
        raise ConfigError(f"{path}: lr_scheduler.t_max must be >= 1, got {t_max}")
    eta_min = _as_float(value.get("eta_min", 0.0), "lr_scheduler.eta_min", path)
    if eta_min < 0:
        raise ConfigError(f"{path}: lr_scheduler.eta_min must be >= 0, got {eta_min}")
    return {"type": "cosine", "t_max": t_max, "eta_min": eta_min}


def load_deep_model_config(path: Path, root: Path | None = None) -> DeepModelConfig:
    """Load and validate a sequence-model run config (``configs/gru_*.yaml``)."""
    base = Path(root) if root is not None else project_root()
    path = resolve_config_path(path, base)
    raw = load_yaml(path)

    model = str(raw.get("model") or "").strip()
    if model not in SEQUENCE_MODELS:
        raise ConfigError(f"{path}: model must be one of {list(SEQUENCE_MODELS)}, got {model!r}")

    targets = tuple(str(t).strip() for t in raw.get("targets") or ())
    unknown_targets = sorted(set(targets) - set(TARGETS))
    if unknown_targets:
        raise ConfigError(f"{path}: targets must be a subset of {list(TARGETS)}, got {targets}")

    auxiliary_targets = tuple(str(t).strip() for t in raw.get("auxiliary_targets") or ())
    unknown_auxiliary = sorted(set(auxiliary_targets) - set(AUXILIARY_TARGETS))
    if unknown_auxiliary:
        raise ConfigError(
            f"{path}: auxiliary_targets must be a subset of {list(AUXILIARY_TARGETS)}, "
            f"got {auxiliary_targets}"
        )
    overlap = sorted(set(auxiliary_targets) & set(targets))
    if overlap:
        raise ConfigError(f"{path}: auxiliary_targets overlap targets: {overlap}")

    target_ranges = _as_target_ranges(raw.get("target_ranges"), path)
    target_weights = _as_target_weights(raw.get("target_weights"), path)

    name_value = raw.get("name")
    name = None if name_value in (None, "") else str(name_value).strip()
    if name == "":
        raise ConfigError(f"{path}: name must be a non-empty string or null")

    window_h = _as_int(raw.get("window_h", 48), "window_h", path)
    if not 1 <= window_h <= 168:
        raise ConfigError(f"{path}: window_h must be in [1, 168] hours, got {window_h}")

    output = str(raw.get("output") or "sigmoid").strip().lower()
    if output not in OUTPUT_MODES:
        raise ConfigError(f"{path}: output must be one of {list(OUTPUT_MODES)}, got {output!r}")

    loss = str(raw.get("loss") or "l1").strip().lower()
    if loss not in LOSSES:
        raise ConfigError(f"{path}: loss must be one of {list(LOSSES)}, got {loss!r}")

    quantiles = _as_quantiles(raw.get("quantiles"), "quantiles", path)
    if loss == "pinball":
        if not quantiles:
            raise ConfigError(f"{path}: loss: pinball requires quantiles")
        if not any(abs(level - 0.5) <= 1e-9 for level in quantiles):
            raise ConfigError(f"{path}: quantiles must include 0.5 for the point forecast")
    elif quantiles:
        raise ConfigError(f"{path}: quantiles require loss: pinball")

    huber_delta = _as_float(raw.get("huber_delta", 1.0), "huber_delta", path)
    if huber_delta <= 0:
        raise ConfigError(f"{path}: huber_delta must be > 0, got {huber_delta}")

    batch_size = _as_int(raw.get("batch_size", 256), "batch_size", path)
    max_epochs = _as_int(raw.get("max_epochs", 30), "max_epochs", path)
    if batch_size < 1 or max_epochs < 1:
        raise ConfigError(f"{path}: batch_size and max_epochs must be >= 1")

    learning_rate = _as_float(raw.get("learning_rate", 1e-3), "learning_rate", path)
    if learning_rate <= 0:
        raise ConfigError(f"{path}: learning_rate must be > 0, got {learning_rate}")
    weight_decay = _as_float(raw.get("weight_decay", 0.0), "weight_decay", path)
    if weight_decay < 0:
        raise ConfigError(f"{path}: weight_decay must be >= 0, got {weight_decay}")

    clip_value = raw.get("gradient_clip_norm", 1.0)
    if clip_value in (None, "", "null") or clip_value is None:
        gradient_clip_norm = None
    else:
        gradient_clip_norm = _as_float(clip_value, "gradient_clip_norm", path)
        if gradient_clip_norm <= 0:
            raise ConfigError(
                f"{path}: gradient_clip_norm must be > 0 or null, got {gradient_clip_norm}"
            )

    patience = _as_int(raw.get("early_stopping_patience", 5), "early_stopping_patience", path)
    if patience < 1:
        raise ConfigError(f"{path}: early_stopping_patience must be >= 1, got {patience}")
    min_delta = _as_float(
        raw.get("early_stopping_min_delta", 0.0), "early_stopping_min_delta", path
    )
    if min_delta < 0:
        raise ConfigError(f"{path}: early_stopping_min_delta must be >= 0, got {min_delta}")

    scheduler = _parse_scheduler(raw.get("lr_scheduler"), path, default_t_max=max_epochs)

    train_defaults = load_train(base)
    num_threads = _as_int(raw.get("num_threads", train_defaults.num_threads), "num_threads", path)
    if num_threads < 1:
        raise ConfigError(f"{path}: num_threads must be >= 1, got {num_threads}")
    num_workers = _as_int(raw.get("num_workers", 0), "num_workers", path)
    if num_workers < 0:
        raise ConfigError(f"{path}: num_workers must be >= 0, got {num_workers}")
    max_train_windows = _as_optional_positive_int(
        raw.get("max_train_windows"), "max_train_windows", path
    )
    train_stride_h = _as_int(raw.get("train_stride_h", 1), "train_stride_h", path)
    if train_stride_h < 1:
        raise ConfigError(f"{path}: train_stride_h must be >= 1, got {train_stride_h}")
    shuffle = _as_bool(raw.get("shuffle", True), "shuffle", path)

    params = raw.get("params") or {}
    if not isinstance(params, dict):
        raise ConfigError(f"{path}: params must be a mapping, got {params!r}")
    try:
        resolved_params = resolve_architecture_params(model, params)
    except ValueError as exc:
        raise ConfigError(f"{path}: {exc}") from exc

    feature_groups = _as_feature_overrides(raw.get("feature_groups"), path)

    seed_value = raw.get("seed")
    seed = None if seed_value is None else _as_int(seed_value, "seed", path)
    if seed is not None and not 0 <= seed < 2**32:
        raise ConfigError(f"{path}: seed must be in [0, 2**32), got {seed}")
    horizons_h = _as_horizons(raw.get("horizons_h"), "horizons_h", path)

    return DeepModelConfig(
        model=model,
        name=name,
        targets=targets,
        window_h=window_h,
        output=output,
        loss=loss,
        huber_delta=huber_delta,
        batch_size=batch_size,
        max_epochs=max_epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        gradient_clip_norm=gradient_clip_norm,
        early_stopping_patience=patience,
        early_stopping_min_delta=min_delta,
        lr_scheduler=scheduler,
        num_threads=num_threads,
        num_workers=num_workers,
        max_train_windows=max_train_windows,
        train_stride_h=train_stride_h,
        shuffle=shuffle,
        params=resolved_params,
        feature_groups=feature_groups,
        seed=seed,
        quantiles=quantiles,
        auxiliary_targets=auxiliary_targets,
        target_ranges=target_ranges,
        target_weights=target_weights,
        horizons_h=horizons_h,
    )
