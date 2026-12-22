"""Packaging, model registry and integrity checks for exported bundles (Phase 8).

One exported version lives in ``models/<site_id>/<version>/`` and contains a
root ``bundle.json`` manifest (site metadata, training range, targets/horizons,
library versions and SHA-256 for every packaged file), ``config.yaml``,
``metrics.json``, ``model_card.md`` and the portable model files:

* sequence models: ``sequence/weights.safetensors``, ``sequence/scaler.json``,
  optional ``sequence/target_scaler.json`` and the exported
  ``sequence/model.onnx`` (portable inference);
* tabular models: one directory per ``(target, horizon)`` under
  ``<target>/h_<HH>/`` with native LightGBM/Ridge files, scaler and checksums.

Training/export/promotion/prediction commands are human-run (AGENTS.md rule 11).
"""

from __future__ import annotations

import importlib.metadata
import json
import platform
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cloudcast import __version__
from cloudcast.models.bundle_guard import (
    DEFAULT_SITE_TOLERANCE_DEG,
    sha256_file,
    verify_site_match,
)
from cloudcast.models.sequence_bundle import BundleError as SequenceBundleError
from cloudcast.models.sequence_bundle import SequenceModelBundle
from cloudcast.models.sequence_onnx import ONNX_FILE, export_sequence_onnx
from cloudcast.models.tabular_bundle import BundleError as TabularBundleError
from cloudcast.models.tabular_bundle import TabularModelBundle
from cloudcast.utils.config import load_site, project_root

PACKAGE_VERSION = 1
BUNDLE_FILE = "bundle.json"
LATEST_FILE = "latest.json"
CONFIG_FILE = "config.yaml"
METRICS_FILE = "metrics.json"
MODEL_CARD_FILE = "model_card.md"
SEQUENCE_DIR = "sequence"

_LIBRARY_DISTRIBUTIONS = (
    "numpy",
    "pandas",
    "pyarrow",
    "PyYAML",
    "typer",
    "scikit-learn",
    "lightgbm",
    "torch",
    "safetensors",
    "onnx",
    "onnxruntime",
    "onnxscript",
)


class PackagingError(ValueError):
    """A bundle is missing, corrupt, inconsistent or ineligible for promotion."""


def collect_library_versions() -> dict[str, str | None]:
    """Return the Python/package versions recorded in exported manifests."""
    versions: dict[str, str | None] = {
        "python": platform.python_version(),
        "cloudcast": __version__,
    }
    for name in _LIBRARY_DISTRIBUTIONS:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _current_library_version(name: str) -> str | None:
    if name == "python":
        return platform.python_version()
    if name == "cloudcast":
        return __version__
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def library_version_warnings(
    recorded: dict[str, Any] | None,
    *,
    current: dict[str, str | None] | None = None,
) -> list[str]:
    """Return non-fatal warnings when installed library versions differ from export time."""
    warnings: list[str] = []
    for name, exported in sorted((recorded or {}).items()):
        if exported is None:
            continue
        installed = (
            current.get(str(name)) if current is not None else _current_library_version(str(name))
        )
        if installed is None:
            warnings.append(
                f"bundle was exported with {name} {exported}, which is not installed "
                f"in this environment"
            )
        elif str(installed) != str(exported):
            warnings.append(
                f"bundle was exported with {name} {exported}; installed version is {installed}"
            )
    return warnings


def models_root(site_id: str, root: Path | None = None) -> Path:
    base = Path(root) if root is not None else project_root()
    return base / "models" / site_id


def version_dir(site_id: str, version: str, root: Path | None = None) -> Path:
    return models_root(site_id, root) / version


def latest_path(site_id: str, root: Path | None = None) -> Path:
    return models_root(site_id, root) / LATEST_FILE


def _load_json(path: Path, *, error: type[Exception] = PackagingError) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise error(f"file not found: {path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise error(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise error(f"{path}: expected a JSON object")
    return payload


def verify_package(
    path: Path,
    *,
    expected_site_id: str | None = None,
    expected_latitude: float | None = None,
    expected_longitude: float | None = None,
    site_tolerance: float = DEFAULT_SITE_TOLERANCE_DEG,
    verify_files: bool = True,
) -> dict[str, Any]:
    """Verify root manifest site metadata and every packaged file SHA-256."""
    path = Path(path)
    manifest_path = path / BUNDLE_FILE
    if not manifest_path.is_file():
        raise PackagingError(
            f"bundle manifest not found: {manifest_path}; run `export` to package the run first"
        )
    payload = _load_json(manifest_path)
    if int(payload.get("bundle_version", -1)) != PACKAGE_VERSION:
        raise PackagingError(f"unsupported bundle_version {payload.get('bundle_version')!r}")
    if payload.get("kind") not in ("sequence", "tabular"):
        raise PackagingError(f"unsupported bundle kind {payload.get('kind')!r}")
    site = payload.get("site")
    if not isinstance(site, dict):
        raise PackagingError("bundle manifest is missing site metadata")
    verify_site_match(
        site,
        expected_site_id=expected_site_id,
        expected_latitude=expected_latitude,
        expected_longitude=expected_longitude,
        tolerance=site_tolerance,
        error=PackagingError,
    )
    required = (CONFIG_FILE, METRICS_FILE, MODEL_CARD_FILE)
    for name in required:
        if not (path / name).is_file():
            raise PackagingError(f"missing bundle file: {path / name}")
    hashes = payload.get("sha256")
    if not isinstance(hashes, dict) or not hashes:
        raise PackagingError("bundle manifest is missing sha256 checksums")
    if verify_files:
        for name, expected in sorted(hashes.items()):
            candidate = path / str(name)
            try:
                candidate.resolve().relative_to(path.resolve())
            except ValueError as exc:
                raise PackagingError(f"bundle manifest path escapes bundle: {name!r}") from exc
            if not candidate.is_file():
                raise PackagingError(f"missing bundle file: {candidate}")
            if sha256_file(candidate) != str(expected):
                raise PackagingError(f"SHA-256 mismatch for {candidate}")
    return payload


def _primary_metric(metrics: dict[str, Any]) -> tuple[str, float]:
    target_metrics = metrics.get("target_metrics")
    if not isinstance(target_metrics, dict) or not target_metrics:
        raise PackagingError("recorded metrics.json has no target_metrics block")
    targets = metrics.get("primary_targets") or metrics.get("targets") or list(target_metrics)
    if not isinstance(targets, (list, tuple)) or not targets:
        raise PackagingError("recorded metrics.json has no primary target")
    target = str(targets[0])
    block = target_metrics.get(target)
    if not isinstance(block, dict):
        raise PackagingError(f"recorded metrics.json has no metrics for target {target!r}")
    try:
        value = float(block["val"]["overall"]["mae"])
    except (KeyError, TypeError, ValueError) as exc:
        raise PackagingError(
            f"recorded metrics.json is missing validation overall MAE for target {target!r}"
        ) from exc
    if value != value or value in (float("inf"), float("-inf")):
        raise PackagingError(f"validation MAE for target {target!r} is not finite")
    return target, value


def resolve_active_version(
    site_id: str,
    root: Path | None = None,
) -> tuple[str, Path]:
    """Return ``(version, path)`` for the promoted active model."""
    base = Path(root) if root is not None else project_root()
    pointer = latest_path(site_id, base)
    if not pointer.is_file():
        raise PackagingError(
            f"no active model for site {site_id!r}; run `train` first, then `export` and `promote`"
        )
    payload = _load_json(pointer)
    if payload.get("site_id") not in (None, site_id):
        raise PackagingError(
            f"latest.json site mismatch: {payload.get('site_id')!r} != {site_id!r}"
        )
    version = str(payload.get("version") or "").strip()
    if not version:
        raise PackagingError(f"{pointer}: missing 'version'")
    path = version_dir(site_id, version, base)
    if not (path / BUNDLE_FILE).is_file():
        raise PackagingError(
            f"active model {version!r} for site {site_id!r} is missing; "
            "run `train` first (or `export`/`promote` another run)"
        )
    return version, path


def resolve_model_path(
    site_id: str,
    model: str | Path | None = None,
    root: Path | None = None,
) -> tuple[str, Path]:
    """Resolve ``--model`` (bundle path or version id) or the active version."""
    base = Path(root) if root is not None else project_root()
    if model is None:
        return resolve_active_version(site_id, base)
    raw = str(model).strip()
    if not raw:
        raise PackagingError("--model must not be empty")
    if raw == "latest":
        return resolve_active_version(site_id, base)
    candidates: list[Path] = []
    candidate = Path(raw)
    if candidate.is_absolute():
        candidates.append(candidate)
    else:
        candidates.extend(
            [
                candidate,
                base / candidate,
                version_dir(site_id, raw, base),
            ]
        )
    path = next((item for item in candidates if item.is_dir()), None)
    if path is None:
        raise PackagingError(
            f"model bundle not found: {raw}; run `train` first, then `export` "
            "and pass `--model models/<site_id>/<version>`"
        )
    path = path.resolve()
    if not (path / BUNDLE_FILE).is_file():
        raise PackagingError(f"model bundle has no root {BUNDLE_FILE}: {path}")
    version = str(_load_json(path / BUNDLE_FILE).get("version") or path.name)
    return version, path


def _training_range(metrics: dict[str, Any]) -> dict[str, str] | None:
    splits = metrics.get("splits")
    if not isinstance(splits, dict) or not splits.get("train"):
        return None
    text = str(splits["train"])
    if " .. " in text:
        start, end = text.split(" .. ", 1)
        return {"start_utc": start.strip(), "end_utc": end.strip()}
    return {"train": text}


def _read_config(config_path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError:  # pragma: no cover - PyYAML is a base dependency
        return {}
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _format_metric(value: Any, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if number != number or number in (float("inf"), float("-inf")):
        return "n/a"
    return f"{number:.{digits}f}"


def _metrics_lines(metrics: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    target_metrics = metrics.get("target_metrics")
    if not isinstance(target_metrics, dict) or not target_metrics:
        return ["- No validation/test metrics recorded in metrics.json."]
    for target, block in target_metrics.items():
        if not isinstance(block, dict):
            continue
        lines.append(f"### `{target}`")
        for split_name in ("val", "test"):
            split = block.get(split_name)
            if not isinstance(split, dict):
                continue
            overall = split.get("overall")
            if isinstance(overall, dict):
                lines.append(
                    f"- **{split_name}**: MAE {_format_metric(overall.get('mae'))} · "
                    f"RMSE {_format_metric(overall.get('rmse'))} · "
                    f"bias {_format_metric(overall.get('bias'))} · n {overall.get('n', 'n/a')}"
                )
            per_horizon = split.get("per_horizon")
            if isinstance(per_horizon, list) and per_horizon:
                parts = []
                for row in per_horizon:
                    if isinstance(row, dict) and "horizon_h" in row and "mae" in row:
                        parts.append(f"{int(row['horizon_h'])}h {_format_metric(row['mae'])}")
                if parts:
                    lines.append(f"  - MAE/h: {', '.join(parts)}")
            probabilistic = split.get("probabilistic")
            if isinstance(probabilistic, dict):
                keys = (
                    "crps",
                    "coverage_80",
                    "mean_width_80",
                    "accuracy",
                    "macro_f1",
                    "brier",
                    "log_loss",
                    "ece",
                )
                present = [
                    f"{key} {_format_metric(probabilistic[key])}"
                    for key in keys
                    if probabilistic.get(key) is not None
                ]
                if present:
                    lines.append(f"  - Probabilistic: {', '.join(present)}")
        lines.append("")
    return lines


def render_model_card(manifest: dict[str, Any], metrics: dict[str, Any]) -> str:
    """Render ``model_card.md`` from recorded run metadata and metrics only."""
    site = manifest.get("site") if isinstance(manifest.get("site"), dict) else {}
    components = manifest.get("components") if isinstance(manifest.get("components"), dict) else {}
    sequence = components.get("sequence") if isinstance(components, dict) else None
    tabular = components.get("tabular") if isinstance(components, dict) else None
    horizons = manifest.get("horizons_h") or []
    targets = manifest.get("targets") or []
    primary = manifest.get("primary_targets") or targets
    lines = [
        f"# Model card — `{manifest.get('site_id')}` — `{manifest.get('version')}`",
        "",
        "## Intended use",
        "",
        f"- Point (or probabilistic, when configured) cloud-cover forecasting for site "
        f"`{manifest.get('site_id')}` only, at horizons {horizons} h.",
        "- One model per location. The inference guard refuses a bundle if the requested "
        "site id or coordinates do not match the site metadata recorded here.",
        "- Not intended for severe-weather warnings, aviation, marine or other safety-critical "
        "decisions.",
        "",
        "## Model and data",
        "",
        f"- Bundle kind: `{manifest.get('kind')}` · model: `{manifest.get('model')}` · "
        f"run/version: `{manifest.get('version')}` · git: `{manifest.get('git_hash')}`.",
        f"- Site metadata: latitude {site.get('latitude')}, longitude {site.get('longitude')}, "
        f"timezone `{site.get('timezone')}`."
        + (
            f", elevation {site.get('elevation_m')} m."
            if site.get("elevation_m") is not None
            else "."
        ),
        f"- Targets: {targets} (primary: {primary}). Feature groups: "
        f"{manifest.get('feature_groups')}.",
        f"- Source: `{metrics.get('source')}`. Training range: "
        f"{manifest.get('training_range')}. Splits: `{metrics.get('splits')}`.",
    ]
    if isinstance(sequence, dict):
        lines.append(
            f"- Sequence window: {sequence.get('window_h')} h ending at issue time; "
            f"{len(sequence.get('channels') or [])} channels; "
            f"output `{metrics.get('output')}`; loss `{metrics.get('loss')}`; "
            f"exported ONNX: `{sequence.get('onnx_file')}`."
        )
    if isinstance(tabular, list):
        subsets = sorted(
            {
                str(item.get("kind"))
                for item in tabular
                if isinstance(item, dict) and item.get("kind")
            }
        )
        lines.append(
            f"- Tabular sub-bundles: {len(tabular)} native model(s) for "
            f"{len(targets)} target(s) × {len(horizons)} horizon(s), kind(s) {subsets}."
        )
    lines.extend(
        [
            f"- Library versions at export: `{manifest.get('library_versions')}`.",
            "",
            "## Recorded metrics",
            "",
            "Validation selected models/early stopping; the test split is the honest "
            "hold-out. Values below are copied from the run's `metrics.json`.",
            "",
            *_metrics_lines(metrics),
            "## Limitations",
            "",
            "- One site only; do not reuse these weights for another location.",
            "- Skill generally degrades with horizon; see per-horizon MAE above.",
            "- Historical reanalysis/model source may differ from live conditions; "
            "forecast validity is bounded by input data coverage and quality.",
            "- Quantile/probability outputs are uncalibrated for future distribution shift unless "
            "a calibration is recorded above.",
        ]
    )
    for warning in metrics.get("warnings") or []:
        lines.append(f"- Recorded warning: {warning}")
    lines.extend(
        [
            "",
            "## Integrity and provenance",
            "",
            f"- Exported {manifest.get('exported_utc')}; created {manifest.get('created_utc')}.",
            "- Loading verifies the SHA-256 of every packaged file and the site metadata.",
            "- `predict` loads this bundle without training; `config.yaml` and `metrics.json` "
            "are copied from the experiment run.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_model_card(model_dir: Path, manifest: dict[str, Any], metrics: dict[str, Any]) -> Path:
    path = model_dir / MODEL_CARD_FILE
    path.write_text(render_model_card(manifest, metrics), encoding="utf-8", newline="\n")
    return path


def _sequence_manifest(
    model_dir: Path,
    site: Any,
    *,
    library_versions: dict[str, Any],
) -> dict[str, Any]:
    seq_dir = model_dir / SEQUENCE_DIR
    try:
        bundle = SequenceModelBundle.load(
            seq_dir,
            backend="torch",
            expected_site_id=site.site_id,
            expected_latitude=site.latitude,
            expected_longitude=site.longitude,
        )
    except SequenceBundleError as exc:
        raise PackagingError(f"invalid sequence bundle at {seq_dir}: {exc}") from exc
    onnx_path = seq_dir / ONNX_FILE
    try:
        export_sequence_onnx(bundle, onnx_path)
    except Exception as exc:
        raise PackagingError(f"ONNX export failed for {seq_dir}: {exc}") from exc
    bundle.write_onnx_metadata(seq_dir, onnx_path, library_versions=library_versions)
    component = {
        "path": SEQUENCE_DIR,
        "bundle_file": f"{SEQUENCE_DIR}/bundle.json",
        "model_kind": bundle.model_kind,
        "onnx_file": f"{SEQUENCE_DIR}/{onnx_path.name}",
        "weights_file": f"{SEQUENCE_DIR}/weights.safetensors",
        "scaler_file": f"{SEQUENCE_DIR}/scaler.json",
        "window_h": int(bundle.window_h),
        "channels": list(bundle.channel_names),
        "target_features": list(bundle.target_feature_names),
        "targets": list(bundle.target_names),
        "horizons": [int(h) for h in bundle.horizons],
        "quantile_levels": [float(level) for level in bundle.quantile_levels],
        "target_ranges": {
            name: [float(bounds[0]), float(bounds[1])]
            for name, bounds in bundle.target_ranges.items()
        },
    }
    return {
        "components": {"sequence": component},
        "targets": list(bundle.target_names),
        "horizons_h": [int(h) for h in bundle.horizons],
        "model": bundle.model_kind,
    }


def _tabular_components(
    model_dir: Path,
    site: Any,
) -> tuple[list[dict[str, Any]], list[str], list[int]]:
    components: list[dict[str, Any]] = []
    targets: list[str] = []
    horizons: list[int] = []
    for target_dir in sorted(
        path for path in model_dir.iterdir() if path.is_dir() and path.name != SEQUENCE_DIR
    ):
        for horizon_dir in sorted(
            (path for path in target_dir.iterdir() if path.is_dir() and path.name.startswith("h_")),
            key=lambda path: int(path.name[2:]) if path.name[2:].isdigit() else path.name,
        ):
            if not (horizon_dir / "bundle.json").is_file():
                continue
            try:
                bundle = TabularModelBundle.load(
                    horizon_dir,
                    expected_site_id=site.site_id,
                    expected_latitude=site.latitude,
                    expected_longitude=site.longitude,
                )
            except TabularBundleError as exc:
                raise PackagingError(f"invalid tabular bundle at {horizon_dir}: {exc}") from exc
            sub_payload = _load_json(horizon_dir / "bundle.json")
            relative = f"{target_dir.name}/{horizon_dir.name}"
            artifacts = sorted({*sub_payload.get("sha256", {}).keys(), "bundle.json"})
            horizon = int(bundle.horizons[0]) if bundle.horizons else int(horizon_dir.name[2:])
            component = {
                "target": bundle.target,
                "horizon_h": horizon,
                "path": relative,
                "bundle_file": f"{relative}/bundle.json",
                "files": [f"{relative}/{name}" for name in artifacts],
                "kind": bundle.kind,
                "feature_names": list(bundle.feature_names),
                "feature_count": len(bundle.feature_names),
                "bias": float(bundle.bias),
                "quantiles": [float(level) for level in bundle.quantiles],
                "class_labels": list(bundle.class_labels),
                "bins": [float(edge) for edge in bundle.bins],
                "temperature": float(bundle.temperature),
            }
            components.append(component)
            if bundle.target not in targets:
                targets.append(bundle.target)
            if horizon not in horizons:
                horizons.append(horizon)
    if not components:
        raise PackagingError(
            f"no tabular bundles found in {model_dir}; run `train` first or export a sequence run"
        )
    return components, targets, sorted(horizons)


def export_run(
    site_id: str,
    run_id: str,
    root: Path | None = None,
) -> dict[str, Any]:
    """Package an already-trained run for portable inference (human-run).

    The raw run bundle under ``models/<site_id>/<run_id>/`` is augmented in
    place with ``config.yaml``, ``metrics.json``, ``model_card.md`` and a root
    ``bundle.json`` manifest.  Sequence bundles also export ``model.onnx`` and
    verify PyTorch/ONNX-parity.  ``latest.json`` is never written here.
    """
    base = Path(root) if root is not None else project_root()
    site = load_site(site_id, base)
    run_id = str(run_id)
    experiment_dir = base / "experiments" / site_id / run_id
    model_dir = version_dir(site_id, run_id, base)
    if not experiment_dir.is_dir() or not (experiment_dir / CONFIG_FILE).is_file():
        raise PackagingError(f"experiment run not found: {experiment_dir}; run `train` first")
    if not (experiment_dir / METRICS_FILE).is_file():
        raise PackagingError(
            f"experiment metrics not found: {experiment_dir / METRICS_FILE}; run `train` first"
        )
    if not model_dir.is_dir():
        raise PackagingError(f"model bundle directory not found: {model_dir}; run `train` first")
    metrics = _load_json(experiment_dir / METRICS_FILE)
    config = _read_config(experiment_dir / CONFIG_FILE)
    libs = collect_library_versions()
    manifest: dict[str, Any] = {
        "bundle_version": PACKAGE_VERSION,
        "package_version": PACKAGE_VERSION,
        "kind": "sequence",
        "version": run_id,
        "run_id": run_id,
        "site_id": site_id,
        "site": {
            "site_id": site.site_id,
            "latitude": site.latitude,
            "longitude": site.longitude,
            "elevation_m": site.elevation_m,
            "timezone": site.timezone,
        },
        "config_file": CONFIG_FILE,
        "metrics_file": METRICS_FILE,
        "model_card_file": MODEL_CARD_FILE,
        "model": metrics.get("model") or config.get("model"),
        "task": metrics.get("task"),
        "git_hash": metrics.get("git_hash"),
        "created_utc": metrics.get("created_utc"),
        "exported_utc": datetime.now(UTC).isoformat(),
        "training_range": _training_range(metrics),
        "splits": metrics.get("splits"),
        "source": metrics.get("source"),
        "targets": metrics.get("targets") or config.get("targets") or [],
        "primary_targets": (
            metrics.get("primary_targets") or metrics.get("targets") or config.get("targets") or []
        ),
        "horizons_h": metrics.get("horizons_h") or config.get("horizons_h") or [],
        "feature_groups": metrics.get("feature_groups") or config.get("feature_groups"),
        "library_versions": libs,
    }
    sequence_dir = model_dir / SEQUENCE_DIR
    has_sequence = (sequence_dir / "bundle.json").is_file()
    tabular_candidates = list(model_dir.glob("*/h_*/bundle.json"))
    if has_sequence and tabular_candidates:
        raise PackagingError(
            f"{model_dir} contains both sequence and tabular bundles; export one model kind per run"
        )
    if has_sequence:
        sequence_info = _sequence_manifest(model_dir, site, library_versions=libs)
        manifest.update(
            {
                "kind": "sequence",
                "model": sequence_info["model"],
                "targets": sequence_info["targets"],
                "horizons_h": sequence_info["horizons_h"],
                "components": sequence_info["components"],
            }
        )
    elif tabular_candidates:
        tabular, targets, horizons = _tabular_components(model_dir, site)
        manifest.update(
            {
                "kind": "tabular",
                "targets": targets,
                "horizons_h": horizons,
                "components": {"tabular": tabular},
            }
        )
    else:
        raise PackagingError(f"no model bundle found in {model_dir}; run `train` first")

    shutil.copyfile(experiment_dir / CONFIG_FILE, model_dir / CONFIG_FILE)
    shutil.copyfile(experiment_dir / METRICS_FILE, model_dir / METRICS_FILE)
    _write_model_card(model_dir, manifest, metrics)

    manifest_path = model_dir / BUNDLE_FILE
    file_hashes: dict[str, str] = {}
    for file_path in sorted(model_dir.rglob("*")):
        if not file_path.is_file() or file_path == manifest_path:
            continue
        relative = file_path.relative_to(model_dir).as_posix()
        file_hashes[relative] = sha256_file(file_path)
    manifest["sha256"] = file_hashes
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "path": model_dir,
        "manifest": manifest,
        "files": sorted(file_hashes),
        "sequence_onnx": (
            str(model_dir / manifest["components"]["sequence"]["onnx_file"])
            if manifest["kind"] == "sequence"
            else None
        ),
    }


def _load_manifest_for_version(
    site_id: str,
    version: str,
    base: Path,
) -> tuple[Path, dict[str, Any], dict[str, Any] | None]:
    path = version_dir(site_id, version, base)
    manifest_path = path / BUNDLE_FILE
    if not manifest_path.is_file():
        raise PackagingError(
            f"model version {version!r} not found for site {site_id!r}; run `train` first"
        )
    payload = _load_json(manifest_path)
    metrics_path = path / METRICS_FILE
    metrics = _load_json(metrics_path) if metrics_path.is_file() else None
    return path, payload, metrics


def promote_version(
    site_id: str,
    version: str,
    root: Path | None = None,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Promote a version to ``latest.json`` if its validation MAE beats the active one."""
    base = Path(root) if root is not None else project_root()
    load_site(site_id, base)
    path, manifest, metrics = _load_manifest_for_version(site_id, version, base)
    site = load_site(site_id, base)
    manifest = verify_package(
        path,
        expected_site_id=site.site_id,
        expected_latitude=site.latitude,
        expected_longitude=site.longitude,
    )
    if metrics is None:
        raise PackagingError(f"{path / METRICS_FILE} is missing; cannot read validation metric")
    target, mae = _primary_metric(metrics)
    pointer = latest_path(site_id, base)
    previous_version: str | None = None
    previous_mae: float | None = None
    previous_target: str | None = None
    forced = False
    if pointer.is_file():
        current = _load_json(pointer)
        previous_version = str(current.get("version") or "") or None
        if previous_version == version:
            return {
                "site_id": site_id,
                "version": version,
                "changed": False,
                "reason": "already active",
                "validation_target": target,
                "validation_mae": mae,
                "previous_version": previous_version,
                "promoted_utc": current.get("promoted_utc"),
            }
        if previous_version is not None:
            _, _, current_metrics = _load_manifest_for_version(site_id, previous_version, base)
            if current_metrics is not None:
                try:
                    previous_target, previous_mae = _primary_metric(current_metrics)
                except PackagingError:
                    previous_mae = None
            if not force:
                if previous_mae is None:
                    raise PackagingError(
                        "cannot compare validation MAE against active version "
                        f"{previous_version!r}; use --force to promote anyway"
                    )
                if not mae < previous_mae:
                    raise PackagingError(
                        f"version {version!r} validation MAE {mae:.4f} does not beat active "
                        f"version {previous_version!r} ({previous_mae:.4f}); use --force to "
                        "promote anyway"
                    )
            else:
                forced = previous_mae is not None and not (mae < previous_mae)
        elif not force:
            # Corrupt/empty previous pointer has no metric to compare against.
            forced = True
    payload = {
        "site_id": site_id,
        "version": version,
        "promoted_utc": datetime.now(UTC).isoformat(),
        "validation_metric": "overall_mae",
        "validation_target": target,
        "validation_mae": float(mae),
        "previous_version": previous_version,
        "previous_validation_mae": previous_mae,
        "previous_validation_target": previous_target,
        "forced": bool(forced and previous_version is not None),
        "model": manifest.get("model"),
        "kind": manifest.get("kind"),
    }
    pointer.parent.mkdir(parents=True, exist_ok=True)
    temp = pointer.with_name(pointer.name + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(pointer)
    return {
        **payload,
        "changed": True,
    }


def list_models(site_id: str, root: Path | None = None) -> list[dict[str, Any]]:
    """List exported model versions and their recorded validation metrics for one site."""
    base = Path(root) if root is not None else project_root()
    directory = models_root(site_id, base)
    if not directory.is_dir():
        return []
    active_version: str | None = None
    pointer = directory / LATEST_FILE
    if pointer.is_file():
        try:
            active_version = str(_load_json(pointer).get("version") or "") or None
        except PackagingError:
            active_version = None
    rows: list[dict[str, Any]] = []
    for path in sorted(item for item in directory.iterdir() if item.is_dir()):
        manifest_path = path / BUNDLE_FILE
        if not manifest_path.is_file():
            continue
        record: dict[str, Any] = {
            "version": path.name,
            "path": path,
            "active": path.name == active_version,
            "kind": None,
            "model": None,
            "validation_target": None,
            "validation_mae": None,
            "exported_utc": None,
            "error": None,
        }
        try:
            manifest = _load_json(manifest_path)
            record.update(
                {
                    "kind": manifest.get("kind"),
                    "model": manifest.get("model"),
                    "exported_utc": manifest.get("exported_utc"),
                    "site_id": manifest.get("site_id"),
                }
            )
            metrics_path = path / METRICS_FILE
            if metrics_path.is_file():
                target, mae = _primary_metric(_load_json(metrics_path))
                record["validation_target"] = target
                record["validation_mae"] = mae
        except PackagingError as exc:
            record["error"] = str(exc)
        rows.append(record)
    rows.sort(key=lambda row: str(row.get("version") or ""), reverse=True)
    return rows


__all__ = [
    "BUNDLE_FILE",
    "CONFIG_FILE",
    "LATEST_FILE",
    "METRICS_FILE",
    "MODEL_CARD_FILE",
    "PACKAGE_VERSION",
    "PackagingError",
    "collect_library_versions",
    "export_run",
    "latest_path",
    "library_version_warnings",
    "list_models",
    "models_root",
    "promote_version",
    "render_model_card",
    "resolve_active_version",
    "resolve_model_path",
    "verify_package",
    "version_dir",
]
