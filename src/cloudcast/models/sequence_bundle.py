"""Portable sequence-model bundle (TASKS.md T5.5a).

Bundle directory contents: ``weights.safetensors``, ``scaler.json``, optional
``target_scaler.json`` (train-only target-time feature scaling) and
``bundle.json`` (site metadata, targets, horizons, channel/target-feature order,
architecture parameters, training range, library versions and a SHA-256 for
every file). Loading verifies checksums and the optional site id, reads weights
on CPU first and rebuilds the same architecture. No pickle is used.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cloudcast.features.windows import WindowScaler
from cloudcast.models.bundle_guard import (
    DEFAULT_SITE_TOLERANCE_DEG,
    sha256_file,
    verify_site_match,
)
from cloudcast.models.dependencies import MissingDependencyError
from cloudcast.models.sequence import build_sequence_model, require_safetensors, require_torch
from cloudcast.models.sequence_onnx import ONNX_FILE, load_onnx_runtime

BUNDLE_VERSION = 1
BUNDLE_FILE = "bundle.json"
SCALER_FILE = "scaler.json"
TARGET_SCALER_FILE = "target_scaler.json"
WEIGHTS_FILE = "weights.safetensors"


class BundleError(ValueError):
    """A saved sequence bundle is missing, corrupt or does not match metadata."""


def _sha256(path: Path) -> str:
    return sha256_file(path)


@dataclass
class SequenceModelBundle:
    """A fitted sequence model with scaler, metadata and integrity checks."""

    model_kind: str
    arch_params: dict[str, Any]
    output_mode: str
    window_h: int
    channel_names: tuple[str, ...]
    target_feature_names: tuple[str, ...]
    target_names: tuple[str, ...]
    horizons: tuple[int, ...]
    scaler: WindowScaler
    site: dict[str, Any]
    metadata: dict[str, Any]
    model: Any | None = None
    device: str = "cpu"
    quantile_levels: tuple[float, ...] = ()
    target_ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    target_feature_scaler: WindowScaler | None = None
    onnx_file: str | None = None
    onnx_sha256: str | None = None
    backend: str = "torch"
    onnx_runtime: Any | None = None

    def _ordered_target_ranges(self) -> tuple[tuple[float, float], ...]:
        ranges: list[tuple[float, float]] = []
        for name in self.target_names:
            bounds = self.target_ranges.get(name, (0.0, 100.0))
            low, high = float(bounds[0]), float(bounds[1])
            if not np.isfinite(low) or not np.isfinite(high) or not low < high:
                raise BundleError(f"invalid target range for {name!r}: {bounds!r}")
            ranges.append((low, high))
        return tuple(ranges)

    def predict(self, windows_raw: Any, target_features: Any) -> np.ndarray:
        """Normalise raw windows and return predictions clipped per target range.

        ``windows_raw`` has shape ``(batch, window_h, channels)`` and
        ``target_features`` ``(batch, horizons, target_feature_count)``; raw
        inputs are converted with the train-fitted channel and target-feature
        scalers (legacy bundles without a target-feature scaler pass target
        features through unchanged). Point bundles return
        ``(batch, targets, horizons)``; quantile bundles return
        ``(batch, targets, horizons, num_quantiles)`` sorted ascending. Legacy
        bundles without ``target_ranges`` clip to [0, 100]. ONNX bundles run
        through ``onnxruntime`` on CPU without importing PyTorch.
        """
        if self.backend == "onnx":
            if self.onnx_runtime is None:
                raise BundleError("bundle has no ONNX runtime; load it first")
        elif self.model is None:
            raise BundleError("bundle has no in-memory model; load it first")
        raw = np.asarray(windows_raw, dtype=np.float32)
        if raw.ndim == 2:
            raw = raw[None, ...]
        if raw.ndim != 3 or raw.shape[1:] != (self.window_h, len(self.channel_names)):
            raise BundleError(
                f"expected windows (batch, {self.window_h}, {len(self.channel_names)}), "
                f"got {raw.shape}"
            )
        tf = np.asarray(target_features, dtype=np.float32)
        if tf.ndim == 2:
            tf = tf[None, ...]
        if tf.shape[1:] != (len(self.horizons), len(self.target_feature_names)):
            raise BundleError(
                "target features must have shape "
                f"(batch, {len(self.horizons)}, {len(self.target_feature_names)}), got {tf.shape}"
            )
        if self.backend == "onnx":
            try:
                return self.onnx_runtime.predict(raw, tf)
            except BundleError:
                raise
            except Exception as exc:  # pragma: no cover - runtime implementation error
                raise BundleError(f"ONNX prediction failed: {exc}") from exc
        torch, _, _ = require_torch()
        batch, window_h, channels = raw.shape
        flat = self.scaler.transform(raw.reshape(batch * window_h, channels))
        normalized = flat.reshape(batch, window_h, channels)
        x_tensor = torch.from_numpy(normalized).to(device=self.device)
        if self.target_feature_scaler is not None:
            if self.target_feature_scaler.channel_names != self.target_feature_names:
                raise BundleError("target-feature scaler order does not match bundle metadata")
            tf_scaled = self.target_feature_scaler.transform(
                tf.reshape(-1, len(self.target_feature_names))
            ).reshape(tf.shape)
            tf = np.ascontiguousarray(tf_scaled, dtype=np.float32)
        tf_tensor = torch.from_numpy(np.ascontiguousarray(tf)).to(device=self.device)
        self.model.eval()
        with torch.no_grad():
            predictions = self.model.predict_percent(x_tensor, tf_tensor)
        result = predictions.detach().cpu().numpy().astype(np.float64)
        ranges = self._ordered_target_ranges()
        shape = (1, len(self.target_names)) + (1,) * (result.ndim - 2)
        low = np.asarray([bounds[0] for bounds in ranges], dtype=np.float64).reshape(shape)
        high = np.asarray([bounds[1] for bounds in ranges], dtype=np.float64).reshape(shape)
        return np.minimum(np.maximum(result, low), high)

    def save(self, path: Path) -> Path:
        """Write weights, scaler and bundle metadata; return the directory."""
        if self.model is None:
            raise BundleError("cannot save a bundle without a model")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        st = require_safetensors()
        weights_path = path / WEIGHTS_FILE
        state_dict = {
            name: tensor.detach().cpu().contiguous()
            for name, tensor in self.model.state_dict().items()
        }
        st.save_file(state_dict, str(weights_path))
        scaler_path = path / SCALER_FILE
        self.scaler.save(scaler_path)
        files = {
            WEIGHTS_FILE: _sha256(weights_path),
            SCALER_FILE: _sha256(scaler_path),
        }
        if self.target_feature_scaler is not None:
            if self.target_feature_scaler.channel_names != self.target_feature_names:
                raise BundleError("target-feature scaler order does not match bundle metadata")
            target_scaler_path = path / TARGET_SCALER_FILE
            self.target_feature_scaler.save(target_scaler_path)
            files[TARGET_SCALER_FILE] = _sha256(target_scaler_path)
        target_ranges = {
            name: [float(bounds[0]), float(bounds[1])]
            for name, bounds in zip(self.target_names, self._ordered_target_ranges(), strict=False)
        }
        payload: dict[str, Any] = {
            "bundle_version": BUNDLE_VERSION,
            "model_kind": self.model_kind,
            "arch_params": self.arch_params,
            "output": self.output_mode,
            "window_h": int(self.window_h),
            "channel_names": list(self.channel_names),
            "target_feature_names": list(self.target_feature_names),
            "target_names": list(self.target_names),
            "horizons": [int(h) for h in self.horizons],
            "quantile_levels": [float(level) for level in self.quantile_levels],
            "target_ranges": target_ranges,
            "site": self.site,
            "metadata": self.metadata,
            "model_file": WEIGHTS_FILE,
            "scaler_file": SCALER_FILE,
            "sha256": files,
        }
        if self.target_feature_scaler is not None:
            payload["target_scaler_file"] = TARGET_SCALER_FILE
        if self.onnx_file is not None:
            payload["onnx_file"] = self.onnx_file
        if self.onnx_sha256 is not None:
            payload["onnx_sha256"] = self.onnx_sha256
        (path / BUNDLE_FILE).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return path

    def write_onnx_metadata(
        self,
        path: Path,
        onnx_path: Path,
        *,
        library_versions: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record an exported ONNX file and its SHA-256 in ``bundle.json``."""
        path = Path(path)
        onnx_path = Path(onnx_path)
        if not onnx_path.is_file():
            raise BundleError(f"missing ONNX model file: {onnx_path}")
        bundle_path = path / BUNDLE_FILE
        payload = json.loads(bundle_path.read_text(encoding="utf-8"))
        try:
            relative = onnx_path.resolve().relative_to(path.resolve()).as_posix()
        except ValueError:
            relative = onnx_path.name
            candidate = path / relative
            if candidate != onnx_path and not candidate.is_file():
                raise BundleError("ONNX export must live inside the bundle directory") from None
        digest = _sha256(onnx_path)
        payload["onnx_file"] = relative
        payload["onnx_sha256"] = digest
        hashes = dict(payload.get("sha256") or {})
        hashes[relative] = digest
        payload["sha256"] = hashes
        if library_versions is not None:
            payload["library_versions"] = {
                str(key): (None if value is None else str(value))
                for key, value in library_versions.items()
            }
        bundle_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        self.onnx_file = relative
        self.onnx_sha256 = digest
        return payload

    @classmethod
    def load(
        cls,
        path: Path,
        *,
        device: str = "cpu",
        verify: bool = True,
        expected_site_id: str | None = None,
        expected_latitude: float | None = None,
        expected_longitude: float | None = None,
        site_tolerance: float = DEFAULT_SITE_TOLERANCE_DEG,
        backend: str = "auto",
    ) -> SequenceModelBundle:
        """Load a bundle, verify checksums/site and return it on ``device``.

        ``backend`` selects ``torch`` weights, the portable ONNX runtime
        (``onnxruntime``, no PyTorch import) or ``auto`` (ONNX when exported,
        otherwise PyTorch weights so pre-ONNX bundles keep loading).
        """
        if backend not in ("auto", "torch", "onnx"):
            raise BundleError(f"unknown backend {backend!r}; use auto, torch or onnx")
        path = Path(path)
        bundle_path = path / BUNDLE_FILE
        if not bundle_path.is_file():
            raise BundleError(f"bundle not found: {bundle_path}")
        payload = json.loads(bundle_path.read_text(encoding="utf-8"))
        if payload.get("bundle_version") != BUNDLE_VERSION:
            raise BundleError(f"unsupported bundle_version {payload.get('bundle_version')!r}")
        site = dict(payload.get("site") or {})
        verify_site_match(
            site,
            expected_site_id=expected_site_id,
            expected_latitude=expected_latitude,
            expected_longitude=expected_longitude,
            tolerance=site_tolerance,
            error=BundleError,
        )
        sha_map = payload.get("sha256") or {}
        if verify:
            for name, expected in sha_map.items():
                candidate = path / name
                if not candidate.is_file():
                    raise BundleError(f"missing bundle file: {candidate}")
                if _sha256(candidate) != expected:
                    raise BundleError(f"SHA-256 mismatch for {candidate}")
        onnx_name = payload.get("onnx_file")
        if onnx_name is None and ONNX_FILE in sha_map:
            onnx_name = ONNX_FILE
        if backend == "onnx" and onnx_name is None and (path / ONNX_FILE).is_file():
            onnx_name = ONNX_FILE
        onnx_expected = payload.get("onnx_sha256") or (
            sha_map.get(str(onnx_name)) if onnx_name is not None else None
        )
        onnx_candidate = path / str(onnx_name) if onnx_name is not None else None
        if backend == "onnx" and (onnx_candidate is None or not onnx_candidate.is_file()):
            missing = onnx_candidate if onnx_candidate is not None else path / ONNX_FILE
            raise BundleError(f"missing ONNX model file: {missing}")
        use_onnx = backend == "onnx" or (
            backend == "auto" and onnx_name is not None and onnx_candidate is not None
        )
        if use_onnx:
            assert onnx_name is not None and onnx_candidate is not None
            if not onnx_candidate.is_file():
                raise BundleError(f"missing ONNX model file: {onnx_candidate}")
            if verify and onnx_expected is not None and _sha256(onnx_candidate) != onnx_expected:
                raise BundleError(f"SHA-256 mismatch for {onnx_candidate}")
        scaler_path = path / str(payload.get("scaler_file", SCALER_FILE))
        if not scaler_path.is_file():
            raise BundleError(f"missing scaler file: {scaler_path}")
        scaler = WindowScaler.from_payload(json.loads(scaler_path.read_text(encoding="utf-8")))
        channel_names = tuple(str(name) for name in payload["channel_names"])
        if scaler.channel_names != channel_names:
            raise BundleError("scaler channel order does not match bundle.json")
        target_feature_names = tuple(str(name) for name in payload["target_feature_names"])
        target_feature_scaler: WindowScaler | None = None
        target_scaler_name = payload.get("target_scaler_file")
        if target_scaler_name is not None:
            target_scaler_path = path / str(target_scaler_name)
            if not target_scaler_path.is_file():
                raise BundleError(f"missing target scaler file: {target_scaler_path}")
            try:
                target_feature_scaler = WindowScaler.load(target_scaler_path)
            except (ValueError, KeyError, TypeError) as exc:
                raise BundleError(
                    f"invalid target scaler file {target_scaler_path}: {exc}"
                ) from exc
            if target_feature_scaler.channel_names != target_feature_names:
                raise BundleError("target-feature scaler order does not match bundle metadata")
        target_names = tuple(str(name) for name in payload["target_names"])
        horizons = tuple(int(h) for h in payload["horizons"])
        quantile_levels = tuple(float(level) for level in (payload.get("quantile_levels") or ()))
        raw_ranges = payload.get("target_ranges") or {}
        if not isinstance(raw_ranges, dict):
            raise BundleError("bundle target_ranges must be a mapping")
        target_ranges: dict[str, tuple[float, float]] = {}
        ordered_ranges: list[tuple[float, float]] = []
        for name in target_names:
            bounds = raw_ranges.get(name, [0.0, 100.0])
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                raise BundleError(f"bundle target_ranges.{name} must be [low, high]")
            low, high = float(bounds[0]), float(bounds[1])
            if not np.isfinite(low) or not np.isfinite(high) or not low < high:
                raise BundleError(f"bundle target_ranges.{name} must satisfy low < high")
            target_ranges[name] = (low, high)
            ordered_ranges.append((low, high))
        resolved_device = str(device)
        if use_onnx:
            assert onnx_candidate is not None and onnx_name is not None
            runtime = load_onnx_runtime(
                onnx_candidate,
                scaler=scaler,
                window_h=int(payload["window_h"]),
                channel_names=channel_names,
                target_feature_names=target_feature_names,
                target_names=target_names,
                horizons=horizons,
                quantile_levels=quantile_levels,
                target_ranges=target_ranges,
                target_feature_scaler=target_feature_scaler,
            )
            return cls(
                model_kind=str(payload["model_kind"]),
                arch_params=dict(payload.get("arch_params") or {}),
                output_mode=str(payload.get("output", "sigmoid")),
                window_h=int(payload["window_h"]),
                channel_names=channel_names,
                target_feature_names=target_feature_names,
                target_names=target_names,
                horizons=horizons,
                scaler=scaler,
                site=site,
                metadata=dict(payload.get("metadata") or {}),
                model=None,
                device="cpu",
                quantile_levels=quantile_levels,
                target_ranges=target_ranges,
                target_feature_scaler=target_feature_scaler,
                onnx_file=str(onnx_name),
                onnx_sha256=onnx_expected,
                backend="onnx",
                onnx_runtime=runtime,
            )
        model = build_sequence_model(
            str(payload["model_kind"]),
            input_channels=len(channel_names),
            num_targets=len(target_names),
            horizons=horizons,
            target_feature_dim=len(target_feature_names),
            params=dict(payload.get("arch_params") or {}),
            output_mode=str(payload.get("output", "sigmoid")),
            quantile_levels=quantile_levels,
            target_ranges=ordered_ranges,
            window_h=int(payload["window_h"]),
        )
        try:
            torch, _, _ = require_torch()
            st = require_safetensors()
            weights_path = path / str(payload.get("model_file", WEIGHTS_FILE))
            if not weights_path.is_file():
                raise BundleError(f"missing weights file: {weights_path}")
            state_dict = st.load_file(str(weights_path), device="cpu")
            model.load_state_dict(state_dict)
            model.to(device=torch.device(resolved_device))
            model.eval()
        except MissingDependencyError:
            raise
        except Exception as exc:  # pragma: no cover - corrupt tensor payload
            raise BundleError(f"failed to load model weights: {exc}") from exc
        return cls(
            model_kind=str(payload["model_kind"]),
            arch_params=dict(payload.get("arch_params") or {}),
            output_mode=str(payload.get("output", "sigmoid")),
            window_h=int(payload["window_h"]),
            channel_names=channel_names,
            target_feature_names=target_feature_names,
            target_names=target_names,
            horizons=horizons,
            scaler=scaler,
            site=site,
            metadata=dict(payload.get("metadata") or {}),
            model=model,
            device=resolved_device,
            quantile_levels=quantile_levels,
            target_ranges=target_ranges,
            target_feature_scaler=target_feature_scaler,
            onnx_file=str(onnx_name) if onnx_name is not None else None,
            onnx_sha256=onnx_expected,
            backend="torch",
        )
