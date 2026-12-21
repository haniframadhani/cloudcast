"""Portable tabular model bundle: native weights + scaler + feature order (T4.6a).

One directory per fitted model contains the native model file (LightGBM text or
Ridge JSON), ``scaler.json`` and ``bundle.json`` with the site/target metadata,
the exact feature order, an optional validation-fitted ``bias`` offset and a
SHA-256 for every file. Loading verifies the checksums and refuses a
feature-order mismatch; no pickle is used.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cloudcast.models.bundle_guard import DEFAULT_SITE_TOLERANCE_DEG, verify_site_match
from cloudcast.models.gbm import (
    GbmClassifierModel,
    GbmModel,
    QuantileGbmModel,
    quantile_model_filename,
)
from cloudcast.models.linear import RidgeModel
from cloudcast.utils.metrics import CLASS_BINS, CLASS_LABELS

BUNDLE_VERSION = 1
BUNDLE_FILE = "bundle.json"
SCALER_FILE = "scaler.json"
LIGHTGBM_FILE = "lgbm_model.txt"
CLASSIFIER_FILE = "lgbm_classifier.txt"
RIDGE_FILE = "ridge_model.json"


class BundleError(ValueError):
    """A saved bundle is missing, corrupt or does not match its metadata."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class TabularModelBundle:
    """A fitted tabular model plus everything needed to reload it safely."""

    kind: str
    target: str
    feature_names: tuple[str, ...]
    horizons: tuple[int, ...]
    site: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)
    model: RidgeModel | GbmModel | QuantileGbmModel | GbmClassifierModel | None = None
    # Mean validation bias (forecast - actual) subtracted at predict time when
    # the run enabled calibration; 0.0 means raw model output.
    bias: float = 0.0
    quantiles: tuple[float, ...] = ()
    class_labels: tuple[str, ...] = ()
    bins: tuple[float, ...] = ()
    temperature: float = 1.0

    def _matrix(self, X: Any) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            if tuple(X.columns) != self.feature_names:
                raise BundleError(
                    "feature order mismatch: use the exact feature_names stored in the bundle"
                )
            return X.to_numpy()
        matrix = np.asarray(X)
        if matrix.ndim == 2 and matrix.shape[1] != len(self.feature_names):
            raise BundleError(f"expected {len(self.feature_names)} features, got {matrix.shape[1]}")
        return matrix

    def predict(self, X: Any) -> np.ndarray:
        if self.model is None:
            raise BundleError("bundle has no in-memory model; load it first")
        matrix = self._matrix(X)
        if self.kind == "lightgbm_quantile":
            if not isinstance(self.model, QuantileGbmModel):
                raise BundleError("kind=lightgbm_quantile needs a QuantileGbmModel")
            raw = np.asarray(self.model.predict(matrix), dtype=float)
        elif self.kind == "lightgbm_classifier":
            if not isinstance(self.model, GbmClassifierModel):
                raise BundleError("kind=lightgbm_classifier needs a GbmClassifierModel")
            raw = np.asarray(self.model.predict(matrix), dtype=float)
        else:
            raw = np.asarray(self.model.predict(matrix), dtype=float)
        return np.clip(raw - float(self.bias), 0.0, 100.0)

    def predict_quantiles(self, X: Any) -> np.ndarray:
        """Predict quantiles with shape ``(n, len(quantiles))`` (quantile bundles)."""
        if self.kind != "lightgbm_quantile":
            raise BundleError("predict_quantiles is only available for quantile bundles")
        if self.model is None:
            raise BundleError("bundle has no in-memory model; load it first")
        if not isinstance(self.model, QuantileGbmModel):
            raise BundleError("kind=lightgbm_quantile needs a QuantileGbmModel")
        matrix = self._matrix(X)
        quantiles = np.asarray(self.model.predict_quantiles(matrix), dtype=float)
        return np.clip(quantiles - float(self.bias), 0.0, 100.0)

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict calibrated class probabilities ``(n, n_classes)``."""
        if self.kind != "lightgbm_classifier":
            raise BundleError("predict_proba is only available for classifier bundles")
        if self.model is None:
            raise BundleError("bundle has no in-memory model; load it first")
        if not isinstance(self.model, GbmClassifierModel):
            raise BundleError("kind=lightgbm_classifier needs a GbmClassifierModel")
        matrix = self._matrix(X)
        return self.model.predict_proba(matrix)

    def _scaler_payload(self) -> dict[str, Any]:
        if isinstance(self.model, RidgeModel):
            return {
                "kind": "standardise+median-impute",
                "impute": list(self.model.impute),
                "mean": list(self.model.mean),
                "scale": list(self.model.scale),
            }
        return {"kind": "none", "note": "tree models do not need feature scaling"}

    def save(self, path: Path) -> Path:
        """Write the bundle directory; return its path."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        model_files_payload: list[dict[str, Any]] = []
        extra_payload: dict[str, Any] = {}
        if self.kind == "lightgbm":
            if not isinstance(self.model, GbmModel):
                raise BundleError("kind=lightgbm needs a GbmModel")
            model_file = LIGHTGBM_FILE
            self.model.save_native(path / model_file)
            model_names = [model_file]
        elif self.kind == "lightgbm_quantile":
            if not isinstance(self.model, QuantileGbmModel):
                raise BundleError("kind=lightgbm_quantile needs a QuantileGbmModel")
            levels = tuple(float(q) for q in (self.quantiles or self.model.quantiles or ()))
            model_levels = tuple(float(q) for q in (self.model.quantiles or ()))
            if not levels or levels != model_levels:
                raise BundleError("quantile bundle levels do not match the model")
            written = self.model.save_native(path)
            for level in levels:
                filename = written.get(level) or quantile_model_filename(level)
                model_files_payload.append({"level": level, "file": filename})
            model_file = model_files_payload[0]["file"]
            model_names = [entry["file"] for entry in model_files_payload]
            extra_payload.update(
                {
                    "quantiles": list(levels),
                    "model_files": model_files_payload,
                }
            )
        elif self.kind == "lightgbm_classifier":
            if not isinstance(self.model, GbmClassifierModel):
                raise BundleError("kind=lightgbm_classifier needs a GbmClassifierModel")
            model_file = CLASSIFIER_FILE
            self.model.save_native(path / model_file)
            model_names = [model_file]
            labels = tuple(self.class_labels or CLASS_LABELS)
            bins = tuple(float(edge) for edge in (self.bins or self.model.bins))
            temperature = float(self.model.temperature)
            extra_payload.update(
                {
                    "class_labels": list(labels),
                    "bins": list(bins),
                    "temperature": temperature,
                    "calibration": dict(self.model.calibration or {}),
                }
            )
        elif self.kind == "ridge":
            if not isinstance(self.model, RidgeModel):
                raise BundleError("kind=ridge needs a RidgeModel")
            model_file = RIDGE_FILE
            self.model.save(path / model_file)
            model_names = [model_file]
        else:
            raise BundleError(f"unknown model kind {self.kind!r}")

        scaler_path = path / SCALER_FILE
        scaler_path.write_text(
            json.dumps(self._scaler_payload(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        files = {name: _sha256(path / name) for name in (*model_names, SCALER_FILE)}
        payload = {
            "bundle_version": BUNDLE_VERSION,
            "kind": self.kind,
            "target": self.target,
            "feature_names": list(self.feature_names),
            "horizons": list(self.horizons),
            "site": self.site,
            "metadata": self.metadata,
            "bias": float(self.bias),
            "model_file": model_file,
            "scaler_file": SCALER_FILE,
            "sha256": files,
            **extra_payload,
        }
        (path / BUNDLE_FILE).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return path

    @classmethod
    def load(
        cls,
        path: Path,
        *,
        verify: bool = True,
        expected_site_id: str | None = None,
        expected_latitude: float | None = None,
        expected_longitude: float | None = None,
        site_tolerance: float = DEFAULT_SITE_TOLERANCE_DEG,
    ) -> TabularModelBundle:
        """Load a bundle, verify checksums/site and return it with an in-memory model."""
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
        if verify:
            for name, expected in payload.get("sha256", {}).items():
                candidate = path / name
                if not candidate.is_file():
                    raise BundleError(f"missing bundle file: {candidate}")
                if _sha256(candidate) != expected:
                    raise BundleError(f"SHA-256 mismatch for {candidate}")

        feature_names = tuple(payload["feature_names"])
        kind = payload["kind"]
        quantiles: tuple[float, ...] = ()
        class_labels: tuple[str, ...] = ()
        bins: tuple[float, ...] = ()
        temperature = float(payload.get("temperature", 1.0))
        if kind == "lightgbm":
            model_file = path / payload["model_file"]
            model: RidgeModel | GbmModel | QuantileGbmModel | GbmClassifierModel = (
                GbmModel.load_native(model_file, feature_names)
            )
        elif kind == "lightgbm_quantile":
            entries = payload.get("model_files") or []
            if not entries:
                raise BundleError("quantile bundle is missing model_files")
            files_map = {float(entry["level"]): path / str(entry["file"]) for entry in entries}
            quantiles = tuple(
                float(level) for level in (payload.get("quantiles") or files_map.keys())
            )
            if set(quantiles) != set(files_map):
                raise BundleError("quantile bundle levels do not match model_files")
            model = QuantileGbmModel.load_native(files_map, feature_names)
        elif kind == "lightgbm_classifier":
            model_file = path / payload["model_file"]
            class_labels = tuple(str(label) for label in (payload.get("class_labels") or ()))
            bins = tuple(float(edge) for edge in (payload.get("bins") or CLASS_BINS))
            model = GbmClassifierModel.load_native(
                model_file,
                feature_names,
                bins=bins,
                temperature=temperature,
                calibration=dict(payload.get("calibration") or {}),
            )
        elif kind == "ridge":
            model_file = path / payload["model_file"]
            model = RidgeModel.load(model_file)
            if model.feature_names != feature_names:
                raise BundleError("ridge feature order does not match bundle.json")
        else:
            raise BundleError(f"unknown model kind {kind!r}")

        return cls(
            kind=kind,
            target=str(payload["target"]),
            feature_names=feature_names,
            horizons=tuple(int(h) for h in payload["horizons"]),
            site=site,
            metadata=dict(payload.get("metadata") or {}),
            model=model,
            bias=float(payload.get("bias", 0.0)),
            quantiles=quantiles,
            class_labels=class_labels,
            bins=bins,
            temperature=temperature,
        )
