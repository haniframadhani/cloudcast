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

from cloudcast.models.gbm import GbmModel
from cloudcast.models.linear import RidgeModel

BUNDLE_VERSION = 1
BUNDLE_FILE = "bundle.json"
SCALER_FILE = "scaler.json"
LIGHTGBM_FILE = "lgbm_model.txt"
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
    model: RidgeModel | GbmModel | None = None
    # Mean validation bias (forecast - actual) subtracted at predict time when
    # the run enabled calibration; 0.0 means raw model output.
    bias: float = 0.0

    def predict(self, X: Any) -> np.ndarray:
        if self.model is None:
            raise BundleError("bundle has no in-memory model; load it first")
        if isinstance(X, pd.DataFrame):
            if tuple(X.columns) != self.feature_names:
                raise BundleError(
                    "feature order mismatch: use the exact feature_names stored in the bundle"
                )
            matrix = X.to_numpy()
        else:
            matrix = np.asarray(X)
            if matrix.ndim == 2 and matrix.shape[1] != len(self.feature_names):
                raise BundleError(
                    f"expected {len(self.feature_names)} features, got {matrix.shape[1]}"
                )
        raw = np.asarray(self.model.predict(matrix), dtype=float)
        return np.clip(raw - float(self.bias), 0.0, 100.0)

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
        if self.kind == "lightgbm":
            if not isinstance(self.model, GbmModel):
                raise BundleError("kind=lightgbm needs a GbmModel")
            model_file = LIGHTGBM_FILE
            self.model.save_native(path / model_file)
        elif self.kind == "ridge":
            if not isinstance(self.model, RidgeModel):
                raise BundleError("kind=ridge needs a RidgeModel")
            model_file = RIDGE_FILE
            self.model.save(path / model_file)
        else:
            raise BundleError(f"unknown model kind {self.kind!r}")

        scaler_path = path / SCALER_FILE
        scaler_path.write_text(
            json.dumps(self._scaler_payload(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        files = {name: _sha256(path / name) for name in (model_file, SCALER_FILE)}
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
        }
        (path / BUNDLE_FILE).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return path

    @classmethod
    def load(cls, path: Path, *, verify: bool = True) -> TabularModelBundle:
        """Load a bundle, verify checksums and return it with an in-memory model."""
        path = Path(path)
        bundle_path = path / BUNDLE_FILE
        if not bundle_path.is_file():
            raise BundleError(f"bundle not found: {bundle_path}")
        payload = json.loads(bundle_path.read_text(encoding="utf-8"))
        if payload.get("bundle_version") != BUNDLE_VERSION:
            raise BundleError(f"unsupported bundle_version {payload.get('bundle_version')!r}")
        if verify:
            for name, expected in payload.get("sha256", {}).items():
                candidate = path / name
                if not candidate.is_file():
                    raise BundleError(f"missing bundle file: {candidate}")
                if _sha256(candidate) != expected:
                    raise BundleError(f"SHA-256 mismatch for {candidate}")

        feature_names = tuple(payload["feature_names"])
        kind = payload["kind"]
        model_file = path / payload["model_file"]
        if kind == "lightgbm":
            model: RidgeModel | GbmModel = GbmModel.load_native(model_file, feature_names)
        elif kind == "ridge":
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
            site=dict(payload.get("site") or {}),
            metadata=dict(payload.get("metadata") or {}),
            model=model,
            bias=float(payload.get("bias", 0.0)),
        )
