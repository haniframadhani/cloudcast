"""Ridge regression baseline with a portable JSON save format (TASKS.md T4.4).

The fit uses scikit-learn (optional ``ml`` extra). Inference only needs numpy:
the fitted coefficients, imputation values and standardisation stats are stored
as plain JSON, so a reloaded model reproduces predictions exactly and no pickle
is involved (AGENTS.md rule 10).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cloudcast.models.dependencies import MissingDependencyError


def _sklearn_ridge(alpha: float):
    try:
        from sklearn.linear_model import Ridge
    except ImportError as exc:  # pragma: no cover - depends on the optional extra
        raise MissingDependencyError(
            'scikit-learn is required to fit Ridge; install it with `pip install -e ".[ml]"`'
        ) from exc
    return Ridge(alpha=alpha)


@dataclass(frozen=True)
class RidgeModel:
    """Fitted standardised Ridge model, loadable without scikit-learn."""

    feature_names: tuple[str, ...]
    impute: tuple[float, ...]
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    coef: tuple[float, ...]
    intercept: float
    alpha: float

    def predict(self, X: Any) -> np.ndarray:
        """Predict cloud cover in percent; NaNs are imputed, output is clipped."""
        matrix = np.asarray(X, dtype=float)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        if matrix.shape[1] != len(self.feature_names):
            raise ValueError(f"expected {len(self.feature_names)} features, got {matrix.shape[1]}")
        impute = np.asarray(self.impute, dtype=float)
        matrix = np.where(np.isfinite(matrix), matrix, impute)
        mean = np.asarray(self.mean, dtype=float)
        scale = np.asarray(self.scale, dtype=float)
        coef = np.asarray(self.coef, dtype=float)
        prediction = ((matrix - mean) / scale) @ coef + self.intercept
        return np.clip(prediction, 0.0, 100.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "ridge",
            "feature_names": list(self.feature_names),
            "impute": list(self.impute),
            "mean": list(self.mean),
            "scale": list(self.scale),
            "coef": list(self.coef),
            "intercept": float(self.intercept),
            "alpha": float(self.alpha),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RidgeModel:
        if data.get("kind") != "ridge":
            raise ValueError("not a ridge model dict")
        return cls(
            feature_names=tuple(data["feature_names"]),
            impute=tuple(float(value) for value in data["impute"]),
            mean=tuple(float(value) for value in data["mean"]),
            scale=tuple(float(value) for value in data["scale"]),
            coef=tuple(float(value) for value in data["coef"]),
            intercept=float(data["intercept"]),
            alpha=float(data.get("alpha", 0.0)),
        )

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return path

    @classmethod
    def load(cls, path: Path) -> RidgeModel:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def fit_ridge(
    X: Any,
    y: Any,
    feature_names: list[str] | tuple[str, ...],
    *,
    alpha: float = 10.0,
) -> RidgeModel:
    """Fit a median-imputed, standardised Ridge model on ``(X, y)``.

    ``X`` is a DataFrame/array with one column per feature name, ``y`` the cloud
    cover in percent. Rows with a missing label must be removed by the caller.
    """
    if alpha < 0:
        raise ValueError(f"alpha must be >= 0, got {alpha}")
    matrix = np.asarray(X, dtype=float)
    target = np.asarray(y, dtype=float).reshape(-1)
    if matrix.ndim != 2 or matrix.shape[0] != target.shape[0]:
        raise ValueError("X and y must be aligned 2-D / 1-D arrays")
    if not np.all(np.isfinite(target)):
        raise ValueError("y contains non-finite values; filter missing labels first")
    if len(feature_names) != matrix.shape[1]:
        raise ValueError("feature_names does not match the number of columns")

    finite = np.isfinite(matrix)
    impute = np.zeros(matrix.shape[1], dtype=float)
    for column in range(matrix.shape[1]):
        values = matrix[finite[:, column], column]
        if values.size:
            impute[column] = float(np.median(values))
    filled = np.where(finite, matrix, impute)

    mean = filled.mean(axis=0)
    scale = filled.std(axis=0)
    scale[scale == 0.0] = 1.0
    standardised = (filled - mean) / scale

    estimator = _sklearn_ridge(alpha).fit(standardised, target)
    return RidgeModel(
        feature_names=tuple(str(name) for name in feature_names),
        impute=tuple(float(value) for value in impute),
        mean=tuple(float(value) for value in mean),
        scale=tuple(float(value) for value in scale),
        coef=tuple(float(value) for value in np.ravel(estimator.coef_)),
        intercept=float(np.ravel(estimator.intercept_)[0]),
        alpha=float(alpha),
    )
