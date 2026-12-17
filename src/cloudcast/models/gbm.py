"""LightGBM direct multi-horizon models (TASKS.md T4.5-T4.6).

LightGBM is optional (``ml`` extra) and imported lazily. Validation is used only
for early stopping and the hyper-parameter search; the test split is evaluated
once at the end. The native ``.txt`` model file is the portable inference format
(no pickle, AGENTS.md rule 10).
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cloudcast.models.dependencies import MissingDependencyError
from cloudcast.utils.calibration import apply_temperature, fit_temperature
from cloudcast.utils.metrics import (
    CLASS_BINS,
    cloud_class_index,
    expected_value_from_probabilities,
    level_key,
)

DEFAULT_PARAMS: dict[str, Any] = {
    "objective": "regression_l1",
    "metric": "l1",
    "verbosity": -1,
    "deterministic": True,
    "force_col_wise": True,
}


def _lgb():
    try:
        import lightgbm as lgb
    except ImportError as exc:  # pragma: no cover - depends on the optional extra
        raise MissingDependencyError(
            'lightgbm is required for the GBM models; install it with `pip install -e ".[ml]"`'
        ) from exc
    return lgb


@dataclass
class GbmModel:
    """A fitted LightGBM booster plus the exact feature order it was trained on."""

    booster: Any
    feature_names: tuple[str, ...]

    def predict(self, X: Any) -> np.ndarray:
        """Predict cloud cover in percent; output is clipped to [0, 100]."""
        matrix = np.asarray(X, dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        if matrix.shape[1] != len(self.feature_names):
            raise ValueError(f"expected {len(self.feature_names)} features, got {matrix.shape[1]}")
        best = int(getattr(self.booster, "best_iteration", 0) or 0)
        prediction = self.booster.predict(matrix, num_iteration=best or None)
        return np.clip(np.asarray(prediction, dtype=float), 0.0, 100.0)

    @property
    def best_iteration(self) -> int:
        return int(getattr(self.booster, "best_iteration", 0) or 0)

    def save_native(self, path: Path) -> Path:
        """Write the native LightGBM text model (portable, no pickle)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(path), num_iteration=self.best_iteration or None)
        return path

    @classmethod
    def load_native(cls, path: Path, feature_names: Iterable[str]) -> GbmModel:
        """Load a native LightGBM model file and bind the expected feature order."""
        lgb = _lgb()
        booster = lgb.Booster(model_file=str(Path(path)))
        return cls(booster=booster, feature_names=tuple(str(name) for name in feature_names))

    def importance(self, importance_type: str = "gain") -> pd.DataFrame:
        """Feature importance (``gain`` or ``split``) sorted descending."""
        if importance_type not in ("gain", "split"):
            raise ValueError("importance_type must be 'gain' or 'split'")
        values = self.booster.feature_importance(importance_type=importance_type)
        frame = pd.DataFrame(
            {"feature": list(self.feature_names), "importance": np.asarray(values, dtype=float)}
        )
        return frame.sort_values("importance", ascending=False, ignore_index=True)


def fit_lightgbm(
    X: Any,
    y: Any,
    feature_names: Sequence[str],
    *,
    params: dict[str, Any] | None = None,
    num_boost_round: int = 1000,
    early_stopping_rounds: int = 100,
    X_val: Any | None = None,
    y_val: Any | None = None,
    seed: int = 0,
) -> GbmModel:
    """Fit one LightGBM model; early stopping uses ``(X_val, y_val)`` when given."""
    if num_boost_round < 1 or early_stopping_rounds < 1:
        raise ValueError("num_boost_round and early_stopping_rounds must be >= 1")
    lgb = _lgb()
    names = [str(name) for name in feature_names]
    train_data = lgb.Dataset(
        np.asarray(X, dtype=np.float32),
        label=np.asarray(y, dtype=np.float32),
        feature_name=names,
        free_raw_data=True,
    )
    valid_sets = []
    if X_val is not None and y_val is not None:
        valid_sets = [
            lgb.Dataset(
                np.asarray(X_val, dtype=np.float32),
                label=np.asarray(y_val, dtype=np.float32),
                reference=train_data,
                free_raw_data=True,
            )
        ]

    merged = {**DEFAULT_PARAMS, **dict(params or {}), "seed": int(seed), "verbosity": -1}
    callbacks = [lgb.log_evaluation(period=0)]
    if valid_sets:
        callbacks.append(lgb.early_stopping(int(early_stopping_rounds), verbose=False))
    booster = lgb.train(
        merged,
        train_data,
        num_boost_round=int(num_boost_round),
        valid_sets=valid_sets,
        callbacks=callbacks,
    )
    return GbmModel(booster=booster, feature_names=tuple(names))


def _validate_feature_matrix(X: Any, feature_names: Sequence[str]) -> np.ndarray:
    matrix = np.asarray(X, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.shape[1] != len(feature_names):
        raise ValueError(f"expected {len(feature_names)} features, got {matrix.shape[1]}")
    return matrix


def quantile_model_filename(level: float) -> str:
    """Portable native filename for one quantile level (e.g. ``lgbm_q_0.1.txt``)."""
    return f"lgbm_q_{float(level):g}.txt"


@dataclass
class QuantileGbmModel:
    """One LightGBM quantile booster per requested level (TASKS.md T6.1)."""

    boosters: dict[float, Any]
    feature_names: tuple[str, ...]
    quantiles: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not self.boosters:
            raise ValueError("at least one quantile booster is required")
        levels = (
            tuple(sorted(float(level) for level in self.boosters))
            if self.quantiles is None
            else tuple(float(level) for level in self.quantiles)
        )
        if not levels:
            raise ValueError("quantiles must be non-empty")
        if any(level <= 0.0 or level >= 1.0 for level in levels):
            raise ValueError("quantile levels must lie strictly inside (0, 1)")
        if any(right <= left for left, right in zip(levels, levels[1:], strict=False)):
            raise ValueError("quantile levels must be strictly increasing")
        normalized: dict[float, Any] = {}
        for level in levels:
            match = next(
                (key for key in self.boosters if abs(float(key) - level) <= 1e-12),
                None,
            )
            if match is None:
                raise ValueError(f"missing booster for quantile {level:g}")
            normalized[level] = self.boosters[match]
        if not any(abs(level - 0.5) <= 1e-9 for level in levels):
            raise ValueError("quantiles must include 0.5 for the point forecast")
        self.quantiles = levels
        self.boosters = normalized

    def predict_quantiles(self, X: Any) -> np.ndarray:
        """Return sorted, clipped quantiles with shape ``(n, len(quantiles))``."""
        matrix = _validate_feature_matrix(X, self.feature_names)
        columns = []
        for level in self.quantiles or ():
            booster = self.boosters[level]
            best = int(getattr(booster, "best_iteration", 0) or 0)
            raw = booster.predict(matrix, num_iteration=best or None)
            columns.append(np.asarray(raw, dtype=float))
        stacked = np.column_stack(columns)
        stacked = np.sort(stacked, axis=1)
        return np.clip(stacked, 0.0, 100.0)

    def predict(self, X: Any) -> np.ndarray:
        """Median forecast in percent (the ``q=0.5`` quantile)."""
        levels = self.quantiles or ()
        median_index = next(index for index, level in enumerate(levels) if abs(level - 0.5) <= 1e-9)
        return self.predict_quantiles(X)[:, median_index]

    @property
    def best_iterations(self) -> dict[str, int]:
        return {
            level_key(level): int(getattr(self.boosters[level], "best_iteration", 0) or 0)
            for level in self.quantiles or ()
        }

    @property
    def best_iteration(self) -> int:
        return max(self.best_iterations.values(), default=0)

    def save_native(self, directory: Path) -> dict[float, str]:
        """Write one native text model per quantile into ``directory``."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        files: dict[float, str] = {}
        for level in self.quantiles or ():
            filename = quantile_model_filename(level)
            booster = self.boosters[level]
            best = int(getattr(booster, "best_iteration", 0) or 0)
            booster.save_model(str(directory / filename), num_iteration=best or None)
            files[level] = filename
        return files

    @classmethod
    def load_native(
        cls,
        files: dict[float, Path],
        feature_names: Iterable[str],
    ) -> QuantileGbmModel:
        """Load one native LightGBM model file per quantile level."""
        lgb = _lgb()
        names = tuple(str(name) for name in feature_names)
        boosters = {
            float(level): lgb.Booster(model_file=str(Path(path))) for level, path in files.items()
        }
        return cls(boosters=boosters, feature_names=names)

    def importance(self, importance_type: str = "gain") -> pd.DataFrame:
        """Mean feature importance across quantile boosters, sorted descending."""
        if importance_type not in ("gain", "split"):
            raise ValueError("importance_type must be 'gain' or 'split'")
        values = np.mean(
            [
                np.asarray(
                    self.boosters[level].feature_importance(importance_type=importance_type),
                    dtype=float,
                )
                for level in self.quantiles or ()
            ],
            axis=0,
        )
        frame = pd.DataFrame({"feature": list(self.feature_names), "importance": values})
        return frame.sort_values("importance", ascending=False, ignore_index=True)


def fit_quantile_lightgbm(
    X: Any,
    y: Any,
    feature_names: Sequence[str],
    *,
    quantiles: Sequence[float],
    params: dict[str, Any] | None = None,
    num_boost_round: int = 1000,
    early_stopping_rounds: int = 100,
    X_val: Any | None = None,
    y_val: Any | None = None,
    seed: int = 0,
) -> QuantileGbmModel:
    """Fit one LightGBM quantile booster per level (pinball objective)."""
    if num_boost_round < 1 or early_stopping_rounds < 1:
        raise ValueError("num_boost_round and early_stopping_rounds must be >= 1")
    levels = tuple(float(level) for level in quantiles)
    if not levels:
        raise ValueError("quantiles must be non-empty")
    if any(level <= 0.0 or level >= 1.0 for level in levels):
        raise ValueError("quantile levels must lie strictly inside (0, 1)")
    if any(right <= left for left, right in zip(levels, levels[1:], strict=False)):
        raise ValueError("quantile levels must be strictly increasing")
    if not any(abs(level - 0.5) <= 1e-9 for level in levels):
        raise ValueError("quantiles must include 0.5 for the point forecast")
    lgb = _lgb()
    names = [str(name) for name in feature_names]
    X_train = np.asarray(X, dtype=np.float32)
    y_train = np.asarray(y, dtype=np.float32)
    boosters: dict[float, Any] = {}
    for level in levels:
        train_data = lgb.Dataset(
            X_train,
            label=y_train,
            feature_name=names,
            free_raw_data=True,
        )
        valid_sets = []
        if X_val is not None and y_val is not None:
            valid_sets = [
                lgb.Dataset(
                    np.asarray(X_val, dtype=np.float32),
                    label=np.asarray(y_val, dtype=np.float32),
                    reference=train_data,
                    free_raw_data=True,
                )
            ]
        merged = {
            **DEFAULT_PARAMS,
            **dict(params or {}),
            "objective": "quantile",
            "alpha": float(level),
            "metric": "quantile",
            "seed": int(seed),
            "verbosity": -1,
        }
        callbacks = [lgb.log_evaluation(period=0)]
        if valid_sets:
            callbacks.append(lgb.early_stopping(int(early_stopping_rounds), verbose=False))
        boosters[level] = lgb.train(
            merged,
            train_data,
            num_boost_round=int(num_boost_round),
            valid_sets=valid_sets,
            callbacks=callbacks,
        )
    return QuantileGbmModel(boosters=boosters, feature_names=tuple(names), quantiles=levels)


@dataclass
class GbmClassifierModel:
    """Multiclass LightGBM classifier over cloud-cover bins (TASKS.md T6.2)."""

    booster: Any
    feature_names: tuple[str, ...]
    bins: tuple[float, ...] = CLASS_BINS
    temperature: float = 1.0
    calibration: dict[str, Any] = field(default_factory=dict)

    @property
    def n_classes(self) -> int:
        return len(self.bins) - 1

    @property
    def best_iteration(self) -> int:
        return int(getattr(self.booster, "best_iteration", 0) or 0)

    def predict_proba(self, X: Any) -> np.ndarray:
        """Calibrated class probabilities with shape ``(n, n_classes)``."""
        matrix = _validate_feature_matrix(X, self.feature_names)
        best = self.best_iteration
        raw = np.asarray(
            self.booster.predict(matrix, num_iteration=best or None),
            dtype=float,
        )
        if raw.ndim == 1:
            raw = raw.reshape(-1, self.n_classes)
        if raw.shape != (len(matrix), self.n_classes):
            raise ValueError(
                f"expected probabilities of shape ({len(matrix)}, {self.n_classes}), "
                f"got {raw.shape}"
            )
        return apply_temperature(raw, float(self.temperature))

    def predict(self, X: Any) -> np.ndarray:
        """Expected cloud cover (%) from the calibrated class probabilities."""
        return expected_value_from_probabilities(self.predict_proba(X), self.bins)

    def save_native(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(path), num_iteration=self.best_iteration or None)
        return path

    @classmethod
    def load_native(
        cls,
        path: Path,
        feature_names: Iterable[str],
        *,
        bins: Sequence[float] = CLASS_BINS,
        temperature: float = 1.0,
        calibration: dict[str, Any] | None = None,
    ) -> GbmClassifierModel:
        lgb = _lgb()
        booster = lgb.Booster(model_file=str(Path(path)))
        return cls(
            booster=booster,
            feature_names=tuple(str(name) for name in feature_names),
            bins=tuple(float(edge) for edge in bins),
            temperature=float(temperature),
            calibration=dict(calibration or {}),
        )

    def importance(self, importance_type: str = "gain") -> pd.DataFrame:
        if importance_type not in ("gain", "split"):
            raise ValueError("importance_type must be 'gain' or 'split'")
        values = self.booster.feature_importance(importance_type=importance_type)
        if np.asarray(values).ndim == 2:
            values = np.asarray(values, dtype=float).sum(axis=1)
        frame = pd.DataFrame(
            {"feature": list(self.feature_names), "importance": np.asarray(values, dtype=float)}
        )
        return frame.sort_values("importance", ascending=False, ignore_index=True)


def fit_lightgbm_classifier(
    X: Any,
    y: Any,
    feature_names: Sequence[str],
    *,
    bins: Sequence[float] = CLASS_BINS,
    calibration: str = "none",
    params: dict[str, Any] | None = None,
    num_boost_round: int = 1000,
    early_stopping_rounds: int = 100,
    X_val: Any | None = None,
    y_val: Any | None = None,
    seed: int = 0,
) -> GbmClassifierModel:
    """Fit a multiclass LightGBM over cloud-cover bins.

    ``calibration="temperature"`` fits one temperature on validation
    probabilities only; test data is never seen here.
    """
    if num_boost_round < 1 or early_stopping_rounds < 1:
        raise ValueError("num_boost_round and early_stopping_rounds must be >= 1")
    if calibration not in ("none", "temperature"):
        raise ValueError("calibration must be 'none' or 'temperature'")
    edges = tuple(float(edge) for edge in bins)
    if len(edges) < 3:
        raise ValueError("bins must define at least two classes")
    n_classes = len(edges) - 1
    lgb = _lgb()
    names = [str(name) for name in feature_names]
    X_all = np.asarray(X, dtype=np.float32)
    y_all = np.asarray(y, dtype=float)
    labels = cloud_class_index(y_all, edges)
    valid = np.isfinite(y_all) & (labels >= 0)
    if not valid.any():
        raise ValueError("no valid class labels in training data")
    train_data = lgb.Dataset(
        X_all[valid],
        label=labels[valid],
        feature_name=names,
        free_raw_data=True,
    )
    valid_sets = []
    X_val_matrix = np.asarray(X_val, dtype=np.float32) if X_val is not None else None
    y_val_array = np.asarray(y_val, dtype=float) if y_val is not None else None
    val_valid = None
    val_labels = None
    if X_val_matrix is not None and y_val_array is not None:
        val_valid = np.isfinite(y_val_array) & (cloud_class_index(y_val_array, edges) >= 0)
        val_labels = cloud_class_index(y_val_array, edges)
        if val_valid.any():
            valid_sets = [
                lgb.Dataset(
                    X_val_matrix[val_valid],
                    label=val_labels[val_valid],
                    reference=train_data,
                    free_raw_data=True,
                )
            ]
    merged = {
        **DEFAULT_PARAMS,
        **dict(params or {}),
        "objective": "multiclass",
        "num_class": int(n_classes),
        "metric": "multi_logloss",
        "seed": int(seed),
        "verbosity": -1,
    }
    callbacks = [lgb.log_evaluation(period=0)]
    if valid_sets:
        callbacks.append(lgb.early_stopping(int(early_stopping_rounds), verbose=False))
    booster = lgb.train(
        merged,
        train_data,
        num_boost_round=int(num_boost_round),
        valid_sets=valid_sets,
        callbacks=callbacks,
    )
    model = GbmClassifierModel(
        booster=booster,
        feature_names=tuple(names),
        bins=edges,
        temperature=1.0,
        calibration={"temperature": 1.0},
    )
    if calibration == "temperature":
        if X_val_matrix is None or val_labels is None or val_valid is None or not val_valid.any():
            raise ValueError("temperature calibration requires validation rows")
        raw_probs = model.predict_proba(X_val_matrix[val_valid])
        fitted = fit_temperature(raw_probs, val_labels[val_valid])
        model.temperature = float(fitted["temperature"])
        model.calibration = {
            "temperature": float(fitted["temperature"]),
            "log_loss_before": float(fitted["log_loss_before"]),
            "log_loss_after": float(fitted["log_loss_after"]),
            "calibration": "temperature",
        }
    return model


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    finite = np.isfinite(y_true) & np.isfinite(y_pred)
    if not finite.any():
        return float("nan")
    return float(np.mean(np.abs(y_true[finite] - y_pred[finite])))


def _candidate_params(grid: dict[str, list[Any]], n_trials: int, seed: int) -> list[dict[str, Any]]:
    keys = sorted(grid)
    combos = list(itertools.product(*(grid[key] for key in keys)))
    rng = np.random.default_rng(seed)
    count = min(int(n_trials), len(combos))
    indices = rng.choice(len(combos), size=count, replace=False)
    return [
        {key: combos[int(index)][position] for position, key in enumerate(keys)}
        for index in indices
    ]


def search_lightgbm(
    train_sets: Sequence[tuple[Any, Any]],
    val_sets: Sequence[tuple[Any, Any]],
    feature_names: Sequence[str],
    *,
    base_params: dict[str, Any] | None,
    grid: dict[str, list[Any]],
    n_trials: int = 8,
    num_boost_round: int = 1000,
    early_stopping_rounds: int = 100,
    seed: int = 0,
) -> tuple[dict[str, Any], float, list[dict[str, Any]]]:
    """Random search on validation data only.

    ``train_sets``/``val_sets`` are aligned lists of ``(X, y)`` pairs, typically
    a few representative horizons. Returns the best parameter dict, its mean
    validation MAE and the full trial log.
    """
    if not train_sets or len(train_sets) != len(val_sets):
        raise ValueError("train_sets and val_sets must be aligned non-empty lists")
    candidates = _candidate_params(grid, n_trials, seed)
    trials: list[dict[str, Any]] = []
    best_params: dict[str, Any] = {}
    best_score = float("inf")
    for trial_index, candidate in enumerate(candidates):
        params = {**dict(base_params or {}), **candidate}
        scores = []
        for (X_train, y_train), (X_val, y_val) in zip(train_sets, val_sets, strict=True):
            model = fit_lightgbm(
                X_train,
                y_train,
                feature_names,
                params=params,
                num_boost_round=num_boost_round,
                early_stopping_rounds=early_stopping_rounds,
                X_val=X_val,
                y_val=y_val,
                seed=seed + trial_index,
            )
            scores.append(_mae(np.asarray(y_val, dtype=float), model.predict(X_val)))
        score = float(np.nanmean(scores))
        trials.append({"trial": trial_index, "params": params, "val_mae": score})
        if score < best_score:
            best_score = score
            best_params = params
    return best_params, best_score, trials


def shap_importance(
    model: GbmModel,
    X: Any,
    *,
    max_rows: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Mean absolute SHAP value per feature (optional ``shap`` dependency).

    Uses a deterministic subsample of at most ``max_rows`` rows to keep the
    explanation cheap on CPU. TreeSHAP never builds a model.
    """
    try:
        import shap
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise MissingDependencyError(
            'shap is required for SHAP explanations; install it with `pip install -e ".[explain]"`'
        ) from exc
    matrix = np.asarray(X, dtype=np.float32)
    if len(matrix) > max_rows:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(len(matrix), size=max_rows, replace=False)
        matrix = matrix[np.sort(chosen)]
    explainer = shap.TreeExplainer(model.booster)
    values = np.asarray(explainer.shap_values(matrix))
    return pd.DataFrame(
        {"feature": list(model.feature_names), "mean_abs_shap": np.abs(values).mean(axis=0)}
    ).sort_values("mean_abs_shap", ascending=False, ignore_index=True)
