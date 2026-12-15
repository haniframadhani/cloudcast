"""LightGBM direct multi-horizon models (TASKS.md T4.5-T4.6).

LightGBM is optional (``ml`` extra) and imported lazily. Validation is used only
for early stopping and the hyper-parameter search; the test split is evaluated
once at the end. The native ``.txt`` model file is the portable inference format
(no pickle, AGENTS.md rule 10).
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cloudcast.models.dependencies import MissingDependencyError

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
