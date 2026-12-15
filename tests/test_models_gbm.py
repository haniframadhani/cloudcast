"""LightGBM wrapper logic and native save/load (TASKS.md T4.5-T4.6a)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cloudcast.models.gbm import GbmModel, _candidate_params


class FakeBooster:
    """Minimal stand-in that never builds a real LightGBM model."""

    best_iteration = 7

    def __init__(self, features: int) -> None:
        self.features = features
        self.saved = None

    def predict(self, matrix, num_iteration=None):
        return matrix[:, 0] * 200.0 - 50.0

    def feature_importance(self, importance_type="gain"):
        return np.arange(self.features, 0, -1, dtype=float)

    def save_model(self, path, num_iteration=None):
        self.saved = (path, num_iteration)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("fake model\n")


def test_predict_clips_and_checks_shape() -> None:
    model = GbmModel(booster=FakeBooster(2), feature_names=("a", "b"))
    prediction = model.predict(np.array([[1.0, 0.0], [0.0, 0.0], [2.0, 0.0]]))
    assert prediction.tolist() == [100.0, 0.0, 100.0]
    with pytest.raises(ValueError, match="expected 2 features"):
        model.predict(np.zeros((3, 3)))


def test_importance_uses_feature_order() -> None:
    model = GbmModel(booster=FakeBooster(3), feature_names=("a", "b", "c"))
    importance = model.importance("gain")
    assert list(importance["feature"]) == ["a", "b", "c"]
    assert importance["importance"].tolist() == [3.0, 2.0, 1.0]


def test_save_native_passes_best_iteration(tmp_path) -> None:
    booster = FakeBooster(2)
    model = GbmModel(booster=booster, feature_names=("a", "b"))
    path = model.save_native(tmp_path / "model.txt")
    assert path.is_file()
    assert booster.saved == (str(path), 7)


def test_candidate_params_are_deterministic_and_in_grid() -> None:
    grid = {"learning_rate": [0.03, 0.05], "num_leaves": [15, 31]}
    first = _candidate_params(grid, 4, seed=0)
    second = _candidate_params(grid, 4, seed=0)
    assert first == second
    assert len(first) == 4
    for candidate in first:
        assert candidate["learning_rate"] in grid["learning_rate"]
        assert candidate["num_leaves"] in grid["num_leaves"]


@pytest.mark.needs_run
def test_lightgbm_native_reload_gives_identical_predictions(tmp_path) -> None:
    """Real tiny fit; human/CI only (AGENTS.md rule 11)."""
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5)).astype(np.float32)
    y = np.clip(X[:, 0] * 20 + 40 + rng.normal(scale=2, size=200), 0, 100)
    from cloudcast.models.gbm import fit_lightgbm

    model = fit_lightgbm(
        X,
        y,
        [f"f{i}" for i in range(5)],
        params={"num_leaves": 7, "min_data_in_leaf": 5},
        num_boost_round=20,
        early_stopping_rounds=5,
        X_val=X[:50],
        y_val=y[:50],
        seed=0,
    )
    path = model.save_native(tmp_path / "lgbm.txt")
    reloaded = GbmModel.load_native(path, model.feature_names)
    np.testing.assert_array_equal(model.predict(X), reloaded.predict(X))
    assert isinstance(reloaded.importance(), pd.DataFrame)
