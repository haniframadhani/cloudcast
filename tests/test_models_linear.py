"""Ridge baseline and its portable save format (TASKS.md T4.4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cloudcast.models.dependencies import MissingDependencyError
from cloudcast.models.linear import RidgeModel, fit_ridge


def _model() -> RidgeModel:
    return RidgeModel(
        feature_names=("a", "b"),
        impute=(0.0, 0.0),
        mean=(0.0, 0.0),
        scale=(1.0, 1.0),
        coef=(1.0, 2.0),
        intercept=3.0,
        alpha=1.0,
    )


def test_predict_is_linear_and_clipped() -> None:
    model = _model()
    X = np.array([[1.0, 1.0], [100.0, 100.0], [np.nan, 1.0]], dtype=float)
    prediction = model.predict(X)
    assert prediction[0] == pytest.approx(6.0)
    assert prediction[1] == pytest.approx(100.0)  # 303 clipped
    assert prediction[2] == pytest.approx(5.0)  # NaN imputed to 0
    assert ((prediction >= 0) & (prediction <= 100)).all()


def test_predict_accepts_dataframe_in_feature_order() -> None:
    model = _model()
    frame = pd.DataFrame({"a": [1.0], "b": [2.0]})
    assert model.predict(frame)[0] == pytest.approx(8.0)


def test_predict_rejects_wrong_feature_count() -> None:
    with pytest.raises(ValueError, match="expected 2 features"):
        _model().predict(np.zeros((4, 3)))


def test_save_load_reproduces_predictions(tmp_path) -> None:
    model = _model()
    path = tmp_path / "ridge.json"
    model.save(path)
    loaded = RidgeModel.load(path)
    X = np.array([[1.0, 2.0], [3.0, np.nan], [10.0, 20.0]])
    np.testing.assert_array_equal(model.predict(X), loaded.predict(X))
    assert loaded.feature_names == model.feature_names


def test_fit_ridge_rejects_non_finite_labels() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        fit_ridge(np.zeros((4, 2)), [0.0, 1.0, np.nan, 3.0], ["a", "b"])


def test_fit_ridge_reports_missing_sklearn(monkeypatch) -> None:
    def _missing(alpha: float):
        raise MissingDependencyError("missing")

    monkeypatch.setattr("cloudcast.models.linear._sklearn_ridge", _missing)
    with pytest.raises(MissingDependencyError):
        fit_ridge(np.zeros((4, 2)), [0.0, 1.0, 2.0, 3.0], ["a", "b"])


@pytest.mark.needs_run
def test_fit_ridge_end_to_end() -> None:
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    y = np.clip(X[:, 0] * 10 + 5, 0, 100)
    model = fit_ridge(X, y, ["a", "b", "c", "d"], alpha=1.0)
    prediction = model.predict(X)
    assert prediction.shape == y.shape
    assert np.all(np.isfinite(prediction))
