"""Quantile/classifier GBM wrappers and bundles without fitting (T6.1/T6.2)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cloudcast.models.gbm import (
    GbmClassifierModel,
    QuantileGbmModel,
    fit_lightgbm_classifier,
    fit_quantile_lightgbm,
    quantile_model_filename,
)
from cloudcast.models.tabular_bundle import BUNDLE_FILE, BundleError, TabularModelBundle
from cloudcast.utils.metrics import CLASS_BINS, CLASS_LABELS


class FakeQuantileBooster:
    best_iteration = 3

    def __init__(self, value: float, features: int = 2) -> None:
        self.value = value
        self.features = features
        self.saved = None

    def predict(self, matrix, num_iteration=None):
        return np.full(len(matrix), self.value)

    def feature_importance(self, importance_type="gain"):
        return np.arange(self.features, 0, -1, dtype=float)

    def save_model(self, path, num_iteration=None):
        self.saved = (path, num_iteration)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(f"fake quantile {self.value}\n", encoding="utf-8")


class FakeClassifierBooster:
    best_iteration = 4

    def __init__(self, probs, features: int = 2) -> None:
        self.probs = np.asarray(probs, dtype=float)
        self.features = features
        self.saved = None

    def predict(self, matrix, num_iteration=None):
        return np.tile(self.probs, (len(matrix), 1))

    def feature_importance(self, importance_type="gain"):
        return np.arange(self.features, 0, -1, dtype=float)

    def save_model(self, path, num_iteration=None):
        self.saved = (path, num_iteration)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text("fake classifier\n", encoding="utf-8")


def _quantile_model() -> QuantileGbmModel:
    return QuantileGbmModel(
        boosters={
            0.1: FakeQuantileBooster(70.0),
            0.5: FakeQuantileBooster(50.0),
            0.9: FakeQuantileBooster(-10.0),
        },
        feature_names=("a", "b"),
        quantiles=(0.1, 0.5, 0.9),
    )


def test_quantile_model_sorts_clips_and_uses_median() -> None:
    model = _quantile_model()
    quantiles = model.predict_quantiles(np.array([[1.0, 2.0], [3.0, 4.0]]))
    np.testing.assert_array_equal(quantiles, np.array([[0.0, 50.0, 70.0], [0.0, 50.0, 70.0]]))
    np.testing.assert_array_equal(model.predict(np.array([[1.0, 2.0]])), np.array([50.0]))
    assert model.best_iteration == 3
    assert model.best_iterations == {"0.1": 3, "0.5": 3, "0.9": 3}
    importance = model.importance("gain")
    assert list(importance["feature"]) == ["a", "b"]
    assert importance["importance"].tolist() == [2.0, 1.0]
    with pytest.raises(ValueError, match="expected 2 features"):
        model.predict(np.zeros((1, 3)))


def test_quantile_model_validates_levels_and_native_files(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="include 0.5"):
        QuantileGbmModel(
            boosters={0.1: FakeQuantileBooster(1.0), 0.9: FakeQuantileBooster(2.0)},
            feature_names=("a", "b"),
        )
    model = _quantile_model()
    written = model.save_native(tmp_path / "models")
    assert written == {
        0.1: quantile_model_filename(0.1),
        0.5: quantile_model_filename(0.5),
        0.9: quantile_model_filename(0.9),
    }
    assert all((tmp_path / "models" / name).is_file() for name in written.values())
    with pytest.raises(ValueError, match="strictly increasing"):
        fit_quantile_lightgbm(
            np.zeros((2, 2)),
            np.zeros(2),
            ["a", "b"],
            quantiles=(0.9, 0.5, 0.1),
        )
    with pytest.raises(ValueError, match="include 0.5"):
        fit_quantile_lightgbm(np.zeros((2, 2)), np.zeros(2), ["a", "b"], quantiles=(0.1, 0.9))


def _classifier_model(temperature: float = 1.0) -> GbmClassifierModel:
    probs = np.array([0.1, 0.2, 0.3, 0.4])
    return GbmClassifierModel(
        booster=FakeClassifierBooster(probs),
        feature_names=("a", "b"),
        bins=CLASS_BINS,
        temperature=temperature,
        calibration={"temperature": temperature},
    )


def test_classifier_model_probabilities_expected_value_and_temperature() -> None:
    model = _classifier_model()
    probs = model.predict_proba(np.zeros((3, 2)))
    assert probs.shape == (3, 4)
    np.testing.assert_allclose(probs, np.tile([0.1, 0.2, 0.3, 0.4], (3, 1)))
    expected = 0.1 * 12.5 + 0.2 * 37.5 + 0.3 * 68.75 + 0.4 * 93.75
    np.testing.assert_allclose(model.predict(np.zeros((3, 2))), np.full(3, expected))
    heated = _classifier_model(2.0)
    heated_probs = heated.predict_proba(np.zeros((1, 2)))
    np.testing.assert_allclose(heated_probs.sum(axis=1), 1.0)
    assert heated_probs[0, 3] < probs[0, 3]
    with pytest.raises(ValueError, match="calibration"):
        fit_lightgbm_classifier(
            np.zeros((2, 2)),
            np.zeros(2),
            ["a", "b"],
            calibration="isotonic",
        )


def _fake_quantile_load(monkeypatch) -> None:
    def load_native(cls, files, feature_names):
        del cls
        values = {0.1: 70.0, 0.5: 50.0, 0.9: -10.0}
        return QuantileGbmModel(
            boosters={level: FakeQuantileBooster(values[level]) for level in files},
            feature_names=tuple(feature_names),
            quantiles=tuple(sorted(files)),
        )

    monkeypatch.setattr(QuantileGbmModel, "load_native", classmethod(load_native))


def _fake_classifier_load(monkeypatch, probs) -> None:
    def load_native(
        cls, path, feature_names, *, bins=CLASS_BINS, temperature=1.0, calibration=None
    ):
        del cls, path
        return GbmClassifierModel(
            booster=FakeClassifierBooster(probs),
            feature_names=tuple(feature_names),
            bins=tuple(bins),
            temperature=float(temperature),
            calibration=dict(calibration or {}),
        )

    monkeypatch.setattr(GbmClassifierModel, "load_native", classmethod(load_native))


def test_tabular_quantile_bundle_round_trip_and_integrity(tmp_path: Path, monkeypatch) -> None:
    bundle = TabularModelBundle(
        kind="lightgbm_quantile",
        target="cloud_cover",
        feature_names=("a", "b"),
        horizons=(1,),
        site={"site_id": "test_site"},
        metadata={"horizon_h": 1},
        model=_quantile_model(),
        quantiles=(0.1, 0.5, 0.9),
    )
    path = bundle.save(tmp_path / "q")
    payload = json.loads((path / BUNDLE_FILE).read_text())
    assert payload["kind"] == "lightgbm_quantile"
    assert payload["quantiles"] == [0.1, 0.5, 0.9]
    assert [entry["file"] for entry in payload["model_files"]] == [
        "lgbm_q_0.1.txt",
        "lgbm_q_0.5.txt",
        "lgbm_q_0.9.txt",
    ]
    assert len(payload["sha256"]) == 4
    expected = bundle.predict_quantiles(np.array([[1.0, 2.0]]))
    expected_point = bundle.predict(np.array([[1.0, 2.0]]))

    _fake_quantile_load(monkeypatch)
    loaded = TabularModelBundle.load(path)
    assert loaded.kind == "lightgbm_quantile"
    assert loaded.quantiles == (0.1, 0.5, 0.9)
    np.testing.assert_allclose(loaded.predict_quantiles(np.array([[1.0, 2.0]])), expected)
    np.testing.assert_allclose(loaded.predict(np.array([[1.0, 2.0]])), expected_point)
    with pytest.raises(BundleError, match="only available for classifier"):
        loaded.predict_proba(np.array([[1.0, 2.0]]))
    (path / "lgbm_q_0.5.txt").write_text("corrupt", encoding="utf-8")
    with pytest.raises(BundleError, match="SHA-256"):
        TabularModelBundle.load(path)


def test_tabular_classifier_bundle_round_trip_and_metadata(tmp_path: Path, monkeypatch) -> None:
    model = _classifier_model(temperature=1.5)
    bundle = TabularModelBundle(
        kind="lightgbm_classifier",
        target="cloud_cover",
        feature_names=("a", "b"),
        horizons=(1,),
        site={"site_id": "test_site"},
        metadata={"horizon_h": 1},
        model=model,
        class_labels=CLASS_LABELS,
        bins=CLASS_BINS,
        temperature=1.5,
    )
    path = bundle.save(tmp_path / "c")
    payload = json.loads((path / BUNDLE_FILE).read_text())
    assert payload["kind"] == "lightgbm_classifier"
    assert payload["class_labels"] == list(CLASS_LABELS)
    assert payload["bins"] == list(CLASS_BINS)
    assert payload["temperature"] == pytest.approx(1.5)
    assert payload["calibration"] == {"temperature": 1.5}
    assert payload["sha256"].keys() == {"lgbm_classifier.txt", "scaler.json"}
    expected_probs = bundle.predict_proba(np.array([[1.0, 2.0]]))
    expected_point = bundle.predict(np.array([[1.0, 2.0]]))

    probs = np.array([0.1, 0.2, 0.3, 0.4])
    _fake_classifier_load(monkeypatch, probs)
    loaded = TabularModelBundle.load(path)
    assert loaded.kind == "lightgbm_classifier"
    assert loaded.temperature == pytest.approx(1.5)
    assert loaded.class_labels == CLASS_LABELS
    np.testing.assert_allclose(loaded.predict_proba(np.array([[1.0, 2.0]])), expected_probs)
    np.testing.assert_allclose(loaded.predict(np.array([[1.0, 2.0]])), expected_point)
    with pytest.raises(BundleError, match="only available for quantile"):
        loaded.predict_quantiles(np.array([[1.0, 2.0]]))
