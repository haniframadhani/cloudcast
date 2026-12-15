"""Portable tabular bundle: weights + scaler + feature order (TASKS.md T4.6a)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from cloudcast.models.linear import RidgeModel
from cloudcast.models.tabular_bundle import BUNDLE_FILE, BundleError, TabularModelBundle


def _bundle() -> TabularModelBundle:
    model = RidgeModel(
        feature_names=("a", "b"),
        impute=(0.0, 0.0),
        mean=(1.0, 2.0),
        scale=(1.0, 2.0),
        coef=(0.5, -1.0),
        intercept=10.0,
        alpha=1.0,
    )
    return TabularModelBundle(
        kind="ridge",
        target="cloud_cover",
        feature_names=("a", "b"),
        horizons=(1, 3),
        site={"site_id": "test_site", "latitude": 1.0, "longitude": 2.0},
        metadata={"note": "test"},
        model=model,
    )


def test_bundle_round_trip_reproduces_predictions(tmp_path) -> None:
    bundle = _bundle()
    path = bundle.save(tmp_path / "model")
    payload = json.loads((path / BUNDLE_FILE).read_text())
    assert set(payload["sha256"]) == {"ridge_model.json", "scaler.json"}
    assert (path / "scaler.json").is_file()

    loaded = TabularModelBundle.load(path)
    X = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, np.nan]})
    np.testing.assert_array_equal(bundle.predict(X), loaded.predict(X))
    assert loaded.target == "cloud_cover"
    assert loaded.horizons == (1, 3)
    assert loaded.site["site_id"] == "test_site"


def test_bundle_applies_and_persists_bias(tmp_path) -> None:
    bundle = _bundle()
    bundle.bias = 2.5
    X = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    expected = np.clip(bundle.model.predict(X.to_numpy()) - 2.5, 0.0, 100.0)
    np.testing.assert_allclose(bundle.predict(X), expected)

    loaded = TabularModelBundle.load(bundle.save(tmp_path / "model"))
    assert loaded.bias == 2.5
    np.testing.assert_allclose(loaded.predict(X), expected)


def test_bundle_without_bias_is_unchanged(tmp_path) -> None:
    bundle = _bundle()
    X = pd.DataFrame({"a": [1.0], "b": [3.0]})
    assert bundle.bias == 0.0
    np.testing.assert_array_equal(bundle.predict(X), bundle.model.predict(X.to_numpy()))


def test_bundle_rejects_feature_order_mismatch(tmp_path) -> None:
    loaded = TabularModelBundle.load(_bundle().save(tmp_path / "model"))
    with pytest.raises(BundleError, match="feature order"):
        loaded.predict(pd.DataFrame({"b": [1.0], "a": [2.0]}))


def test_bundle_detects_corruption(tmp_path) -> None:
    path = _bundle().save(tmp_path / "model")
    (path / "ridge_model.json").write_text("{}", encoding="utf-8")
    with pytest.raises(BundleError, match="SHA-256"):
        TabularModelBundle.load(path)


def test_bundle_reports_missing_directory(tmp_path) -> None:
    with pytest.raises(BundleError, match="not found"):
        TabularModelBundle.load(tmp_path / "missing")


def test_bundle_predict_checks_feature_count() -> None:
    with pytest.raises(BundleError, match="expected 2 features"):
        _bundle().predict(np.zeros((3, 4)))
