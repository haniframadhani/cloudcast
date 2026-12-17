"""Tabular probabilistic training branches with stubs (no fitting)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cloudcast.models.gbm import GbmClassifierModel, QuantileGbmModel
from cloudcast.train import _fit_one, _metrics_for, _render_metrics_md, load_context, run_training
from tests.helpers import write_yaml
from tests.test_train import _make_long_interim


class _FakeQuantileBooster:
    best_iteration = 2

    def __init__(self, value: float, *, features: int = 2) -> None:
        self.value = value
        self.features = features

    def predict(self, matrix, num_iteration=None):
        return np.full(len(matrix), self.value)

    def feature_importance(self, importance_type="gain"):
        return np.ones(self.features, dtype=float)

    def save_model(self, path, num_iteration=None):
        Path(path).write_text("fake\n", encoding="utf-8")


class _FakeClassifierBooster:
    best_iteration = 3

    def __init__(self, *, features: int = 2) -> None:
        self.probs = np.array([0.1, 0.2, 0.3, 0.4])
        self.features = features

    def predict(self, matrix, num_iteration=None):
        return np.tile(self.probs, (len(matrix), 1))

    def feature_importance(self, importance_type="gain"):
        return np.ones(self.features, dtype=float)

    def save_model(self, path, num_iteration=None):
        Path(path).write_text("fake\n", encoding="utf-8")


def _write_lightgbm_config(repo: Path, **overrides) -> None:
    write_yaml(
        repo / "configs" / "lightgbm_prob.yaml",
        {
            "model": "lightgbm",
            "targets": ["cloud_cover"],
            "multi_horizon": "per_horizon",
            "params": {},
            "num_boost_round": 5,
            "early_stopping_rounds": 2,
            "max_train_rows": 500,
            "seed": 0,
            **overrides,
        },
    )


def _context(repo: Path, **overrides):
    _make_long_interim(repo)
    _write_lightgbm_config(repo, **overrides)
    return load_context("test_site", "configs/lightgbm_prob.yaml", repo)


def test_fit_one_quantile_attaches_quantiles_and_metrics(repo: Path, monkeypatch) -> None:
    ctx = _context(repo, task="quantile", quantiles=[0.1, 0.5, 0.9])
    captured: dict = {}

    def fake_fit(X, y, names, *, quantiles, **kwargs):
        captured["quantiles"] = tuple(quantiles)
        captured["has_val"] = kwargs.get("X_val") is not None
        return QuantileGbmModel(
            boosters={
                0.1: _FakeQuantileBooster(20.0, features=len(names)),
                0.5: _FakeQuantileBooster(50.0, features=len(names)),
                0.9: _FakeQuantileBooster(80.0, features=len(names)),
            },
            feature_names=tuple(names),
            quantiles=tuple(quantiles),
        )

    monkeypatch.setattr("cloudcast.train.fit_quantile_lightgbm", fake_fit)
    result = _fit_one(
        ctx,
        "cloud_cover",
        1,
        ctx.feature_groups,
        params={},
        save_root=None,
        seed=0,
        splits=("val",),
    )
    assert captured == {"quantiles": (0.1, 0.5, 0.9), "has_val": True}
    bundle = result["bundle"]
    assert bundle.kind == "lightgbm_quantile"
    assert bundle.quantiles == (0.1, 0.5, 0.9)
    assert result["info"]["quantiles"] == [0.1, 0.5, 0.9]
    assert result["info"]["best_iterations"] == {"0.1": 2, "0.5": 2, "0.9": 2}
    frame = result["predictions"]["val"]
    assert {"y_q10", "y_q50", "y_q90"} <= set(frame.columns)
    assert np.allclose(frame["y_pred"], 50.0)
    assert np.allclose(frame["y_q10"], 20.0)
    assert np.allclose(frame["y_q90"], 80.0)
    assert not frame.empty
    metrics = _metrics_for(ctx, "cloud_cover", frame, ("val",), "Etc/UTC")
    probabilistic = metrics["val"]["probabilistic"]
    assert probabilistic["levels"] == [0.1, 0.5, 0.9]
    assert probabilistic["crps"] is not None
    assert set(probabilistic["pinball"]) == {"0.1", "0.5", "0.9"}
    assert "coverage_80" in probabilistic
    assert probabilistic["by_horizon"]


def test_fit_one_classification_attaches_probabilities_and_temperature(
    repo: Path, monkeypatch
) -> None:
    ctx = _context(
        repo,
        task="classification",
        calibration="temperature",
    )
    captured: dict = {}

    def fake_fit(X, y, names, *, calibration, **kwargs):
        captured["calibration"] = calibration
        return GbmClassifierModel(
            booster=_FakeClassifierBooster(features=len(names)),
            feature_names=tuple(names),
            temperature=1.5,
            calibration={"temperature": 1.5, "log_loss_before": 1.0, "log_loss_after": 0.8},
        )

    monkeypatch.setattr("cloudcast.train.fit_lightgbm_classifier", fake_fit)
    result = _fit_one(
        ctx,
        "cloud_cover",
        1,
        ctx.feature_groups,
        params={},
        save_root=None,
        seed=0,
        splits=("val",),
    )
    assert captured["calibration"] == "temperature"
    bundle = result["bundle"]
    assert bundle.kind == "lightgbm_classifier"
    assert bundle.class_labels == ("clear", "partly", "mostly", "overcast")
    assert bundle.temperature == pytest.approx(1.5)
    assert result["info"]["temperature"] == pytest.approx(1.5)
    assert result["info"]["calibration"]["log_loss_after"] == pytest.approx(0.8)
    frame = result["predictions"]["val"]
    prob_columns = ["y_prob_clear", "y_prob_partly", "y_prob_mostly", "y_prob_overcast"]
    assert set(prob_columns) | {"y_class_pred", "y_pred"} <= set(frame.columns)
    assert np.allclose(frame[prob_columns].sum(axis=1), 1.0)
    assert set(frame["y_class_pred"]) == {"overcast"}
    metrics = _metrics_for(ctx, "cloud_cover", frame, ("val",), "Etc/UTC")
    probabilistic = metrics["val"]["probabilistic"]
    for key in ("accuracy", "macro_f1", "brier", "log_loss", "ece", "confusion_matrix"):
        assert key in probabilistic
    assert probabilistic["confusion_matrix"] is not None


def test_render_metrics_md_includes_probabilistic_summary() -> None:
    metrics = {
        "model": "lightgbm",
        "site_id": "test_site",
        "run_id": "run_1",
        "source": "era5",
        "device": "cpu",
        "git_hash": "nogit",
        "splits": {},
        "horizons_h": [1],
        "targets": ["cloud_cover"],
        "task": "quantile",
        "quantiles": [0.1, 0.5, 0.9],
        "calibration": "none",
        "target_metrics": {
            "cloud_cover": {
                "test": {
                    "overall": {"mae": 10.0, "rmse": 12.0, "bias": 0.0, "n": 10},
                    "per_horizon": [
                        {"horizon_h": 1, "mae": 9.0, "rmse": 11.0, "bias": 0.0, "n": 10}
                    ],
                    "probabilistic": {
                        "levels": [0.1, 0.5, 0.9],
                        "crps": 5.0,
                        "pinball": {"0.1": 1.0, "0.5": 2.0, "0.9": 1.0},
                        "coverage_80": 0.8,
                        "mean_width_80": 30.0,
                        "coverage_by_level": {"0.1": 0.1, "0.5": 0.5, "0.9": 0.9},
                    },
                }
            }
        },
        "feature_importance": {},
    }
    text = _render_metrics_md(metrics)
    assert "Task: `quantile`" in text
    assert "CRPS 5.000" in text
    assert "80% coverage 0.800" in text


def test_run_training_passes_target_metrics_to_plot_generator(repo, monkeypatch) -> None:
    _make_long_interim(repo)
    _write_lightgbm_config(repo, task="quantile", quantiles=[0.1, 0.5, 0.9])
    frame = pd.DataFrame(
        {
            "split": ["test"],
            "target": ["cloud_cover"],
            "horizon_h": [1],
            "issue_time": [pd.Timestamp("2023-01-01 00:00", tz="UTC")],
            "target_time": [pd.Timestamp("2023-01-01 01:00", tz="UTC")],
            "y_true": [50.0],
            "y_pred": [50.0],
            "y_q10": [20.0],
            "y_q50": [50.0],
            "y_q90": [80.0],
        }
    )
    split_metrics = {
        "overall": {"mae": 1.0, "rmse": 1.0, "bias": 0.0, "n": 1},
        "per_horizon": [{"horizon_h": 1, "mae": 1.0, "rmse": 1.0, "bias": 0.0, "n": 1}],
        "probabilistic": {"levels": [0.1, 0.5, 0.9], "crps": 1.0},
    }

    def fake_train_target(ctx, target, feature_groups, *, save_root=None, params=None):
        return {
            "predictions": frame,
            "metrics": {"test": split_metrics},
            "importance": pd.DataFrame({"feature": ["a"], "importance": [1.0]}),
            "shap": None,
            "training": {},
            "params": {},
            "params_source": "default",
            "search_trials": [],
        }

    seen: dict[str, object] = {}

    def fake_plots(metrics, out_dir, task):
        seen["has_target_metrics"] = "target_metrics" in metrics
        seen["has_targets_metrics"] = "targets_metrics" in metrics
        seen["targets"] = sorted(metrics.get("target_metrics", {}))
        seen["task"] = task
        return []

    def fake_write(ctx, run_id, metrics, predictions, out_dir):
        seen["write_target_metrics"] = "target_metrics" in metrics
        return {}

    monkeypatch.setattr("cloudcast.train._train_target", fake_train_target)
    monkeypatch.setattr("cloudcast.train.generate_calibration_plots", fake_plots)
    monkeypatch.setattr("cloudcast.train.write_experiment", fake_write)
    metrics = run_training("test_site", "configs/lightgbm_prob.yaml", repo, device="cpu")
    assert seen == {
        "has_target_metrics": True,
        "has_targets_metrics": False,
        "targets": ["cloud_cover"],
        "task": "quantile",
        "write_target_metrics": True,
    }
    assert metrics["plots"] == []
    assert metrics["warnings"] == []
