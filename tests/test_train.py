"""Training orchestration: context loading and experiment logging (TASKS.md T4.7)."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from cloudcast.train import _fit_one, _importance, load_context, run_training, write_experiment
from cloudcast.utils.config import load_data
from cloudcast.utils.repro import unique_run_id
from tests.helpers import write_yaml


def _make_long_interim(repo, years: int = 6) -> None:
    index = pd.date_range(f"{2018}-01-01", f"{2018 + years - 1}-12-31 23:00", freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "time_utc": index,
            "cloud_cover": rng.uniform(0, 100, len(index)),
            "cloud_cover_low": rng.uniform(0, 100, len(index)),
            "temperature_2m": rng.normal(25, 3, len(index)),
            "dew_point_2m": rng.normal(20, 3, len(index)),
            "relative_humidity_2m": rng.uniform(40, 100, len(index)),
            "pressure_msl": rng.normal(1010, 5, len(index)),
            "wind_speed_10m": rng.uniform(0, 20, len(index)),
            "wind_direction_10m": rng.uniform(0, 360, len(index)),
        }
    )
    data = load_data(repo)
    interim = repo / data.interim_dir.format(site_id="test_site")
    interim.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(interim / f"{data.source}_hourly.parquet", index=False)


def _write_model_config(repo, **overrides) -> None:
    write_yaml(
        repo / "configs" / "ridge_baseline.yaml",
        {
            "model": "ridge",
            "targets": ["cloud_cover"],
            "multi_horizon": "per_horizon",
            "alpha": 10.0,
            "max_train_rows": 1000,
            "seed": 0,
            **overrides,
        },
    )


class _FakeImportanceModel:
    def __init__(self) -> None:
        self.kinds: list[str] = []

    def importance(self, kind: str = "gain") -> pd.DataFrame:
        self.kinds.append(kind)
        return pd.DataFrame({"feature": ["b", "a"], "importance": [1.0, 2.0]})


def test_importance_passes_configured_type() -> None:
    model = _FakeImportanceModel()
    frame = _importance(model, ("a", "b"), "lightgbm", "split")
    assert model.kinds == ["split"]
    assert list(frame["feature"]) == ["a", "b"]


def test_unique_run_id_adds_suffix(tmp_path) -> None:
    base = tmp_path / "experiments"
    now = datetime(2026, 1, 1, tzinfo=UTC)
    first = unique_run_id(tmp_path, base, now=now)
    (base / first).mkdir(parents=True)
    second = unique_run_id(tmp_path, base, now=now)
    assert second == f"{first}_2"


def test_load_context_applies_horizon_override(repo) -> None:
    _make_long_interim(repo)
    _write_model_config(repo, horizons_h="1..48")
    ctx = load_context("test_site", "configs/ridge_baseline.yaml", repo)
    assert ctx.horizons == tuple(range(1, 49))
    assert ctx.features.purge_gap_h == 48 + 168
    assert ctx.split.val.min() - ctx.split.train.max() >= pd.Timedelta(hours=216)
    assert ctx.split.test.min() - ctx.split.val.max() >= pd.Timedelta(hours=216)


def test_load_context_builds_causal_split(repo) -> None:
    _make_long_interim(repo)
    _write_model_config(repo)
    ctx = load_context("test_site", "configs/ridge_baseline.yaml", repo)
    assert ctx.targets == ("cloud_cover",)
    assert ctx.horizons == (1, 2, 24)
    assert ctx.features.purge_gap_h == 192
    assert ctx.split.val.min() - ctx.split.train.max() >= pd.Timedelta(hours=192)
    assert ctx.split.test.min() - ctx.split.val.max() >= pd.Timedelta(hours=192)
    assert ctx.issue.index.equals(ctx.table.index)
    assert "cloud_cover_lag_0h" in ctx.issue.columns
    assert ctx.group_map["cloud_cover_lag_0h"] == "cloud_history"


class _ConstantRidge:
    """Stand-in model that returns a constant; never fits anything."""

    def __init__(self, value: float, features: int) -> None:
        self.value = value
        self.coef = np.zeros(features)

    def predict(self, X) -> np.ndarray:
        return np.full(len(np.asarray(X)), self.value)


def test_fit_one_calibrates_bias_on_validation(repo, monkeypatch) -> None:
    _make_long_interim(repo)
    _write_model_config(repo, calibrate_bias=True)
    ctx = load_context("test_site", "configs/ridge_baseline.yaml", repo)
    monkeypatch.setattr(
        "cloudcast.train.fit_ridge",
        lambda X, y, names, alpha: _ConstantRidge(60.0, len(names)),
    )
    result = _fit_one(
        ctx,
        "cloud_cover",
        1,
        ctx.feature_groups,
        params={},
        save_root=None,
        seed=0,
        splits=(),
    )
    assert result["bundle"].bias != 0.0
    assert result["info"]["bias_offset"] == pytest.approx(result["bundle"].bias)
    assert result["info"]["val_bias_after"] == pytest.approx(0.0, abs=1e-9)


def test_write_experiment_writes_the_record(repo, tmp_path) -> None:
    _make_long_interim(repo)
    _write_model_config(repo)
    ctx = load_context("test_site", "configs/ridge_baseline.yaml", repo)
    metrics = {
        "site_id": "test_site",
        "run_id": "20261214T000000Z_nogit",
        "model": "ridge",
        "source": "era5",
        "device": "cpu",
        "git_hash": "nogit",
        "created_utc": "2026-12-14T00:00:00Z",
        "seed": 0,
        "purge_gap_h": 192,
        "splits": ctx.split.boundaries(),
        "targets": ["cloud_cover"],
        "horizons_h": [1, 2, 24],
        "feature_count": int(ctx.issue.shape[1]),
        "feature_groups": ctx.feature_groups,
        "target_metrics": {
            "cloud_cover": {
                "test": {
                    "overall": {"mae": 10.0, "rmse": 12.0, "bias": 0.1, "n": 100},
                    "per_horizon": [
                        {"horizon_h": 1, "mae": 9.0, "rmse": 11.0, "bias": 0.0, "n": 50}
                    ],
                }
            }
        },
        "feature_importance": {"cloud_cover": [{"feature": "a", "importance": 1.0}]},
    }
    predictions = pd.DataFrame(
        {
            "split": ["test"],
            "target": ["cloud_cover"],
            "horizon_h": [1],
            "issue_time": [pd.Timestamp("2023-01-01 00:00", tz="UTC")],
            "target_time": [pd.Timestamp("2023-01-01 01:00", tz="UTC")],
            "y_true": [50.0],
            "y_pred": [51.0],
        }
    )
    paths = write_experiment(ctx, metrics["run_id"], metrics, predictions, tmp_path / "run")
    assert set(paths) == {
        "config",
        "git_hash",
        "metrics_json",
        "metrics_md",
        "predictions",
        "notes",
    }
    assert all(path.is_file() for path in paths.values())
    assert "**test**: MAE" in paths["metrics_md"].read_text()
    assert "Next:" in paths["notes"].read_text()


@pytest.mark.needs_run
def test_run_training_tiny_ridge(repo) -> None:
    """Real fit; human/CI only (AGENTS.md rule 11)."""
    pytest.importorskip("sklearn")
    _make_long_interim(repo)
    _write_model_config(repo)
    metrics = run_training("test_site", "configs/ridge_baseline.yaml", repo, device="cpu")
    assert (repo / "experiments" / "test_site" / metrics["run_id"] / "metrics.json").is_file()
    assert "cloud_cover" in metrics["target_metrics"]
