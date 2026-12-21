"""Sequence-training context, resume resolution and experiment logging (T5.5)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cloudcast.features.windows import build_sequence_data
from cloudcast.models.sequence import SequenceError
from cloudcast.train_sequence import (
    _fingerprint,
    _metrics_for,
    _prediction_frames,
    _render_metrics_md,
    _resolve_resume,
    load_sequence_context,
    run_sequence_training,
    write_sequence_experiment,
)
from cloudcast.utils.config import load_data
from tests.helpers import write_yaml


def _make_long_interim(repo: Path, years: int = 6) -> None:
    index = pd.date_range("2018-01-01", f"{2018 + years - 1}-12-31 23:00", freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "time_utc": index,
            "cloud_cover": rng.uniform(0, 100, len(index)),
            "cloud_cover_low": rng.uniform(0, 100, len(index)),
            "cloud_cover_mid": rng.uniform(0, 100, len(index)),
            "cloud_cover_high": rng.uniform(0, 100, len(index)),
            "temperature_2m": rng.normal(25, 3, len(index)),
            "dew_point_2m": rng.normal(20, 3, len(index)),
            "relative_humidity_2m": rng.uniform(40, 100, len(index)),
            "pressure_msl": rng.normal(1010, 5, len(index)),
            "surface_pressure": rng.normal(1000, 5, len(index)),
            "wind_speed_10m": rng.uniform(0, 20, len(index)),
            "wind_direction_10m": rng.uniform(0, 360, len(index)),
            "wind_speed_100m": rng.uniform(0, 25, len(index)),
            "wind_direction_100m": rng.uniform(0, 360, len(index)),
            "wind_gusts_10m": rng.uniform(0, 30, len(index)),
            "total_column_integrated_water_vapour": rng.uniform(20, 60, len(index)),
            "boundary_layer_height": rng.uniform(200, 1500, len(index)),
            "precipitation": rng.uniform(0, 2, len(index)),
            "rain": rng.uniform(0, 2, len(index)),
            "shortwave_radiation": rng.uniform(0, 800, len(index)),
            "direct_radiation": rng.uniform(0, 600, len(index)),
            "diffuse_radiation": rng.uniform(0, 300, len(index)),
            "direct_normal_irradiance": rng.uniform(0, 700, len(index)),
            "sunshine_duration": rng.uniform(0, 3600, len(index)),
            "weather_code": rng.integers(0, 4, len(index)),
        }
    )
    data = load_data(repo)
    interim = repo / data.interim_dir.format(site_id="test_site")
    interim.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(interim / f"{data.source}_hourly.parquet", index=False)


def _write_sequence_config(repo: Path, **overrides) -> Path:
    path = repo / "configs" / "gru_test.yaml"
    write_yaml(
        path,
        {
            "model": "gru",
            "name": "gru_baseline",
            "targets": ["cloud_cover"],
            "window_h": 8,
            "output": "sigmoid",
            "loss": "l1",
            "batch_size": 16,
            "max_epochs": 2,
            "learning_rate": 0.001,
            "gradient_clip_norm": 1.0,
            "early_stopping_patience": 2,
            "max_train_windows": 200,
            "train_stride_h": 12,
            "num_threads": 2,
            "params": {"hidden_size": 8, "head_hidden": 8, "horizon_embedding": 2},
            "feature_groups": {"moisture": False},
            "seed": 0,
            **overrides,
        },
    )
    return path


def test_load_sequence_context_uses_causal_split_and_merges_groups(repo: Path) -> None:
    _make_long_interim(repo)
    config = _write_sequence_config(repo)
    ctx = load_sequence_context("test_site", config, repo)
    assert ctx.model.model == "gru"
    assert ctx.targets == ("cloud_cover",)
    assert ctx.horizons == (1, 2, 24)
    assert ctx.features.purge_gap_h == 192
    assert ctx.split.val.min() - ctx.split.train.max() >= pd.Timedelta(hours=192)
    assert ctx.split.test.min() - ctx.split.val.max() >= pd.Timedelta(hours=192)
    assert ctx.feature_groups["moisture"] is False
    assert ctx.feature_groups["thermo"] is True
    overridden = load_sequence_context("test_site", config, repo, seed=11)
    assert overridden.model.seed == 11


def test_load_sequence_context_applies_horizon_override(repo: Path) -> None:
    _make_long_interim(repo)
    config = _write_sequence_config(repo, horizons_h="1..48")
    ctx = load_sequence_context("test_site", config, repo)
    assert ctx.horizons == tuple(range(1, 49))
    assert ctx.features.purge_gap_h == 48 + 168
    assert ctx.split.val.min() - ctx.split.train.max() >= pd.Timedelta(hours=216)
    assert ctx.split.test.min() - ctx.split.val.max() >= pd.Timedelta(hours=216)


def test_load_sequence_context_reports_missing_site(repo: Path) -> None:
    config = _write_sequence_config(repo)
    with pytest.raises(ValueError, match="site config not found"):
        load_sequence_context("no_such_site", config, repo)


def test_resolve_resume_accepts_run_id_and_checkpoint_dir(repo: Path) -> None:
    checkpoint_dir = repo / "experiments" / "test_site" / "run_1" / "checkpoints" / "last"
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / "checkpoint.json").write_text("{}", encoding="utf-8")

    resolved = _resolve_resume(repo, "test_site", "run_1")
    assert resolved is not None
    run_id, run_dir, path = resolved
    assert run_id == "run_1"
    assert run_dir == repo / "experiments" / "test_site" / "run_1"
    assert path == checkpoint_dir

    from_file = _resolve_resume(repo, "test_site", str(checkpoint_dir / "checkpoint.json"))
    assert from_file is not None
    assert from_file[2] == checkpoint_dir
    direct = _resolve_resume(repo, "test_site", str(checkpoint_dir))
    assert direct is not None
    assert direct[0] == "run_1"


def test_resolve_resume_rejects_missing_and_outside_paths(repo: Path, tmp_path: Path) -> None:
    with pytest.raises(SequenceError, match="resume checkpoint not found"):
        _resolve_resume(repo, "test_site", "missing_run")

    outside = tmp_path / "elsewhere" / "run" / "checkpoints" / "last"
    outside.mkdir(parents=True)
    (outside / "checkpoint.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SequenceError, match="must be under experiments"):
        _resolve_resume(repo, "test_site", str(outside))

    bad_parent = repo / "experiments" / "test_site" / "run_2" / "last"
    bad_parent.mkdir(parents=True)
    (bad_parent / "checkpoint.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SequenceError, match="must be a directory"):
        _resolve_resume(repo, "test_site", str(bad_parent))


def _sample_metrics(ctx, run_id: str = "20261214T000000Z_nogit") -> dict:
    return {
        "site_id": "test_site",
        "run_id": run_id,
        "model": "gru",
        "experiment_name": "gru_baseline",
        "source": "era5",
        "device": "cpu",
        "threads": 2,
        "git_hash": "nogit",
        "seed": 0,
        "splits": ctx.split.boundaries(),
        "targets": ["cloud_cover"],
        "horizons_h": [1, 2, 24],
        "window_h": 8,
        "output": "sigmoid",
        "loss": "l1",
        "training": {
            "epochs_run": 1,
            "best_epoch": 0,
            "best_val_mae": 12.5,
            "early_stopped": False,
            "parameter_count": 123,
        },
        "target_metrics": {
            "cloud_cover": {
                "test": {
                    "overall": {"mae": 10.0, "rmse": 12.0, "bias": 0.5, "n": 10},
                    "per_horizon": [
                        {"horizon_h": 1, "mae": 9.0, "rmse": 11.0, "bias": 0.0, "n": 5}
                    ],
                    "slices": {},
                }
            }
        },
    }


def test_write_sequence_experiment_writes_the_record(repo: Path, tmp_path: Path) -> None:
    _make_long_interim(repo)
    config = _write_sequence_config(repo)
    ctx = load_sequence_context("test_site", config, repo)
    data = build_sequence_data(
        ctx.table,
        ctx.features,
        ctx.site,
        ctx.split,
        targets=ctx.targets,
        horizons=ctx.horizons,
        window_h=ctx.model.window_h,
        feature_groups=ctx.feature_groups,
    )
    metrics = _sample_metrics(ctx)
    predictions = pd.DataFrame(
        {
            "issue_time": [pd.Timestamp("2024-01-01 00:00", tz="UTC")],
            "target_time": [pd.Timestamp("2024-01-01 01:00", tz="UTC")],
            "horizon_h": [1],
            "y_true": [50.0],
            "y_pred": [51.0],
            "split": ["test"],
            "target": ["cloud_cover"],
        }
    )
    paths = write_sequence_experiment(
        ctx,
        data,
        metrics["run_id"],
        metrics,
        predictions,
        tmp_path / "run",
        seed=0,
        resolved_device="cpu",
    )
    assert set(paths) == {
        "config",
        "git_hash",
        "metrics_json",
        "metrics_md",
        "predictions",
        "notes",
    }
    assert all(path.is_file() for path in paths.values())
    config_payload = json.loads(
        json.dumps(__import__("yaml").safe_load(paths["config"].read_text()))
    )
    assert config_payload["model"]["model"] == "gru"
    assert config_payload["window_h"] == 8
    assert config_payload["seed"] == 0
    assert "**test**: MAE" in paths["metrics_md"].read_text()
    assert "gru_baseline" in paths["metrics_md"].read_text()
    assert "Next:" in paths["notes"].read_text()
    assert "output `sigmoid`" in paths["notes"].read_text()
    loaded = json.loads(paths["metrics_json"].read_text())
    assert loaded["target_metrics"]["cloud_cover"]["test"]["overall"]["mae"] == 10.0


def test_prediction_frames_quantile_and_point_shapes() -> None:
    index = pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC")
    data = SimpleNamespace(table_index=index, horizons=(1, 2), target_names=("cloud_cover",))
    dataset = SimpleNamespace(issue_positions=np.array([0, 1], dtype=np.int64))
    labels = np.array([[[50.0, 60.0]], [[70.0, 80.0]]], dtype=np.float32)
    masks = np.ones((2, 1, 2), dtype=bool)
    base_columns = [
        "issue_time",
        "target_time",
        "horizon_h",
        "y_true",
        "y_pred",
        "split",
        "target",
    ]
    point = np.array([[[48.0, 58.0]], [[68.0, 78.0]]], dtype=np.float32)
    point_frame = _prediction_frames(data, dataset, point, labels, masks, "val")
    assert list(point_frame.columns) == base_columns
    assert point_frame["y_pred"].tolist() == [48.0, 58.0, 68.0, 78.0]
    assert point_frame["horizon_h"].tolist() == [1, 2, 1, 2]
    assert list(point_frame["target_time"]) == [index[1], index[2], index[2], index[3]]

    levels = (0.1, 0.5, 0.9)
    quantiles = np.stack(
        [
            np.array([[40.0, 48.0, 56.0], [50.0, 58.0, 66.0]]),
            np.array([[60.0, 68.0, 76.0], [70.0, 78.0, 86.0]]),
        ]
    )[:, None, :, :]
    frame = _prediction_frames(
        data, dataset, quantiles, labels, masks, "val", quantile_levels=levels
    )
    assert list(frame.columns) == base_columns + ["y_q10", "y_q50", "y_q90"]
    assert frame["y_pred"].tolist() == [48.0, 58.0, 68.0, 78.0]
    assert frame["y_q10"].tolist() == [40.0, 50.0, 60.0, 70.0]
    assert frame["y_q50"].tolist() == [48.0, 58.0, 68.0, 78.0]
    assert frame["y_q90"].tolist() == [56.0, 66.0, 76.0, 86.0]

    empty_dataset = SimpleNamespace(issue_positions=np.zeros(0, dtype=np.int64))
    empty_point = _prediction_frames(
        data,
        empty_dataset,
        np.zeros((0, 1, 2)),
        np.zeros((0, 1, 2)),
        np.zeros((0, 1, 2), dtype=bool),
        "val",
    )
    assert list(empty_point.columns) == base_columns
    empty_q = _prediction_frames(
        data,
        empty_dataset,
        np.zeros((0, 1, 2, 3)),
        np.zeros((0, 1, 2)),
        np.zeros((0, 1, 2), dtype=bool),
        "val",
        quantile_levels=levels,
    )
    assert list(empty_q.columns) == base_columns + ["y_q10", "y_q50", "y_q90"]

    with pytest.raises(SequenceError, match="quantile predictions must have shape"):
        _prediction_frames(data, dataset, point, labels, masks, "val", quantile_levels=levels)
    with pytest.raises(SequenceError, match="point predictions must have shape"):
        _prediction_frames(data, dataset, quantiles, labels, masks, "val")


def test_sequence_metrics_attach_probabilistic_block_for_quantiles() -> None:
    index = pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC")
    table = pd.DataFrame({"cloud_cover": [50.0, 60.0, 70.0, 80.0]}, index=index)
    ctx = SimpleNamespace(
        site=SimpleNamespace(timezone="UTC"),
        targets=("cloud_cover",),
        table=table,
        horizons=(1,),
        model=SimpleNamespace(quantiles=(0.1, 0.5, 0.9)),
    )
    frame = pd.DataFrame(
        {
            "issue_time": [index[0], index[1]],
            "target_time": [index[1], index[2]],
            "horizon_h": [1, 1],
            "y_true": [60.0, 70.0],
            "y_pred": [58.0, 68.0],
            "y_q10": [50.0, 60.0],
            "y_q50": [58.0, 68.0],
            "y_q90": [66.0, 76.0],
            "split": ["val", "val"],
            "target": ["cloud_cover", "cloud_cover"],
        }
    )
    report = _metrics_for(ctx, frame, ("val",))
    probabilistic = report["cloud_cover"]["val"]["probabilistic"]
    assert probabilistic["levels"] == [0.1, 0.5, 0.9]
    assert probabilistic["crps"] is not None
    assert probabilistic["by_horizon"]["1"]["n"] == 2

    point_ctx = SimpleNamespace(**{**ctx.__dict__, "model": SimpleNamespace(quantiles=())})
    point_frame = frame.drop(columns=["y_q10", "y_q50", "y_q90"])
    point_report = _metrics_for(point_ctx, point_frame, ("val",))
    assert "probabilistic" not in point_report["cloud_cover"]["val"]


def test_fingerprint_quantiles_only_affect_quantile_runs() -> None:
    split_boundaries = {"train": ["2020-01-01", "2021-01-01"], "val": [], "test": []}
    data = SimpleNamespace(
        target_names=("cloud_cover",),
        horizons=(1, 2),
        window_h=8,
        channel_names=("a", "b"),
        target_feature_names=("f",),
    )

    def make_ctx(quantiles):
        return SimpleNamespace(
            site=SimpleNamespace(site_id="test_site"),
            model=SimpleNamespace(
                model="gru",
                params={"hidden_size": 8},
                output="sigmoid",
                loss="l1",
                huber_delta=1.0,
                quantiles=quantiles,
            ),
            source="era5",
            split=SimpleNamespace(boundaries=lambda: split_boundaries),
        )

    point = _fingerprint(make_ctx(()), data, 0)
    payload = {
        "site_id": "test_site",
        "model": "gru",
        "params": {"hidden_size": 8},
        "output": "sigmoid",
        "loss": "l1",
        "huber_delta": 1.0,
        "targets": ["cloud_cover"],
        "horizons": [1, 2],
        "window_h": 8,
        "channels": ["a", "b"],
        "target_features": ["f"],
        "source": "era5",
        "splits": split_boundaries,
        "seed": 0,
    }
    expected_point = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    assert point == expected_point
    quantile = _fingerprint(make_ctx((0.1, 0.5, 0.9)), data, 0)
    assert quantile != point
    assert quantile == _fingerprint(make_ctx((0.1, 0.5, 0.9)), data, 0)


def test_render_metrics_md_includes_quantile_probabilistic_lines() -> None:
    metrics = {
        "model": "gru",
        "site_id": "test_site",
        "run_id": "run_1",
        "source": "era5",
        "device": "cpu",
        "git_hash": "nogit",
        "splits": {},
        "horizons_h": [1],
        "targets": ["cloud_cover"],
        "window_h": 8,
        "output": "sigmoid",
        "loss": "pinball",
        "task": "quantile",
        "quantiles": [0.1, 0.5, 0.9],
        "target_metrics": {
            "cloud_cover": {
                "test": {
                    "overall": {"mae": 10.0, "rmse": 12.0, "bias": 0.0, "n": 10},
                    "per_horizon": [
                        {"horizon_h": 1, "mae": 9.0, "rmse": 11.0, "bias": 0.0, "n": 10}
                    ],
                    "probabilistic": {
                        "levels": [0.1, 0.5, 0.9],
                        "crps": 4.0,
                        "pinball": {"0.1": 1.0, "0.5": 2.0, "0.9": 1.0},
                        "coverage_80": 0.8,
                        "mean_width_80": 30.0,
                        "coverage_by_level": {"0.1": 0.1, "0.5": 0.5, "0.9": 0.9},
                    },
                }
            }
        },
    }
    text = _render_metrics_md(metrics)
    assert "Task: `quantile`" in text
    assert "CRPS 4.000" in text
    assert "80% coverage 0.800" in text


def test_render_metrics_md_handles_missing_optional_fields() -> None:
    lines = _render_metrics_md(
        {
            "model": "tcn",
            "site_id": "test_site",
            "run_id": "run_1",
            "source": "era5",
            "device": "cpu",
            "git_hash": "nogit",
            "splits": {},
            "horizons_h": [1],
            "targets": ["cloud_cover"],
            "target_metrics": {},
        }
    )
    assert "# tcn" in lines
    assert "Next:" in lines


@pytest.mark.needs_run
def test_run_sequence_training_tiny_and_resume(repo: Path) -> None:
    """Real tiny fit; human/CI only (AGENTS.md rule 11)."""
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    _make_long_interim(repo)
    config = _write_sequence_config(repo, max_epochs=1)
    metrics = run_sequence_training("test_site", config, repo, device="cpu")
    run_dir = Path(metrics["run_dir"])
    assert (run_dir / "metrics.json").is_file()
    assert (run_dir / "checkpoints" / "best" / "weights.safetensors").is_file()
    assert (run_dir / "checkpoints" / "last" / "checkpoint.json").is_file()
    assert (Path(metrics["bundle_dir"]) / "weights.safetensors").is_file()
    assert metrics["target_metrics"]["cloud_cover"]["test"]["overall"]["n"] > 0
    predictions = pd.read_parquet(run_dir / "predictions.parquet")
    assert set(predictions.columns) == {
        "issue_time",
        "target_time",
        "horizon_h",
        "y_true",
        "y_pred",
        "split",
        "target",
    }

    # Extending max_epochs keeps the same fingerprint and resumes the run.
    _write_sequence_config(repo, max_epochs=2)
    resumed = run_sequence_training(
        "test_site", config, repo, device="cpu", resume=metrics["run_id"]
    )
    assert resumed["run_id"] == metrics["run_id"]
    assert resumed["training"]["epochs_run"] == 2
    assert resumed["training"]["resumed"] is True
