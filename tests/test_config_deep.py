"""Sequence-model config loading and validation (TASKS.md T5.5/T5.7)."""

from __future__ import annotations

from pathlib import Path

import pytest

from cloudcast.utils.config import (
    ConfigError,
    load_deep_model_config,
    load_train,
    project_root,
    read_model_name,
    resolve_config_path,
)
from tests.helpers import write_yaml


@pytest.mark.parametrize(
    ("name", "model"),
    [
        ("gru_baseline.yaml", "gru"),
        ("gru_unbounded.yaml", "gru"),
        ("lstm_baseline.yaml", "lstm"),
        ("tcn_baseline.yaml", "tcn"),
        ("transformer_baseline.yaml", "transformer"),
        ("tcn_7day.yaml", "tcn"),
        ("dlinear_7day.yaml", "dlinear"),
        ("lstm_7day.yaml", "lstm"),
        ("gru_7day.yaml", "gru"),
    ],
)
def test_shipped_sequence_configs_load(name: str, model: str) -> None:
    config = load_deep_model_config(Path("configs") / name, project_root())
    assert config.model == model
    assert config.window_h <= 168
    assert config.output in ("sigmoid", "clip")
    assert config.loss == "l1"
    assert config.name
    assert read_model_name(Path("configs") / name, project_root()) == model


def test_bounded_and_unbounded_variants_share_settings() -> None:
    root = project_root()
    bounded = load_deep_model_config(Path("configs/gru_baseline.yaml"), root)
    unbounded = load_deep_model_config(Path("configs/gru_unbounded.yaml"), root)
    assert bounded.output == "sigmoid"
    assert unbounded.output == "clip"
    assert bounded.name != unbounded.name
    assert bounded.params == unbounded.params
    assert bounded.window_h == unbounded.window_h


def test_deep_config_defaults_and_overrides(repo: Path) -> None:
    write_yaml(
        repo / "configs" / "seq.yaml",
        {
            "model": "gru",
            "targets": ["cloud_cover"],
            "window_h": 24,
            "output": "clip",
            "loss": "huber",
            "huber_delta": 2.0,
            "batch_size": 16,
            "max_epochs": 3,
            "learning_rate": 0.01,
            "weight_decay": 0.1,
            "gradient_clip_norm": None,
            "early_stopping_patience": 2,
            "lr_scheduler": {"type": "cosine"},
            "num_threads": 2,
            "num_workers": 1,
            "max_train_windows": 100,
            "train_stride_h": 2,
            "shuffle": False,
            "params": {"hidden_size": 8},
            "feature_groups": {"moisture": False},
            "seed": 7,
        },
    )
    config = load_deep_model_config(Path("configs/seq.yaml"), repo)
    assert config.model == "gru"
    assert config.targets == ("cloud_cover",)
    assert config.output == "clip"
    assert config.loss == "huber"
    assert config.gradient_clip_norm is None
    assert config.lr_scheduler == {"type": "cosine", "t_max": 3, "eta_min": 0.0}
    assert config.params["hidden_size"] == 8
    assert config.feature_groups == {"moisture": False}
    assert config.experiment_name == "gru"
    assert config.seed == 7


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"model": "ridge"}, "model must be one of"),
        ({"targets": ["temperature_2m"]}, "targets must be a subset"),
        ({"window_h": 0}, "window_h"),
        ({"window_h": 169}, "window_h"),
        ({"output": "tanh"}, "output must be one of"),
        ({"loss": "l2"}, "loss must be one of"),
        ({"huber_delta": 0}, "huber_delta"),
        ({"batch_size": 0}, "batch_size"),
        ({"max_epochs": 0}, "max_epochs"),
        ({"learning_rate": 0}, "learning_rate"),
        ({"weight_decay": -1}, "weight_decay"),
        ({"gradient_clip_norm": 0}, "gradient_clip_norm"),
        ({"early_stopping_patience": 0}, "early_stopping_patience"),
        ({"lr_scheduler": {"type": "step"}}, "lr_scheduler.type"),
        ({"lr_scheduler": {"type": "plateau", "factor": 1.5}}, "factor"),
        ({"lr_scheduler": {"type": "cosine", "t_max": 0}}, "t_max"),
        ({"num_threads": 0}, "num_threads"),
        ({"num_workers": -1}, "num_workers"),
        ({"max_train_windows": 0}, "max_train_windows"),
        ({"train_stride_h": 0}, "train_stride_h"),
        ({"params": {"unknown": 1}}, "unknown architecture parameter"),
        ({"feature_groups": {"bogus": True}}, "unknown feature group"),
        ({"seed": -1}, "seed"),
    ],
)
def test_deep_config_rejects_invalid_values(repo: Path, override: dict, message: str) -> None:
    data = {
        "model": "gru",
        "targets": ["cloud_cover"],
        **override,
    }
    write_yaml(repo / "configs" / "seq.yaml", data)
    with pytest.raises(ConfigError, match=message):
        load_deep_model_config(Path("configs/seq.yaml"), repo)


def test_train_config_parses_threads(repo: Path) -> None:
    write_yaml(
        repo / "configs" / "train.yaml",
        {"seed": 0, "device": "cpu", "val_years": 2, "test_years": 2, "num_threads": 3},
    )
    assert load_train(repo).num_threads == 3


def test_train_config_rejects_bad_threads(repo: Path) -> None:
    write_yaml(
        repo / "configs" / "train.yaml",
        {"seed": 0, "device": "cpu", "val_years": 2, "test_years": 2, "num_threads": 0},
    )
    with pytest.raises(ConfigError, match="num_threads"):
        load_train(repo)


def test_resolve_config_path_uses_root(repo: Path) -> None:
    assert resolve_config_path(Path("configs/seq.yaml"), repo) == repo / "configs/seq.yaml"
