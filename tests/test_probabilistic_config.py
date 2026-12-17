"""Phase 6 configs: quantile and classification validation (TASKS.md T6.1/T6.2)."""

from __future__ import annotations

from pathlib import Path

import pytest

from cloudcast.utils.config import (
    ConfigError,
    load_deep_model_config,
    load_model_config,
    project_root,
)
from tests.helpers import write_yaml


def test_shipped_quantile_and_classification_configs_load() -> None:
    root = project_root()
    quantile = load_model_config(Path("configs/lgbm_quantile.yaml"), root)
    assert quantile.model == "lightgbm"
    assert quantile.name == "lgbm_quantile"
    assert quantile.task == "quantile"
    assert quantile.quantiles == (0.1, 0.5, 0.9)
    assert quantile.calibration == "none"
    assert quantile.experiment_name == "lgbm_quantile"

    classification = load_model_config(Path("configs/lgbm_classification.yaml"), root)
    assert classification.model == "lightgbm"
    assert classification.name == "lgbm_classification"
    assert classification.task == "classification"
    assert classification.quantiles == ()
    assert classification.calibration == "temperature"

    sequence = load_deep_model_config(Path("configs/gru_quantile.yaml"), root)
    assert sequence.model == "gru"
    assert sequence.loss == "pinball"
    assert sequence.quantiles == (0.1, 0.5, 0.9)
    assert sequence.name == "gru_quantile"


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"task": "bogus"}, "task must be one of"),
        ({"task": "quantile"}, "quantiles are required"),
        ({"task": "quantile", "quantiles": [0.1, 0.9]}, "must include 0.5"),
        ({"task": "quantile", "model": "ridge", "quantiles": [0.1, 0.5, 0.9]}, "only supported"),
        ({"quantiles": [0.1, 0.5, 0.9]}, "only valid for task: quantile"),
        ({"task": "quantile", "quantiles": [0.9, 0.1, 0.5]}, "strictly increasing"),
        ({"task": "quantile", "quantiles": [0.0, 0.5, 0.9]}, "strictly inside"),
        ({"calibration": "isotonic"}, "calibration must be one of"),
        ({"calibration": "temperature"}, "calibration is only supported"),
        (
            {"task": "quantile", "quantiles": [0.1, 0.5, 0.9], "calibrate_bias": True},
            "calibrate_bias is only supported",
        ),
        (
            {
                "task": "quantile",
                "quantiles": [0.1, 0.5, 0.9],
                "search": {"enabled": True},
            },
            "search is only supported",
        ),
    ],
)
def test_model_config_rejects_invalid_probabilistic_settings(
    repo: Path, override: dict, message: str
) -> None:
    data = {"model": "lightgbm", "targets": ["cloud_cover"], **override}
    write_yaml(repo / "configs" / "prob.yaml", data)
    with pytest.raises(ConfigError, match=message):
        load_model_config("configs/prob.yaml", repo)


def test_model_config_accepts_explicit_regression_task(repo: Path) -> None:
    write_yaml(
        repo / "configs" / "prob.yaml",
        {"model": "lightgbm", "targets": ["cloud_cover"], "task": "regression"},
    )
    config = load_model_config("configs/prob.yaml", repo)
    assert config.task == "regression"
    assert config.quantiles == ()
    assert config.calibration == "none"


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"loss": "pinball"}, "requires quantiles"),
        ({"quantiles": [0.1, 0.5, 0.9]}, "require loss: pinball"),
        ({"loss": "pinball", "quantiles": [0.1, 0.9]}, "must include 0.5"),
        ({"loss": "pinball", "quantiles": [0.0, 0.5]}, "strictly inside"),
        ({"loss": "pinball", "quantiles": [0.9, 0.5, 0.1]}, "strictly increasing"),
        ({"loss": "pinball", "quantiles": "0.5"}, "must be a list"),
    ],
)
def test_deep_config_rejects_invalid_quantiles(repo: Path, override: dict, message: str) -> None:
    data = {
        "model": "gru",
        "targets": ["cloud_cover"],
        **override,
    }
    write_yaml(repo / "configs" / "seq.yaml", data)
    with pytest.raises(ConfigError, match=message):
        load_deep_model_config("configs/seq.yaml", repo)


def test_deep_config_accepts_quantile_pinball(repo: Path) -> None:
    write_yaml(
        repo / "configs" / "seq.yaml",
        {
            "model": "gru",
            "targets": ["cloud_cover"],
            "loss": "pinball",
            "quantiles": [0.1, 0.5, 0.9],
        },
    )
    config = load_deep_model_config("configs/seq.yaml", repo)
    assert config.loss == "pinball"
    assert config.quantiles == (0.1, 0.5, 0.9)
