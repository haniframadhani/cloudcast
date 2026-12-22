"""Pure validation of sequence architecture parameters (TASKS.md T5.2-T5.4)."""

from __future__ import annotations

import pytest

from cloudcast.models.sequence_params import (
    LOSSES,
    OUTPUT_MODES,
    SEQUENCE_MODELS,
    resolve_architecture_params,
)


@pytest.mark.parametrize("model", SEQUENCE_MODELS)
def test_defaults_fill_for_every_architecture(model: str) -> None:
    params = resolve_architecture_params(model, {})
    assert "dropout" in params and "head_hidden" in params
    if model in ("gru", "lstm"):
        assert params["hidden_size"] == 64
    if model == "tcn":
        assert params["num_levels"] == 4
    if model == "transformer":
        assert params["d_model"] % params["nhead"] == 0
    if model == "dlinear":
        assert params["hidden_size"] == 64
        assert params["moving_avg"] == 25


def test_dlinear_is_a_sequence_model() -> None:
    assert "dlinear" in SEQUENCE_MODELS


def test_explicit_params_override_defaults_and_validate() -> None:
    params = resolve_architecture_params("gru", {"hidden_size": 12, "dropout": 0.25})
    assert params["hidden_size"] == 12
    assert params["dropout"] == 0.25


@pytest.mark.parametrize(
    ("model", "params", "message"),
    [
        ("nope", {}, "model must be one of"),
        ("gru", {"bogus": 1}, "unknown architecture parameter"),
        ("gru", {"hidden_size": 0}, "hidden_size must be >= 1"),
        ("gru", {"hidden_size": True}, "hidden_size must be an integer"),
        ("gru", {"dropout": 1.0}, "dropout must be in"),
        ("gru", {"dropout": -0.1}, "dropout must be in"),
        ("transformer", {"d_model": 10, "nhead": 4}, "divisible by nhead"),
        ("dlinear", {"moving_avg": 0}, "moving_avg must be >= 1"),
        ("dlinear", {"moving_avg": 24}, "moving_avg must be odd"),
    ],
)
def test_invalid_architecture_params_rejected(model: str, params: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        resolve_architecture_params(model, params)


def test_modes_are_documented_values() -> None:
    assert OUTPUT_MODES == ("sigmoid", "clip")
    assert LOSSES == ("l1", "huber", "mse", "pinball")
