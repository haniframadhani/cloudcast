"""Sequence architectures, losses and lazy dependency handling (T5.2-T5.4, T5.7)."""

from __future__ import annotations

import sys

import pytest

from cloudcast.models.dependencies import MissingDependencyError
from cloudcast.models.sequence import (
    SEQUENCE_MODELS,
    SequenceError,
    build_sequence_model,
    masked_loss,
    require_safetensors,
    require_torch,
)

SMALL_PARAMS = {
    "gru": {"hidden_size": 8, "head_hidden": 8, "horizon_embedding": 2, "dropout": 0.0},
    "lstm": {"hidden_size": 8, "head_hidden": 8, "horizon_embedding": 2, "dropout": 0.0},
    "tcn": {
        "hidden_size": 8,
        "num_levels": 2,
        "kernel_size": 3,
        "head_hidden": 8,
        "horizon_embedding": 2,
        "dropout": 0.0,
    },
    "transformer": {
        "d_model": 8,
        "nhead": 2,
        "num_layers": 1,
        "dim_feedforward": 16,
        "head_hidden": 8,
        "horizon_embedding": 2,
        "dropout": 0.0,
    },
    "dlinear": {
        "hidden_size": 8,
        "moving_avg": 3,
        "head_hidden": 8,
        "horizon_embedding": 2,
        "dropout": 0.0,
    },
}


def test_missing_torch_has_a_clear_message(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(MissingDependencyError, match="PyTorch is required"):
        require_torch()


def test_missing_safetensors_has_a_clear_message(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "safetensors", None)
    monkeypatch.setitem(sys.modules, "safetensors.torch", None)
    with pytest.raises(MissingDependencyError, match="safetensors is required"):
        require_safetensors()


def test_model_builder_validates_arguments_before_importing_torch() -> None:
    kwargs = {
        "input_channels": 3,
        "num_targets": 1,
        "horizons": (1, 3),
        "target_feature_dim": 2,
    }
    with pytest.raises(ValueError, match="model must be one of"):
        build_sequence_model("bogus", **kwargs)
    with pytest.raises(SequenceError, match="output must be one of"):
        build_sequence_model("gru", output_mode="tanh", **kwargs)
    with pytest.raises(SequenceError, match="input_channels"):
        build_sequence_model("gru", **{**kwargs, "input_channels": 0})
    with pytest.raises(SequenceError, match="num_targets"):
        build_sequence_model("gru", **{**kwargs, "num_targets": 0})
    with pytest.raises(SequenceError, match="target_feature_dim"):
        build_sequence_model("gru", **{**kwargs, "target_feature_dim": -1})
    with pytest.raises(SequenceError, match="dlinear requires a positive window_h"):
        build_sequence_model("dlinear", **kwargs)


def test_dlinear_rejects_bad_moving_average() -> None:
    kwargs = {
        "input_channels": 3,
        "num_targets": 1,
        "horizons": (1, 3),
        "target_feature_dim": 2,
        "window_h": 8,
    }
    with pytest.raises(ValueError, match="moving_avg must be odd"):
        build_sequence_model("dlinear", params={"moving_avg": 4}, **kwargs)
    with pytest.raises(ValueError, match="moving_avg must be >= 1"):
        build_sequence_model("dlinear", params={"moving_avg": 0}, **kwargs)


def test_model_builder_validates_quantile_levels_before_importing_torch(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    kwargs = {
        "input_channels": 3,
        "num_targets": 1,
        "horizons": (1, 3),
        "target_feature_dim": 2,
    }
    with pytest.raises(SequenceError, match="include 0.5"):
        build_sequence_model("gru", quantile_levels=(0.1, 0.9), **kwargs)
    with pytest.raises(SequenceError, match="strictly increasing"):
        build_sequence_model("gru", quantile_levels=(0.9, 0.5, 0.1), **kwargs)
    with pytest.raises(SequenceError, match="strictly inside"):
        build_sequence_model("gru", quantile_levels=(0.0, 0.5, 0.9), **kwargs)


@pytest.mark.needs_run
@pytest.mark.parametrize("model_kind", SEQUENCE_MODELS)
def test_each_architecture_forward_backward_shapes(model_kind: str) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    torch, _, _ = require_torch()
    torch.manual_seed(0)
    model = build_sequence_model(
        model_kind,
        input_channels=3,
        num_targets=2,
        horizons=(1, 3, 24),
        target_feature_dim=2,
        params=SMALL_PARAMS[model_kind],
        output_mode="sigmoid",
        window_h=8,
    )
    x = torch.randn(4, 8, 3)
    target_features = torch.randn(4, 3, 2)
    prediction = model(x, target_features)
    assert prediction.shape == (4, 2, 3)
    assert torch.isfinite(prediction).all()
    assert float(prediction.min()) >= 0.0
    assert float(prediction.max()) <= 100.0
    y = 100.0 * torch.rand(4, 2, 3)
    mask = torch.ones(4, 2, 3, dtype=torch.bool)
    loss = masked_loss(prediction, y, mask, loss="l1")
    assert torch.isfinite(loss)
    loss.backward()
    assert any(parameter.grad is not None for parameter in model.parameters())


@pytest.mark.needs_run
def test_bounded_and_unbounded_outputs_differ_and_predict_clips() -> None:
    pytest.importorskip("torch")
    torch, _, _ = require_torch()
    kwargs = {
        "model_kind": "gru",
        "input_channels": 2,
        "num_targets": 1,
        "horizons": (1, 3),
        "target_feature_dim": 1,
        "params": SMALL_PARAMS["gru"],
    }
    bounded = build_sequence_model(**kwargs, output_mode="sigmoid")
    unbounded = build_sequence_model(**kwargs, output_mode="clip")
    with torch.no_grad():
        for model in (bounded, unbounded):
            # Far outside [0, 100] so the clip-only head is guaranteed to need clipping.
            model.head[-1].bias.fill_(500.0)
    x = torch.zeros(2, 4, 2)
    features = torch.zeros(2, 2, 1)
    bounded_pred = bounded(x, features)
    assert float(bounded_pred.min()) >= 0.0
    assert float(bounded_pred.max()) <= 100.0
    assert float(unbounded(x, features).max()) > 100.0
    clipped = unbounded.predict_percent(x, features)
    assert float(clipped.min()) >= 0.0
    assert float(clipped.max()) <= 100.0


@pytest.mark.needs_run
def test_masked_loss_ignores_masked_entries_and_handles_empty_mask() -> None:
    pytest.importorskip("torch")
    torch, _, _ = require_torch()
    prediction = torch.tensor([[[1.0, 2.0]]], requires_grad=True)
    target = torch.tensor([[[5.0, 100.0]]])
    mask = torch.tensor([[[True, False]]])
    l1 = masked_loss(prediction, target, mask, loss="l1")
    assert float(l1) == pytest.approx(4.0)
    mse = masked_loss(prediction, target, mask, loss="mse")
    assert float(mse) == pytest.approx(16.0)
    huber = masked_loss(prediction, target, mask, loss="huber", huber_delta=1.0)
    assert float(huber) == pytest.approx(3.5)
    empty = masked_loss(prediction, target, torch.zeros_like(mask), loss="l1")
    assert float(empty) == 0.0
    empty.backward()
    assert prediction.grad is not None
    with pytest.raises(SequenceError, match="loss must be one of"):
        masked_loss(prediction, target, mask, loss="l2")
    with pytest.raises(SequenceError, match="huber_delta"):
        masked_loss(prediction, target, mask, loss="huber", huber_delta=0.0)


@pytest.mark.needs_run
def test_quantile_forward_sorts_clips_and_pinball_loss() -> None:
    pytest.importorskip("torch")
    torch, _, _ = require_torch()
    torch.manual_seed(0)
    levels = (0.1, 0.5, 0.9)
    model = build_sequence_model(
        "gru",
        input_channels=3,
        num_targets=2,
        horizons=(1, 3),
        target_feature_dim=2,
        params=SMALL_PARAMS["gru"],
        output_mode="clip",
        quantile_levels=levels,
    )
    x = torch.randn(4, 8, 3)
    target_features = torch.randn(4, 2, 2)
    prediction = model(x, target_features)
    assert prediction.shape == (4, 2, 2, 3)
    assert torch.isfinite(prediction).all()
    y = 100.0 * torch.rand(4, 2, 2)
    mask = torch.ones(4, 2, 2, dtype=torch.bool)
    loss = masked_loss(prediction, y, mask, loss="pinball", quantile_levels=levels)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(parameter.grad is not None for parameter in model.parameters())

    known_pred = torch.tensor([[[[1.0, 2.0, 3.0]]]], requires_grad=True)
    known_y = torch.tensor([[[2.0]]])
    known_mask = torch.ones(1, 1, 1, dtype=torch.bool)
    known = masked_loss(known_pred, known_y, known_mask, loss="pinball", quantile_levels=levels)
    assert float(known) == pytest.approx((0.1 + 0.0 + 0.1) / 3.0)
    empty = masked_loss(
        known_pred,
        torch.tensor([[[100.0]]]),
        torch.zeros(1, 1, 1, dtype=torch.bool),
        loss="pinball",
        quantile_levels=levels,
    )
    assert float(empty) == 0.0

    with torch.no_grad():
        model.head[-1].bias.fill_(500.0)
    clipped = model.predict_percent(x, target_features)
    assert float(clipped.min()) >= 0.0
    assert float(clipped.max()) <= 100.0
    assert bool(((clipped[..., 1:] - clipped[..., :-1]) >= 0).all())

    point_prediction = torch.zeros(4, 2, 2)
    with pytest.raises(SequenceError, match="requires quantile_levels"):
        masked_loss(point_prediction, y, mask, loss="pinball")
    with pytest.raises(SequenceError, match="pinball loss expects prediction of shape"):
        masked_loss(prediction[..., 0], y, mask, loss="pinball", quantile_levels=levels)
    with pytest.raises(SequenceError, match="quantile_levels require loss: pinball"):
        masked_loss(point_prediction, y, mask, loss="l1", quantile_levels=levels)


@pytest.mark.needs_run
def test_forward_rejects_wrong_tensor_shapes() -> None:
    pytest.importorskip("torch")
    torch, _, _ = require_torch()
    model = build_sequence_model(
        "gru",
        input_channels=3,
        num_targets=1,
        horizons=(1, 3),
        target_feature_dim=2,
        params=SMALL_PARAMS["gru"],
    )
    with pytest.raises(SequenceError, match="expected input"):
        model(torch.zeros(2, 4, 4), torch.zeros(2, 2, 2))
    with pytest.raises(SequenceError, match="target_features must have shape"):
        model(torch.zeros(2, 4, 3), torch.zeros(2, 3, 2))
    with pytest.raises(SequenceError, match="expected 2 target features"):
        model(torch.zeros(2, 4, 3), torch.zeros(2, 2, 3))
