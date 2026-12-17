"""Pickle-free checkpoint save/load, checksums and RNG restore (T5.5a)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cloudcast.models.checkpoint import (
    CHECKPOINT_FILE,
    CHECKPOINT_VERSION,
    OPTIMIZER_FILE,
    WEIGHTS_FILE,
    CheckpointError,
    capture_rng_state,
    load_checkpoint,
    restore_rng_state,
    save_checkpoint,
)


def _fake_checkpoint(directory: Path, payload: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / CHECKPOINT_FILE).write_text(json.dumps(payload), encoding="utf-8")
    return directory


def test_load_reports_missing_checkpoint(tmp_path: Path) -> None:
    with pytest.raises(CheckpointError, match="not found"):
        load_checkpoint(tmp_path / "missing")


def test_load_rejects_unsupported_version(tmp_path: Path) -> None:
    path = _fake_checkpoint(tmp_path / "ckpt", {"checkpoint_version": CHECKPOINT_VERSION + 1})
    with pytest.raises(CheckpointError, match="unsupported checkpoint_version"):
        load_checkpoint(path)


def test_save_checkpoint_accepts_sequence_training_fields() -> None:
    import inspect

    params = inspect.signature(save_checkpoint).parameters
    for name in (
        "epoch",
        "best_epoch",
        "best_val_mae",
        "best_val_loss",
        "best_val_score",
        "selection_metric",
        "patience",
        "history",
        "scheduler",
        "metadata",
        "rng_state",
    ):
        assert name in params


def test_load_detects_missing_file_and_checksum_mismatch(tmp_path: Path) -> None:
    directory = tmp_path / "ckpt"
    missing = _fake_checkpoint(
        directory,
        {
            "checkpoint_version": CHECKPOINT_VERSION,
            "files": {WEIGHTS_FILE: "deadbeef"},
        },
    )
    with pytest.raises(CheckpointError, match="missing checkpoint file"):
        load_checkpoint(missing)

    (directory / WEIGHTS_FILE).write_bytes(b"not the weights")
    with pytest.raises(CheckpointError, match="SHA-256 mismatch"):
        load_checkpoint(directory)


@pytest.mark.needs_run
def test_checkpoint_round_trip_restores_weights_and_optimizer(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    torch, _, _ = require_torch_for_test()
    from cloudcast.models.sequence import build_sequence_model

    torch.manual_seed(0)
    model = build_sequence_model(
        "gru",
        input_channels=2,
        num_targets=1,
        horizons=(1, 3),
        target_feature_dim=1,
        params={"hidden_size": 4, "head_hidden": 4, "horizon_embedding": 2},
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x = torch.randn(2, 4, 2)
    tf = torch.randn(2, 2, 1)
    y = 100.0 * torch.rand(2, 1, 2)
    mask = torch.ones(2, 1, 2, dtype=torch.bool)
    loss = ((model(x, tf) - y).abs() * mask).sum() / mask.sum()
    loss.backward()
    optimizer.step()

    path = save_checkpoint(
        tmp_path / "last",
        model,
        optimizer,
        epoch=3,
        best_epoch=2,
        best_val_mae=4.25,
        best_val_loss=3.75,
        best_val_score=3.75,
        selection_metric="val_loss",
        patience=1,
        history=[{"epoch": 3, "val_mae": 4.5}],
    )
    assert (path / WEIGHTS_FILE).is_file()
    assert (path / OPTIMIZER_FILE).is_file()
    assert (path / CHECKPOINT_FILE).is_file()
    assert not list(path.glob("*.pt")) and not list(path.glob("*.pkl"))

    reloaded = build_sequence_model(
        "gru",
        input_channels=2,
        num_targets=1,
        horizons=(1, 3),
        target_feature_dim=1,
        params={"hidden_size": 4, "head_hidden": 4, "horizon_embedding": 2},
    )
    reloaded_optimizer = torch.optim.AdamW(reloaded.parameters(), lr=1e-2)
    payload = load_checkpoint(
        path,
        reloaded,
        reloaded_optimizer,
        device="cpu",
        restore_rng=False,
    )
    assert payload["epoch"] == 3
    assert payload["best_epoch"] == 2
    assert payload["best_val_mae"] == pytest.approx(4.25)
    assert payload["best_val_loss"] == pytest.approx(3.75)
    assert payload["best_val_score"] == pytest.approx(3.75)
    assert payload["selection_metric"] == "val_loss"
    assert payload["patience"] == 1
    assert payload["history"] == [{"epoch": 3, "val_mae": 4.5}]
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor.cpu(), reloaded.state_dict()[name].cpu())
    assert reloaded_optimizer.state_dict()["state"]

    reloaded.eval()
    model.eval()
    with torch.no_grad():
        assert torch.allclose(model(x, tf), reloaded(x, tf), atol=1e-6)


@pytest.mark.needs_run
def test_checkpoint_detects_weight_corruption(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    torch, _, _ = require_torch_for_test()
    from cloudcast.models.sequence import build_sequence_model

    model = build_sequence_model(
        "gru",
        input_channels=2,
        num_targets=1,
        horizons=(1,),
        target_feature_dim=1,
        params={"hidden_size": 4, "head_hidden": 4, "horizon_embedding": 2},
    )
    path = save_checkpoint(tmp_path / "ckpt", model, epoch=0)
    (path / WEIGHTS_FILE).write_bytes(b"corrupted")
    with pytest.raises(CheckpointError, match="SHA-256 mismatch"):
        load_checkpoint(path)


@pytest.mark.needs_run
def test_rng_state_round_trip_is_pickle_free() -> None:
    pytest.importorskip("torch")
    torch, _, _ = require_torch_for_test()
    state = capture_rng_state()
    assert isinstance(state["torch"], str)
    first = (float(torch.rand(1)), float(np.random.rand()), __import__("random").random())
    restore_rng_state(json.loads(json.dumps(state)))
    second = (float(torch.rand(1)), float(np.random.rand()), __import__("random").random())
    assert first == second


@pytest.mark.needs_run
def test_gpu_checkpoint_loads_on_cpu_with_matching_outputs(tmp_path: Path) -> None:
    """T5.5b: weights trained/saved on GPU load and match on CPU."""
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    torch, _, _ = require_torch_for_test()
    if not torch.cuda.is_available():
        pytest.skip("no GPU/ROCm visible to PyTorch")
    from cloudcast.models.sequence import build_sequence_model

    torch.manual_seed(0)
    model = build_sequence_model(
        "gru",
        input_channels=2,
        num_targets=1,
        horizons=(1, 3),
        target_feature_dim=1,
        params={"hidden_size": 4, "head_hidden": 4, "horizon_embedding": 2},
    )
    model.to(device="cuda")
    x = torch.randn(2, 4, 2, device="cuda")
    tf = torch.randn(2, 2, 1, device="cuda")
    with torch.no_grad():
        gpu_prediction = model.predict_percent(x, tf).cpu()

    path = save_checkpoint(tmp_path / "ckpt", model, epoch=0, rng_state={})

    cpu_model = build_sequence_model(
        "gru",
        input_channels=2,
        num_targets=1,
        horizons=(1, 3),
        target_feature_dim=1,
        params={"hidden_size": 4, "head_hidden": 4, "horizon_embedding": 2},
    )
    load_checkpoint(path, cpu_model, device="cpu", restore_rng=False)
    cpu_model.eval()
    with torch.no_grad():
        cpu_prediction = cpu_model.predict_percent(x.cpu(), tf.cpu())
    assert torch.allclose(gpu_prediction, cpu_prediction, atol=1e-4)


def require_torch_for_test():
    from cloudcast.models.sequence import require_torch

    return require_torch()
