"""Pickle-free training checkpoints (TASKS.md T5.5a).

Each checkpoint directory holds ``weights.safetensors``, optionally
``optimizer.safetensors`` and ``checkpoint.json`` (epoch, optimizer layout,
scheduler state, best-validation bookkeeping, history and RNG state). Nothing is
serialised with ``torch.save``/pickle, and every listed file carries a SHA-256.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from cloudcast.models.sequence import require_safetensors, require_torch

CHECKPOINT_VERSION = 1
CHECKPOINT_FILE = "checkpoint.json"
WEIGHTS_FILE = "weights.safetensors"
OPTIMIZER_FILE = "optimizer.safetensors"


class CheckpointError(ValueError):
    """A checkpoint is missing, corrupt or cannot be restored."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def capture_rng_state() -> dict[str, Any]:
    """Snapshot Python, NumPy and PyTorch RNG state without pickle."""
    torch, _, _ = require_torch()
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    state: dict[str, Any] = {
        "python": {
            "version": int(python_state[0]),
            "state": [int(item) for item in python_state[1]],
            "gauss": python_state[2],
        },
        "numpy": {
            "kind": str(numpy_state[0]),
            "keys": [int(item) for item in numpy_state[1]],
            "pos": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached": float(numpy_state[4]),
        },
        "torch": torch.get_rng_state().cpu().numpy().tobytes().hex(),
    }
    if torch.cuda.is_available():
        state["cuda"] = [
            item.cpu().numpy().tobytes().hex() for item in torch.cuda.get_rng_state_all()
        ]
    return state


def restore_rng_state(state: dict[str, Any] | None) -> None:
    """Restore RNG state captured by :func:`capture_rng_state`."""
    if not state:
        return
    torch, _, _ = require_torch()
    python_state = state.get("python")
    if python_state:
        random.setstate(
            (
                int(python_state["version"]),
                tuple(int(item) for item in python_state["state"]),
                python_state.get("gauss"),
            )
        )
    numpy_state = state.get("numpy")
    if numpy_state:
        np.random.set_state(
            (
                str(numpy_state["kind"]),
                np.asarray(numpy_state["keys"], dtype=np.uint32),
                int(numpy_state["pos"]),
                int(numpy_state["has_gauss"]),
                float(numpy_state["cached"]),
            )
        )
    torch_hex = state.get("torch")
    if torch_hex:
        buffer = bytearray.fromhex(str(torch_hex))
        tensor = torch.frombuffer(buffer, dtype=torch.uint8).clone()
        torch.set_rng_state(tensor)
    cuda_states = state.get("cuda")
    if cuda_states and torch.cuda.is_available():
        restored = []
        for hex_state in cuda_states:
            buffer = bytearray.fromhex(str(hex_state))
            restored.append(torch.frombuffer(buffer, dtype=torch.uint8).clone())
        torch.cuda.set_rng_state_all(restored)


def _serialize_optimizer(optimizer: Any, st: Any, path: Path) -> dict[str, Any] | None:
    torch, _, _ = require_torch()
    state_dict = optimizer.state_dict()
    tensors: dict[str, Any] = {}
    meta: dict[str, Any] = {
        "param_groups": [
            {key: _to_jsonable(value) for key, value in group.items() if key != "params"}
            | {"params": [int(item) for item in group.get("params", [])]}
            for group in state_dict.get("param_groups", [])
        ],
        "state": {},
    }
    for param_id, entry in state_dict.get("state", {}).items():
        key_id = str(int(param_id))
        meta["state"][key_id] = {}
        for name, value in entry.items():
            if torch.is_tensor(value):
                tensor_key = f"p{int(param_id)}_{name}"
                tensors[tensor_key] = value.detach().cpu().contiguous()
                meta["state"][key_id][name] = {
                    "tensor": tensor_key,
                    "shape": [int(dim) for dim in value.shape],
                    "dtype": str(value.dtype),
                }
            else:
                meta["state"][key_id][name] = {"value": _to_jsonable(value)}
    if tensors:
        st.save_file(tensors, str(path))
        meta["file"] = path.name
    else:
        meta["file"] = None
    return meta


def _restore_optimizer(
    optimizer: Any,
    meta: dict[str, Any],
    path: Path,
    device: str,
) -> None:
    torch, _, _ = require_torch()
    state_dict: dict[str, Any] = {
        "state": {},
        "param_groups": [],
    }
    for group in meta.get("param_groups", []):
        restored_group = dict(group)
        restored_group["params"] = [int(item) for item in group.get("params", [])]
        state_dict["param_groups"].append(restored_group)

    file_name = meta.get("file")
    tensors: dict[str, Any] = {}
    if file_name:
        tensor_path = path / str(file_name)
        if not tensor_path.is_file():
            raise CheckpointError(f"missing optimizer checkpoint file: {tensor_path}")
        st = require_safetensors()
        tensors = st.load_file(str(tensor_path), device="cpu")

    for param_id, entry in (meta.get("state") or {}).items():
        restored_entry: dict[str, Any] = {}
        for name, spec in entry.items():
            if "tensor" in spec:
                if spec["tensor"] not in tensors:
                    raise CheckpointError(f"missing optimizer tensor {spec['tensor']!r}")
                restored_entry[name] = tensors[spec["tensor"]].to(device=device)
            else:
                restored_entry[name] = spec.get("value")
        state_dict["state"][int(param_id)] = restored_entry
    optimizer.load_state_dict(state_dict)
    # Some optimizer implementations keep tensors in the old device after
    # load_state_dict; move every tensor state to the model device explicitly.
    for entry in optimizer.state.values():
        for name, value in list(entry.items()):
            if torch.is_tensor(value):
                entry[name] = value.to(device=device)


def _finite_or_none(value: float | None) -> float | None:
    if value is None or not np.isfinite(value):
        return None
    return float(value)


def save_checkpoint(
    path: Path,
    model: Any,
    optimizer: Any | None = None,
    *,
    epoch: int,
    best_epoch: int | None = None,
    best_val_mae: float | None = None,
    best_val_loss: float | None = None,
    best_val_score: float | None = None,
    selection_metric: str | None = None,
    patience: int = 0,
    history: list[dict[str, Any]] | None = None,
    scheduler: Any | None = None,
    metadata: dict[str, Any] | None = None,
    rng_state: dict[str, Any] | None = None,
) -> Path:
    """Write one checkpoint directory; never uses pickle."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    st = require_safetensors()
    state_tensors = {
        name: tensor.detach().cpu().contiguous() for name, tensor in model.state_dict().items()
    }
    weights_path = path / WEIGHTS_FILE
    st.save_file(state_tensors, str(weights_path))

    files: dict[str, str] = {WEIGHTS_FILE: _sha256(weights_path)}
    optimizer_meta = None
    if optimizer is not None:
        optimizer_path = path / OPTIMIZER_FILE
        optimizer_meta = _serialize_optimizer(optimizer, st, optimizer_path)
        if optimizer_meta and optimizer_meta.get("file"):
            files[OPTIMIZER_FILE] = _sha256(optimizer_path)

    payload: dict[str, Any] = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "epoch": int(epoch),
        "best_epoch": None if best_epoch is None else int(best_epoch),
        "best_val_mae": _finite_or_none(best_val_mae),
        "best_val_loss": _finite_or_none(best_val_loss),
        "best_val_score": _finite_or_none(best_val_score),
        "selection_metric": selection_metric,
        "patience": int(patience),
        "history": _to_jsonable(list(history or [])),
        "scheduler_state": _to_jsonable(scheduler.state_dict() if scheduler is not None else None),
        "optimizer": optimizer_meta,
        "metadata": _to_jsonable(dict(metadata or {})),
        "rng": _to_jsonable(rng_state if rng_state is not None else capture_rng_state()),
        "files": files,
    }
    (path / CHECKPOINT_FILE).write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


def load_checkpoint(
    path: Path,
    model: Any | None = None,
    optimizer: Any | None = None,
    *,
    device: str = "cpu",
    restore_rng: bool = True,
    verify: bool = True,
) -> dict[str, Any]:
    """Verify and load a checkpoint; returns its JSON metadata.

    Weights are always read on CPU first (device-independent) and copied into
    the model/optimizer on ``device``. Caller restores scheduler/history from the
    returned payload if needed.
    """
    path = Path(path)
    checkpoint_path = path / CHECKPOINT_FILE
    if not checkpoint_path.is_file():
        raise CheckpointError(f"checkpoint not found: {checkpoint_path}")
    payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    if payload.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise CheckpointError(
            f"unsupported checkpoint_version {payload.get('checkpoint_version')!r}"
        )
    if verify:
        for name, expected in (payload.get("files") or {}).items():
            candidate = path / name
            if not candidate.is_file():
                raise CheckpointError(f"missing checkpoint file: {candidate}")
            if _sha256(candidate) != expected:
                raise CheckpointError(f"SHA-256 mismatch for {candidate}")

    st = require_safetensors()
    weights_path = path / WEIGHTS_FILE
    if not weights_path.is_file():
        raise CheckpointError(f"missing weights file: {weights_path}")
    state_dict = st.load_file(str(weights_path), device="cpu")
    if model is not None:
        model.load_state_dict(state_dict)
    if optimizer is not None and payload.get("optimizer"):
        _restore_optimizer(optimizer, payload["optimizer"], path, device)
    if restore_rng:
        restore_rng_state(payload.get("rng"))
    return payload
