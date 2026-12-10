"""Device selection used by every PyTorch code path (AGENTS.md rule 9).

AMD GPUs under ROCm are exposed by PyTorch through the ``cuda`` name (HIP), so
this module returns ``"cuda"`` for them too. It never imports torch at module
level, so the CPU-only and inference-only paths stay torch-free.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

LOG = logging.getLogger(__name__)

DEVICES = ("auto", "cpu", "gpu")


class DeviceError(RuntimeError):
    """The requested device cannot be used on this machine."""


def _torch():
    try:
        import torch
    except ImportError:  # CPU-only install without the optional torch extra
        return None
    return torch


def _requested(cfg: Mapping[str, Any] | str | None) -> str:
    if cfg is None:
        return "auto"
    if isinstance(cfg, str):
        return cfg
    if isinstance(cfg, Mapping):
        return str(cfg.get("device", "auto"))
    return str(getattr(cfg, "device", "auto"))


def get_device(cfg: Mapping[str, Any] | str | None = None) -> str:
    """Return ``"cpu"`` or ``"cuda"`` for ``device: auto|cpu|gpu``.

    ``cfg`` may be a config mapping, a device string, or an object with a
    ``device`` attribute. ``auto`` falls back to CPU when torch is missing.
    """
    requested = _requested(cfg)
    if requested not in DEVICES:
        raise DeviceError(f"device must be one of {DEVICES}, got {requested!r}")

    if requested == "cpu":
        return "cpu"

    torch = _torch()
    if torch is None:
        if requested == "gpu":
            raise DeviceError(
                "device: gpu requested but PyTorch is not installed. "
                "Install the CPU wheel or the ROCm wheel, or set device: cpu."
            )
        LOG.info("PyTorch not installed; using cpu")
        return "cpu"

    available = bool(torch.cuda.is_available())
    if not available:
        if requested == "gpu":
            raise DeviceError(
                "device: gpu requested but torch.cuda.is_available() is False. "
                "Check the ROCm/CUDA install or set device: cpu."
            )
        LOG.info("No GPU visible to PyTorch; using cpu")
        return "cpu"

    backend = "ROCm" if getattr(torch.version, "hip", None) else "CUDA"
    name = torch.cuda.get_device_name(0)
    LOG.info("Using %s GPU via PyTorch (%s backend)", name, backend)
    return "cuda"
