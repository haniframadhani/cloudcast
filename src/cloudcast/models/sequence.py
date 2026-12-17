"""PyTorch sequence encoders with a multi-horizon head (TASKS.md T5.2-T5.4, T5.7).

All architectures consume a window ending at the issue time ``t0`` (times <=
``t0`` only) and emit one forecast per target and horizon. Deterministic
target-time calendar/solar features are concatenated per horizon, so no
target-time weather variable is read (DATA_SPEC.md §5, AGENTS.md rule 1).

PyTorch is optional and imported lazily, so config validation and default tests
work on a CPU-only install without the ``dl`` extra.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from cloudcast.models.dependencies import MissingDependencyError
from cloudcast.models.sequence_params import (
    LOSSES,
    OUTPUT_MODES,
    SEQUENCE_MODELS,
    resolve_architecture_params,
)

__all__ = [
    "LOSSES",
    "OUTPUT_MODES",
    "SEQUENCE_MODELS",
    "SequenceError",
    "build_sequence_model",
    "count_parameters",
    "masked_loss",
    "require_safetensors",
    "require_torch",
    "resolve_architecture_params",
]


class SequenceError(ValueError):
    """A sequence model request or input tensor is invalid."""


def require_torch():
    """Import and return ``(torch, nn, F)`` or raise a clear dependency error."""
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise MissingDependencyError(
            "PyTorch is required for sequence models; install the CPU wheel or the "
            'ROCm wheel plus `pip install -e ".[dl]"` (README "Install").'
        ) from exc
    return torch, nn, F


def require_safetensors():
    """Import and return ``safetensors.torch`` or raise a clear dependency error."""
    try:
        import safetensors.torch as st
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise MissingDependencyError(
            "safetensors is required to save/load sequence weights; "
            'install it with `pip install -e ".[inference]"` or `".[dl]"`.'
        ) from exc
    return st


_CLASSES: tuple[Any, ...] | None = None


def _model_classes() -> tuple[Any, ...]:
    """Define the torch ``nn.Module`` classes once, only when torch is available."""
    global _CLASSES
    if _CLASSES is not None:
        return _CLASSES
    torch, nn, F = require_torch()

    class TCNBlock(nn.Module):
        def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float):
            super().__init__()
            pad = (kernel_size - 1) * dilation
            self.pad = pad
            self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation, padding=0)
            self.conv2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation, padding=0)
            self.norm1 = nn.GroupNorm(1, channels)
            self.norm2 = nn.GroupNorm(1, channels)
            self.dropout = nn.Dropout(dropout)

        def _causal(self, x):
            return F.pad(x, (self.pad, 0))

        def forward(self, x):
            residual = x
            h = self.conv1(self._causal(x))
            h = self.norm1(h)
            h = F.gelu(h)
            h = self.dropout(h)
            h = self.conv2(self._causal(h))
            h = self.norm2(h)
            h = F.gelu(h)
            h = self.dropout(h)
            return residual + h

    class TCNEncoder(nn.Module):
        def __init__(
            self,
            input_channels: int,
            hidden_size: int,
            num_levels: int,
            kernel_size: int,
            dropout: float,
        ):
            super().__init__()
            self.input_proj = nn.Conv1d(input_channels, hidden_size, kernel_size=1)
            self.blocks = nn.ModuleList(
                [
                    TCNBlock(hidden_size, kernel_size, 2**level, dropout)
                    for level in range(num_levels)
                ]
            )

        def forward(self, x):  # x: (batch, seq, channels)
            h = x.transpose(1, 2)
            h = self.input_proj(h)
            for block in self.blocks:
                h = block(h)
            return h[:, :, -1]

    class SequenceForecaster(nn.Module):
        def __init__(
            self,
            model_kind: str,
            input_channels: int,
            num_targets: int,
            horizons: Sequence[int],
            target_feature_dim: int,
            params: dict[str, Any],
            output_mode: str,
            quantile_levels: Sequence[float] = (),
        ):
            super().__init__()
            if output_mode not in OUTPUT_MODES:
                raise SequenceError(f"output_mode must be one of {list(OUTPUT_MODES)}")
            if not horizons:
                raise SequenceError("horizons must be non-empty")
            self.model_kind = model_kind
            self.input_channels = int(input_channels)
            self.num_targets = int(num_targets)
            self.horizons = tuple(int(h) for h in horizons)
            self.target_feature_dim = int(target_feature_dim)
            self.output_mode = output_mode
            self.quantile_levels = tuple(float(level) for level in quantile_levels)
            self.num_quantiles = len(self.quantile_levels) if self.quantile_levels else 1
            self.arch_params = dict(params)
            dropout = float(params["dropout"])

            if model_kind in ("gru", "lstm"):
                cell = nn.GRU if model_kind == "gru" else nn.LSTM
                self.encoder = cell(
                    input_size=self.input_channels,
                    hidden_size=int(params["hidden_size"]),
                    num_layers=int(params["num_layers"]),
                    batch_first=True,
                    dropout=dropout if int(params["num_layers"]) > 1 else 0.0,
                )
                context_dim = int(params["hidden_size"])
            elif model_kind == "tcn":
                self.encoder = TCNEncoder(
                    self.input_channels,
                    int(params["hidden_size"]),
                    int(params["num_levels"]),
                    int(params["kernel_size"]),
                    dropout,
                )
                context_dim = int(params["hidden_size"])
            elif model_kind == "transformer":
                d_model = int(params["d_model"])
                self.input_proj = nn.Linear(self.input_channels, d_model)
                self.encoder = nn.TransformerEncoder(
                    nn.TransformerEncoderLayer(
                        d_model=d_model,
                        nhead=int(params["nhead"]),
                        dim_feedforward=int(params["dim_feedforward"]),
                        dropout=dropout,
                        activation="gelu",
                        batch_first=True,
                    ),
                    num_layers=int(params["num_layers"]),
                )
                context_dim = d_model
            else:  # pragma: no cover - guarded by resolve_architecture_params
                raise SequenceError(f"unknown model kind {model_kind!r}")

            embed_dim = int(params["horizon_embedding"])
            self.horizon_embedding = nn.Embedding(len(self.horizons), embed_dim)
            self.register_buffer("horizon_ids", torch.arange(len(self.horizons)))
            head_in = context_dim + self.target_feature_dim + embed_dim
            head_hidden = int(params["head_hidden"])
            self.head = nn.Sequential(
                nn.Linear(head_in, head_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(head_hidden, self.num_targets * self.num_quantiles),
            )

        def _positional_encoding(self, length: int, dim: int, device, dtype):
            position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
            div = torch.exp(
                torch.arange(0, dim, 2, device=device, dtype=torch.float32)
                * (-np.log(10000.0) / dim)
            )
            pe = torch.zeros(length, dim, device=device, dtype=torch.float32)
            pe[:, 0::2] = torch.sin(position * div)
            if dim > 1:
                pe[:, 1::2] = torch.cos(position * div[: dim // 2])
            return pe.to(dtype=dtype)

        def _encode(self, x):
            if self.model_kind == "gru":
                _, hidden = self.encoder(x)
                return hidden[-1]
            if self.model_kind == "lstm":
                _, (hidden, _) = self.encoder(x)
                return hidden[-1]
            if self.model_kind == "tcn":
                return self.encoder(x)
            projected = self.input_proj(x)
            pe = self._positional_encoding(
                x.shape[1], projected.shape[-1], x.device, projected.dtype
            )
            encoded = self.encoder(projected + pe.unsqueeze(0))
            return encoded[:, -1, :]

        def forward(self, x, target_features):
            """Return forecasts in percent.

            Shape is ``(batch, targets, horizons)`` for point models and
            ``(batch, targets, horizons, num_quantiles)`` when ``quantile_levels``
            are configured. For ``output_mode == "clip"`` values are unbounded
            during training and clipped to [0, 100] by :meth:`predict_percent`/
            the bundle at inference. For ``output_mode == "sigmoid"`` the head
            output is ``100 * sigmoid``.
            """
            if x.ndim != 3 or x.shape[-1] != self.input_channels:
                raise SequenceError(
                    f"expected input (batch, window, {self.input_channels}), got {tuple(x.shape)}"
                )
            if target_features.ndim != 3 or target_features.shape[1] != len(self.horizons):
                raise SequenceError(
                    "target_features must have shape (batch, horizons, features), got "
                    f"{tuple(target_features.shape)}"
                )
            if target_features.shape[-1] != self.target_feature_dim:
                raise SequenceError(
                    f"expected {self.target_feature_dim} target features, "
                    f"got {target_features.shape[-1]}"
                )
            context = self._encode(x)
            batch = x.shape[0]
            expanded = context.unsqueeze(1).expand(batch, len(self.horizons), -1)
            horizon_emb = (
                self.horizon_embedding(self.horizon_ids).unsqueeze(0).expand(batch, -1, -1)
            )
            head_input = torch.cat(
                [expanded, target_features.to(dtype=context.dtype), horizon_emb], dim=-1
            )
            raw = self.head(head_input).view(
                batch, len(self.horizons), self.num_targets, self.num_quantiles
            )
            out = raw.permute(0, 2, 1, 3)
            if not self.quantile_levels:
                out = out.squeeze(-1)
            if self.output_mode == "sigmoid":
                out = 100.0 * torch.sigmoid(out)
            return out

        def predict_percent(self, x, target_features):
            """Forward pass clipped to [0, 100]; quantiles are sorted ascending."""
            out = self.forward(x, target_features).clamp(0.0, 100.0)
            if self.quantile_levels:
                out, _ = torch.sort(out, dim=-1)
            return out

    _CLASSES = (SequenceForecaster,)
    return _CLASSES


def _validate_quantile_levels(quantile_levels: Sequence[float] | None) -> tuple[float, ...]:
    levels = tuple(float(level) for level in (quantile_levels or ()))
    if not levels:
        return ()
    if any(level <= 0.0 or level >= 1.0 for level in levels):
        raise SequenceError(f"quantile_levels must lie strictly inside (0, 1), got {levels}")
    if any(right <= left for left, right in zip(levels, levels[1:], strict=False)):
        raise SequenceError(f"quantile_levels must be strictly increasing, got {levels}")
    if not any(abs(level - 0.5) <= 1e-9 for level in levels):
        raise SequenceError("quantile_levels must include 0.5 for the point forecast")
    return levels


def build_sequence_model(
    model_kind: str,
    *,
    input_channels: int,
    num_targets: int,
    horizons: Sequence[int],
    target_feature_dim: int,
    params: dict[str, Any] | None = None,
    output_mode: str = "sigmoid",
    quantile_levels: Sequence[float] | None = None,
) -> Any:
    """Build one sequence forecaster from a validated config."""
    resolved = resolve_architecture_params(model_kind, params)
    if output_mode not in OUTPUT_MODES:
        raise SequenceError(f"output must be one of {list(OUTPUT_MODES)}, got {output_mode!r}")
    if input_channels < 1 or num_targets < 1:
        raise SequenceError("input_channels and num_targets must be >= 1")
    if target_feature_dim < 0:
        raise SequenceError("target_feature_dim must be >= 0")
    levels = _validate_quantile_levels(quantile_levels)
    (cls,) = _model_classes()
    return cls(
        model_kind=model_kind,
        input_channels=input_channels,
        num_targets=num_targets,
        horizons=horizons,
        target_feature_dim=target_feature_dim,
        params=resolved,
        output_mode=output_mode,
        quantile_levels=levels,
    )


def count_parameters(model: Any) -> int:
    """Number of trainable parameters (builder aid for logs/config checks)."""
    return int(
        sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    )


def masked_loss(
    prediction: Any,
    target: Any,
    mask: Any,
    *,
    loss: str = "l1",
    huber_delta: float = 1.0,
    quantile_levels: Sequence[float] | None = None,
) -> Any:
    """Masked regression/quantile loss in percent units.

    For point losses, ``prediction``/``target`` have shape
    ``(batch, targets, horizons)``. For ``loss="pinball"`` predictions have
    shape ``(batch, targets, horizons, Q)`` with ``quantile_levels`` of length
    ``Q``; 3-D targets/masks are expanded along the quantile axis. ``mask`` is
    boolean and selects rows with a finite observed label inside the split.
    Returns a scalar tensor (0 when the batch has no labels).
    """
    torch, _, F = require_torch()
    if loss not in LOSSES:
        raise SequenceError(f"loss must be one of {list(LOSSES)}, got {loss!r}")
    if loss == "pinball":
        levels = _validate_quantile_levels(quantile_levels)
        if not levels:
            raise SequenceError("loss: pinball requires quantile_levels")
        if prediction.ndim != 4 or prediction.shape[-1] != len(levels):
            raise SequenceError(
                "pinball loss expects prediction of shape (batch, targets, horizons, "
                f"{len(levels)}), got {tuple(prediction.shape)}"
            )
        if target.ndim == 3:
            target = target.unsqueeze(-1).expand_as(prediction)
        if mask.ndim == 3:
            mask = mask.unsqueeze(-1).expand_as(prediction)
        if target.shape != prediction.shape or mask.shape != prediction.shape:
            raise SequenceError("target and mask must align with prediction for pinball loss")
        q = torch.as_tensor(levels, dtype=prediction.dtype, device=prediction.device)
        q = q.view(1, 1, 1, -1)
        diff = target.to(dtype=prediction.dtype) - prediction
        elementwise = torch.maximum(q * diff, (q - 1.0) * diff)
        mask_f = mask.to(dtype=prediction.dtype)
        total = (elementwise * mask_f).sum()
        count = mask_f.sum()
        if float(count.detach().cpu()) == 0.0:
            return prediction.sum() * 0.0
        return total / count
    if quantile_levels:
        raise SequenceError("quantile_levels require loss: pinball")
    mask_f = mask.to(dtype=prediction.dtype)
    if loss == "l1":
        elementwise = F.l1_loss(prediction, target, reduction="none")
    elif loss == "mse":
        elementwise = F.mse_loss(prediction, target, reduction="none")
    else:
        if huber_delta <= 0:
            raise SequenceError("huber_delta must be > 0")
        elementwise = F.huber_loss(prediction, target, reduction="none", delta=float(huber_delta))
    total = (elementwise * mask_f).sum()
    count = mask_f.sum()
    if float(count.detach().cpu()) == 0.0:
        return prediction.sum() * 0.0
    return total / count
