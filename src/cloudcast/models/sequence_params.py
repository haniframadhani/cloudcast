"""Pure-Python validation of sequence-model architecture parameters.

Kept separate from the PyTorch module so config loading and default tests work
without the optional ``torch`` extra installed.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

SEQUENCE_MODELS = ("gru", "lstm", "tcn", "transformer", "dlinear")
OUTPUT_MODES = ("sigmoid", "clip")
LOSSES = ("l1", "huber", "mse", "pinball")

# Defaults for the architecture-specific ``params`` mapping.
SHARED_PARAM_DEFAULTS: dict[str, Any] = {
    "dropout": 0.1,
    "head_hidden": 64,
    "horizon_embedding": 8,
}
ARCH_PARAM_DEFAULTS: dict[str, dict[str, Any]] = {
    "gru": {"hidden_size": 64, "num_layers": 1},
    "lstm": {"hidden_size": 64, "num_layers": 1},
    "tcn": {"hidden_size": 64, "num_levels": 4, "kernel_size": 3},
    "transformer": {
        "d_model": 48,
        "nhead": 4,
        "num_layers": 2,
        "dim_feedforward": 96,
    },
    "dlinear": {"hidden_size": 64, "moving_avg": 25},
}
_INT_PARAMS = {
    "hidden_size",
    "num_layers",
    "num_levels",
    "kernel_size",
    "head_hidden",
    "horizon_embedding",
    "d_model",
    "nhead",
    "dim_feedforward",
    "moving_avg",
}
_FLOAT_PARAMS = {"dropout"}


def resolve_architecture_params(model: str, params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate and fill defaults for one sequence architecture's ``params``."""
    if model not in SEQUENCE_MODELS:
        raise ValueError(f"model must be one of {list(SEQUENCE_MODELS)}, got {model!r}")
    supplied = dict(params or {})
    defaults = {**SHARED_PARAM_DEFAULTS, **ARCH_PARAM_DEFAULTS[model]}
    unknown = sorted(set(supplied) - set(defaults))
    if unknown:
        raise ValueError(
            f"{model}: unknown architecture parameter(s) {unknown}; allowed: {sorted(defaults)}"
        )
    resolved = {**defaults, **supplied}
    for key in _INT_PARAMS & set(resolved):
        value = resolved[key]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{model}: params.{key} must be an integer, got {value!r}")
        if value < 1:
            raise ValueError(f"{model}: params.{key} must be >= 1, got {value}")
    for key in _FLOAT_PARAMS & set(resolved):
        value = resolved[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{model}: params.{key} must be a number, got {value!r}")
        if not 0.0 <= float(value) < 1.0:
            raise ValueError(f"{model}: params.{key} must be in [0, 1), got {value!r}")
        resolved[key] = float(value)
    if model == "transformer" and resolved["d_model"] % resolved["nhead"] != 0:
        raise ValueError(
            "transformer: d_model must be divisible by nhead "
            f"({resolved['d_model']} vs {resolved['nhead']})"
        )
    if model == "dlinear" and resolved["moving_avg"] % 2 == 0:
        raise ValueError(f"dlinear: params.moving_avg must be odd, got {resolved['moving_avg']}")
    return resolved
