"""ONNX export and torch-free inference for sequence models (TASKS.md T8.1b).

PyTorch is used only to build/load weights and to export ``model.onnx``; the
inference runtime uses ``onnxruntime`` (CPU) and NumPy, so a bundle exported on
one OS/device can be served on another without PyTorch installed.  Normalisation
is applied with the bundle's NumPy ``WindowScaler`` before calling the ONNX
session, keeping scaler operations out of the exported graph.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from cloudcast.features.windows import WindowScaler
from cloudcast.models.dependencies import MissingDependencyError

ONNX_FILE = "model.onnx"
ONNX_INPUT_X = "x"
ONNX_INPUT_TARGET_FEATURES = "target_features"
ONNX_OUTPUT = "output"
DEFAULT_OPSET = 17
PARITY_ATOL = 1e-3
PARITY_RTOL = 1e-3


class SequenceOnnxError(ValueError):
    """ONNX export or parity validation failed."""


def require_onnx():
    """Import and return the ``onnx`` package or raise a clear dependency error."""
    try:
        import onnx
    except ImportError as exc:  # pragma: no cover - optional extra
        raise MissingDependencyError(
            "onnx is required to export sequence models; "
            'install it with `pip install -e ".[inference]"`.'
        ) from exc
    return onnx


def require_onnxscript():
    """Import and return ``onnxscript`` or raise a clear dependency error."""
    try:
        import onnxscript
    except ImportError as exc:  # pragma: no cover - optional extra
        raise MissingDependencyError(
            "onnxscript is required for ONNX export with recent PyTorch; "
            'install it with `pip install -e ".[inference]"`.'
        ) from exc
    return onnxscript


def require_onnxruntime():
    """Import and return ``onnxruntime`` or raise a clear dependency error."""
    try:
        import onnxruntime
    except ImportError as exc:  # pragma: no cover - optional extra
        raise MissingDependencyError(
            "onnxruntime is required for ONNX inference; "
            'install it with `pip install -e ".[inference]"`.'
        ) from exc
    return onnxruntime


def _ordered_ranges(
    target_names: Sequence[str],
    target_ranges: dict[str, Sequence[float]] | None,
) -> tuple[tuple[float, float], ...]:
    if target_ranges is None:
        supplied: dict[str, Sequence[float]] = {}
    elif isinstance(target_ranges, dict):
        supplied = target_ranges
    else:
        raise SequenceOnnxError(
            f"target_ranges must be a mapping of target name to [low, high], got {target_ranges!r}"
        )
    ranges: list[tuple[float, float]] = []
    for name in target_names:
        bounds = supplied.get(name, (0.0, 100.0))
        low, high = float(bounds[0]), float(bounds[1])
        if not np.isfinite(low) or not np.isfinite(high) or not low < high:
            raise SequenceOnnxError(f"invalid target range for {name!r}: {bounds!r}")
        ranges.append((low, high))
    return tuple(ranges)


class OnnxSequenceRuntime:
    """Run an exported sequence ONNX graph with NumPy (no PyTorch import)."""

    def __init__(
        self,
        session: Any,
        *,
        scaler: WindowScaler,
        window_h: int,
        channel_names: Sequence[str],
        target_feature_names: Sequence[str],
        target_names: Sequence[str],
        horizons: Sequence[int],
        quantile_levels: Sequence[float] = (),
        target_ranges: dict[str, Sequence[float]] | None = None,
        target_feature_scaler: WindowScaler | None = None,
    ) -> None:
        self.session = session
        self.scaler = scaler
        self.window_h = int(window_h)
        self.channel_names = tuple(str(name) for name in channel_names)
        self.target_feature_names = tuple(str(name) for name in target_feature_names)
        self.target_names = tuple(str(name) for name in target_names)
        self.horizons = tuple(int(h) for h in horizons)
        self.quantile_levels = tuple(float(level) for level in quantile_levels)
        self.target_ranges = _ordered_ranges(self.target_names, target_ranges)
        self.target_feature_scaler = target_feature_scaler
        if len(self.channel_names) != len(self.scaler.channel_names):
            raise SequenceOnnxError("scaler channel count does not match bundle channels")
        if (
            self.target_feature_scaler is not None
            and self.target_feature_scaler.channel_names != self.target_feature_names
        ):
            raise SequenceOnnxError(
                "target-feature scaler order does not match target feature names"
            )
        self._x_input, self._tf_input = self._resolve_inputs(session)
        outputs = session.get_outputs()
        if not outputs:
            raise SequenceOnnxError("ONNX model has no outputs")
        self._output_name = str(outputs[0].name)

    @staticmethod
    def _resolve_inputs(session: Any) -> tuple[str, str]:
        names = [str(item.name) for item in session.get_inputs()]
        if ONNX_INPUT_X in names and ONNX_INPUT_TARGET_FEATURES in names:
            return ONNX_INPUT_X, ONNX_INPUT_TARGET_FEATURES
        if len(names) != 2:
            raise SequenceOnnxError(
                f"ONNX model must expose inputs 'x' and 'target_features', got {names}"
            )
        return names[0], names[1]

    def predict(self, windows_raw: Any, target_features: Any) -> np.ndarray:
        """Predict clipped percent values with shape ``(batch, targets, horizons[, Q])``."""
        raw = np.asarray(windows_raw, dtype=np.float32)
        if raw.ndim == 2:
            raw = raw[None, ...]
        if raw.ndim != 3 or raw.shape[1:] != (self.window_h, len(self.channel_names)):
            raise SequenceOnnxError(
                f"expected windows (batch, {self.window_h}, {len(self.channel_names)}), "
                f"got {raw.shape}"
            )
        tf = np.asarray(target_features, dtype=np.float32)
        if tf.ndim == 2:
            tf = tf[None, ...]
        if tf.shape[1:] != (len(self.horizons), len(self.target_feature_names)):
            raise SequenceOnnxError(
                "target features must have shape "
                f"(batch, {len(self.horizons)}, {len(self.target_feature_names)}), "
                f"got {tf.shape}"
            )
        batch, window_h, channels = raw.shape
        if tf.shape[0] != batch:
            raise SequenceOnnxError(
                f"windows and target features batch mismatch: {batch} vs {tf.shape[0]}"
            )
        expected_shape = (batch, len(self.target_names), len(self.horizons))
        if self.quantile_levels:
            expected_shape += (len(self.quantile_levels),)
        if batch == 0:
            return np.zeros(expected_shape, dtype=np.float64)
        normalized = self.scaler.transform(raw.reshape(batch * window_h, channels))
        normalized = np.ascontiguousarray(
            normalized.reshape(batch, window_h, channels), dtype=np.float32
        )
        if self.target_feature_scaler is not None:
            scaled_tf = self.target_feature_scaler.transform(
                tf.reshape(-1, len(self.target_feature_names))
            ).reshape(tf.shape)
            tf = np.ascontiguousarray(scaled_tf, dtype=np.float32)
        result = self.session.run(
            [self._output_name],
            {
                self._x_input: normalized,
                self._tf_input: np.ascontiguousarray(tf, dtype=np.float32),
            },
        )[0]
        values = np.asarray(result, dtype=np.float64)
        if values.shape != expected_shape:
            raise SequenceOnnxError(
                f"ONNX output shape {values.shape} does not match expected {expected_shape}"
            )
        shape = (1, len(self.target_names)) + (1,) * (values.ndim - 2)
        low = np.asarray([bounds[0] for bounds in self.target_ranges], dtype=np.float64).reshape(
            shape
        )
        high = np.asarray([bounds[1] for bounds in self.target_ranges], dtype=np.float64).reshape(
            shape
        )
        values = np.minimum(np.maximum(values, low), high)
        if self.quantile_levels:
            values = np.sort(values, axis=-1)
        return values


def load_onnx_runtime(
    path: Path,
    *,
    scaler: WindowScaler,
    window_h: int,
    channel_names: Sequence[str],
    target_feature_names: Sequence[str],
    target_names: Sequence[str],
    horizons: Sequence[int],
    quantile_levels: Sequence[float] = (),
    target_ranges: dict[str, Sequence[float]] | None = None,
    target_feature_scaler: WindowScaler | None = None,
) -> OnnxSequenceRuntime:
    """Create an ONNX Runtime CPU session for an exported ``model.onnx``."""
    path = Path(path)
    if not path.is_file():
        raise SequenceOnnxError(f"missing ONNX model file: {path}")
    ort = require_onnxruntime()
    try:
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    except Exception as exc:  # pragma: no cover - corrupt ONNX file
        raise SequenceOnnxError(f"failed to load ONNX model {path}: {exc}") from exc
    return OnnxSequenceRuntime(
        session,
        scaler=scaler,
        window_h=window_h,
        channel_names=channel_names,
        target_feature_names=target_feature_names,
        target_names=target_names,
        horizons=horizons,
        quantile_levels=quantile_levels,
        target_ranges=target_ranges,
        target_feature_scaler=target_feature_scaler,
    )


def _export_wrapper(model: Any) -> Any:
    torch, nn, _ = _torch_components()

    class _ForwardWrapper(nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: Any, target_features: Any) -> Any:
            # Export the raw forward output; clipping and quantile sorting are
            # applied by the NumPy runtime exactly as predict_percent does.
            return self.inner.forward(x, target_features)

    del torch
    return _ForwardWrapper(model)


def _torch_components():
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:  # pragma: no cover - optional extra
        raise MissingDependencyError(
            "PyTorch is required to export sequence models; install the CPU wheel "
            'plus safetensors (`pip install -e ".[dl]"`).'
        ) from exc
    return torch, nn, torch.nn.functional


def _schedule_inputs(bundle: Any) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    channels = len(bundle.channel_names)
    windows = rng.normal(50.0, 20.0, size=(2, bundle.window_h, channels)).astype(np.float32)
    target_features = rng.normal(
        0.0, 1.0, size=(2, len(bundle.horizons), len(bundle.target_feature_names))
    )
    return windows, target_features.astype(np.float32)


def export_sequence_onnx(
    bundle: Any,
    path: Path,
    *,
    opset_version: int = DEFAULT_OPSET,
    parity_atol: float = PARITY_ATOL,
    parity_rtol: float = PARITY_RTOL,
) -> Path:
    """Export a loaded ``SequenceModelBundle`` to ONNX and verify parity.

    The model's raw ``forward`` output is exported.  Deterministic synthetic
    inputs are run through both ``bundle.predict`` (PyTorch) and the exported
    ``model.onnx`` via ``onnxruntime``; a parity mismatch fails the export.
    """
    if getattr(bundle, "model", None) is None:
        raise SequenceOnnxError("cannot export a bundle without an in-memory PyTorch model")
    torch, _, _ = _torch_components()
    require_onnx()
    require_onnxscript()
    require_onnxruntime()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch_model = bundle.model
    torch_model.eval()
    wrapper = _export_wrapper(torch_model)
    wrapper.eval()
    rng = np.random.default_rng(0)
    dummy_x = torch.from_numpy(
        rng.normal(
            0.0,
            1.0,
            size=(2, int(bundle.window_h), len(bundle.channel_names)),
        ).astype(np.float32)
    )
    dummy_tf = torch.from_numpy(
        rng.normal(
            0.0,
            1.0,
            size=(2, len(bundle.horizons), len(bundle.target_feature_names)),
        ).astype(np.float32)
    )
    try:
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                (dummy_x, dummy_tf),
                str(path),
                export_params=True,
                opset_version=int(opset_version),
                do_constant_folding=True,
                input_names=[ONNX_INPUT_X, ONNX_INPUT_TARGET_FEATURES],
                output_names=[ONNX_OUTPUT],
                dynamic_axes={
                    ONNX_INPUT_X: {0: "batch"},
                    ONNX_INPUT_TARGET_FEATURES: {0: "batch"},
                    ONNX_OUTPUT: {0: "batch"},
                },
            )
    except Exception as exc:
        if path.exists():
            path.unlink()
        raise SequenceOnnxError(f"ONNX export failed: {exc}") from exc

    checker = require_onnx()
    try:
        checker.checker.check_model(str(path))
    except Exception as exc:
        if path.exists():
            path.unlink()
        raise SequenceOnnxError(f"exported ONNX model failed validation: {exc}") from exc

    windows, target_features = _schedule_inputs(bundle)
    expected = bundle.predict(windows, target_features)
    runtime = load_onnx_runtime(
        path,
        scaler=bundle.scaler,
        window_h=bundle.window_h,
        channel_names=bundle.channel_names,
        target_feature_names=bundle.target_feature_names,
        target_names=bundle.target_names,
        horizons=bundle.horizons,
        quantile_levels=bundle.quantile_levels,
        target_ranges=bundle.target_ranges,
        target_feature_scaler=bundle.target_feature_scaler,
    )
    actual = runtime.predict(windows, target_features)
    max_error = (
        float(np.max(np.abs(np.asarray(expected, dtype=float) - actual))) if actual.size else 0.0
    )
    if not np.allclose(actual, expected, atol=float(parity_atol), rtol=float(parity_rtol)):
        if path.exists():
            path.unlink()
        raise SequenceOnnxError(
            "PyTorch vs onnxruntime parity failed: "
            f"max abs error {max_error:.6g} (atol={parity_atol}, rtol={parity_rtol})"
        )
    return path


__all__ = [
    "DEFAULT_OPSET",
    "ONNX_FILE",
    "ONNX_INPUT_TARGET_FEATURES",
    "ONNX_INPUT_X",
    "ONNX_OUTPUT",
    "PARITY_ATOL",
    "PARITY_RTOL",
    "OnnxSequenceRuntime",
    "SequenceOnnxError",
    "export_sequence_onnx",
    "load_onnx_runtime",
    "require_onnx",
    "require_onnxruntime",
    "require_onnxscript",
]
