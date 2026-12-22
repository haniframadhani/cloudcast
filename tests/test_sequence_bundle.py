"""Portable sequence bundle: safetensors + scaler + integrity checks (T5.5a)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import cloudcast.models.sequence_bundle as sequence_bundle_module
from cloudcast.features.windows import WindowScaler
from cloudcast.models.sequence import require_torch
from cloudcast.models.sequence_bundle import (
    BUNDLE_FILE,
    BUNDLE_VERSION,
    SCALER_FILE,
    TARGET_SCALER_FILE,
    WEIGHTS_FILE,
    BundleError,
    SequenceModelBundle,
)


def _write_bundle_metadata(
    directory: Path,
    *,
    site_id: str = "test_site",
    channel_names: tuple[str, ...] = ("a", "b"),
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "bundle_version": BUNDLE_VERSION,
        "model_kind": "gru",
        "arch_params": {},
        "output": "sigmoid",
        "window_h": 4,
        "channel_names": list(channel_names),
        "target_feature_names": ["target_hour_sin"],
        "target_names": ["cloud_cover"],
        "horizons": [1, 3],
        "site": {"site_id": site_id},
        "metadata": {},
        "model_file": WEIGHTS_FILE,
        "scaler_file": SCALER_FILE,
        "sha256": {},
    }
    (directory / BUNDLE_FILE).write_text(json.dumps(payload), encoding="utf-8")
    return directory


def _scaler_payload(channel_names: tuple[str, ...]) -> dict:
    count = len(channel_names)
    return {
        "kind": "standardise+mean-impute",
        "channel_names": list(channel_names),
        "impute": [0.0] * count,
        "mean": [0.0] * count,
        "scale": [1.0] * count,
    }


def test_load_reports_missing_bundle(tmp_path: Path) -> None:
    with pytest.raises(BundleError, match="not found"):
        SequenceModelBundle.load(tmp_path / "missing")


def test_load_rejects_version_and_site_mismatch(tmp_path: Path) -> None:
    path = _write_bundle_metadata(tmp_path / "bundle")
    payload = json.loads((path / BUNDLE_FILE).read_text())
    payload["bundle_version"] = BUNDLE_VERSION + 1
    (path / BUNDLE_FILE).write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(BundleError, match="unsupported bundle_version"):
        SequenceModelBundle.load(path)

    path2 = _write_bundle_metadata(tmp_path / "bundle2", site_id="other_site")
    with pytest.raises(BundleError, match="site mismatch"):
        SequenceModelBundle.load(path2, expected_site_id="test_site")


def test_load_rejects_missing_scaler_and_channel_mismatch(tmp_path: Path) -> None:
    path = _write_bundle_metadata(tmp_path / "bundle")
    with pytest.raises(BundleError, match="missing scaler file"):
        SequenceModelBundle.load(path, verify=False)

    (path / SCALER_FILE).write_text(json.dumps(_scaler_payload(("a", "b"))), encoding="utf-8")
    payload = json.loads((path / BUNDLE_FILE).read_text())
    payload["channel_names"] = ["a"]
    (path / BUNDLE_FILE).write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(BundleError, match="channel order"):
        SequenceModelBundle.load(path, verify=False)


def test_bundle_operations_require_an_in_memory_model(tmp_path: Path) -> None:
    scaler = WindowScaler(("a",), (0.0,), (0.0,), (1.0,))
    bundle = SequenceModelBundle(
        model_kind="gru",
        arch_params={},
        output_mode="sigmoid",
        window_h=4,
        channel_names=("a",),
        target_feature_names=("f",),
        target_names=("cloud_cover",),
        horizons=(1,),
        scaler=scaler,
        site={"site_id": "test_site"},
        metadata={},
    )
    with pytest.raises(BundleError, match="cannot save"):
        bundle.save(tmp_path / "out")
    with pytest.raises(BundleError, match="no in-memory model"):
        bundle.predict(np.zeros((1, 4, 1)), np.zeros((1, 1, 1)))


def _tiny_bundle(output_mode: str = "sigmoid") -> SequenceModelBundle:
    from cloudcast.models.sequence import build_sequence_model

    model = build_sequence_model(
        "gru",
        input_channels=2,
        num_targets=1,
        horizons=(1, 3),
        target_feature_dim=1,
        params={"hidden_size": 4, "head_hidden": 4, "horizon_embedding": 2, "dropout": 0.0},
        output_mode=output_mode,
    )
    scaler = WindowScaler(
        channel_names=("a", "b"),
        impute=(0.0, 0.0),
        mean=(1.0, 2.0),
        scale=(2.0, 4.0),
    )
    return SequenceModelBundle(
        model_kind="gru",
        arch_params={"hidden_size": 4, "head_hidden": 4, "horizon_embedding": 2, "dropout": 0.0},
        output_mode=output_mode,
        window_h=4,
        channel_names=("a", "b"),
        target_feature_names=("target_hour_sin",),
        target_names=("cloud_cover",),
        horizons=(1, 3),
        scaler=scaler,
        site={"site_id": "test_site"},
        metadata={"run_id": "run_1"},
        model=model,
        device="cpu",
    )


@pytest.mark.needs_run
def test_sequence_bundle_round_trip_and_integrity(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    bundle = _tiny_bundle("sigmoid")
    path = bundle.save(tmp_path / "bundle")
    payload = json.loads((path / BUNDLE_FILE).read_text())
    assert set(payload["sha256"]) == {WEIGHTS_FILE, SCALER_FILE}
    assert (path / WEIGHTS_FILE).is_file()
    assert (path / SCALER_FILE).is_file()
    assert not list(path.glob("*.pt")) and not list(path.glob("*.pkl"))

    windows = np.arange(24, dtype=np.float32).reshape(2, 4, 3)[:, :, :2]
    windows[0, 1, 0] = np.nan
    target_features = np.zeros((2, 2, 1), dtype=np.float32)
    expected = bundle.predict(windows, target_features)
    loaded = SequenceModelBundle.load(path, expected_site_id="test_site")
    np.testing.assert_allclose(loaded.predict(windows, target_features), expected, atol=1e-6)
    assert loaded.predict(windows, target_features).min() >= 0.0
    assert loaded.predict(windows, target_features).max() <= 100.0
    assert loaded.site["site_id"] == "test_site"
    assert loaded.target_feature_scaler is None

    with pytest.raises(BundleError, match="expected windows"):
        loaded.predict(np.zeros((1, 3, 2)), target_features)
    with pytest.raises(BundleError, match="target features must have shape"):
        loaded.predict(windows, np.zeros((2, 2, 2)))

    (path / WEIGHTS_FILE).write_bytes(b"corrupt weights")
    with pytest.raises(BundleError, match="SHA-256 mismatch"):
        SequenceModelBundle.load(path)


@pytest.mark.needs_run
def test_sequence_bundle_round_trip_with_target_feature_scaler(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    bundle = _tiny_bundle("sigmoid")
    bundle.target_feature_scaler = WindowScaler(("target_hour_sin",), (0.0,), (2.0,), (4.0,))
    path = bundle.save(tmp_path / "bundle_target_scaler")
    payload = json.loads((path / BUNDLE_FILE).read_text())
    assert payload["target_scaler_file"] == TARGET_SCALER_FILE
    assert set(payload["sha256"]) == {WEIGHTS_FILE, SCALER_FILE, TARGET_SCALER_FILE}
    assert (path / TARGET_SCALER_FILE).is_file()

    windows = np.arange(24, dtype=np.float32).reshape(2, 4, 3)[:, :, :2]
    target_features = np.array([[[6.0], [0.0]], [[-2.0], [10.0]]], dtype=np.float32)
    expected = bundle.predict(windows, target_features)
    loaded = SequenceModelBundle.load(path, expected_site_id="test_site")
    assert loaded.target_feature_scaler == bundle.target_feature_scaler
    np.testing.assert_allclose(loaded.predict(windows, target_features), expected, atol=1e-6)

    (path / TARGET_SCALER_FILE).write_text("{}", encoding="utf-8")
    with pytest.raises(BundleError, match="SHA-256 mismatch"):
        SequenceModelBundle.load(path)


@pytest.mark.needs_run
def test_dlinear_sequence_bundle_round_trip_keeps_window(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from cloudcast.models.sequence import build_sequence_model

    params = {
        "hidden_size": 4,
        "moving_avg": 3,
        "head_hidden": 4,
        "horizon_embedding": 2,
        "dropout": 0.0,
    }
    model = build_sequence_model(
        "dlinear",
        input_channels=2,
        num_targets=1,
        horizons=(1, 3),
        target_feature_dim=1,
        params=params,
        output_mode="sigmoid",
        window_h=4,
    )
    scaler = WindowScaler(
        channel_names=("a", "b"),
        impute=(0.0, 0.0),
        mean=(1.0, 2.0),
        scale=(2.0, 4.0),
    )
    bundle = SequenceModelBundle(
        model_kind="dlinear",
        arch_params=params,
        output_mode="sigmoid",
        window_h=4,
        channel_names=("a", "b"),
        target_feature_names=("target_hour_sin",),
        target_names=("cloud_cover",),
        horizons=(1, 3),
        scaler=scaler,
        site={"site_id": "test_site"},
        metadata={"run_id": "run_dlinear"},
        model=model,
        device="cpu",
    )
    path = bundle.save(tmp_path / "dlinear")
    windows = np.arange(24, dtype=np.float32).reshape(2, 4, 3)[:, :, :2]
    target_features = np.zeros((2, 2, 1), dtype=np.float32)
    expected = bundle.predict(windows, target_features)
    loaded = SequenceModelBundle.load(path, expected_site_id="test_site")
    assert loaded.model_kind == "dlinear"
    assert loaded.window_h == 4
    np.testing.assert_allclose(loaded.predict(windows, target_features), expected, atol=1e-6)
    with pytest.raises(BundleError, match="expected windows"):
        loaded.predict(windows[:, :3, :], target_features)


@pytest.mark.needs_run
def test_quantile_sequence_bundle_round_trip_and_legacy_point_payload(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from cloudcast.models.sequence import build_sequence_model

    levels = (0.1, 0.5, 0.9)
    params = {"hidden_size": 4, "head_hidden": 4, "horizon_embedding": 2, "dropout": 0.0}
    model = build_sequence_model(
        "gru",
        input_channels=2,
        num_targets=1,
        horizons=(1, 3),
        target_feature_dim=1,
        params=params,
        output_mode="clip",
        quantile_levels=levels,
    )
    scaler = WindowScaler(
        channel_names=("a", "b"),
        impute=(0.0, 0.0),
        mean=(1.0, 2.0),
        scale=(2.0, 4.0),
    )
    bundle = SequenceModelBundle(
        model_kind="gru",
        arch_params=params,
        output_mode="clip",
        window_h=4,
        channel_names=("a", "b"),
        target_feature_names=("target_hour_sin",),
        target_names=("cloud_cover",),
        horizons=(1, 3),
        scaler=scaler,
        site={"site_id": "test_site"},
        metadata={"run_id": "run_q"},
        model=model,
        device="cpu",
        quantile_levels=levels,
    )
    path = bundle.save(tmp_path / "q")
    payload = json.loads((path / BUNDLE_FILE).read_text())
    assert payload["quantile_levels"] == [0.1, 0.5, 0.9]
    windows = np.arange(24, dtype=np.float32).reshape(2, 4, 3)[:, :, :2]
    target_features = np.zeros((2, 2, 1), dtype=np.float32)
    expected = bundle.predict(windows, target_features)
    assert expected.shape == (2, 1, 2, 3)
    assert expected.min() >= 0.0 and expected.max() <= 100.0
    assert np.all(np.diff(expected, axis=-1) >= 0.0)
    loaded = SequenceModelBundle.load(path, expected_site_id="test_site")
    assert loaded.quantile_levels == levels
    np.testing.assert_allclose(loaded.predict(windows, target_features), expected, atol=1e-6)

    point_path = _tiny_bundle("sigmoid").save(tmp_path / "p")
    point_payload = json.loads((point_path / BUNDLE_FILE).read_text())
    point_payload.pop("quantile_levels")
    (point_path / BUNDLE_FILE).write_text(json.dumps(point_payload), encoding="utf-8")
    point_loaded = SequenceModelBundle.load(point_path, expected_site_id="test_site")
    assert point_loaded.quantile_levels == ()
    assert point_loaded.predict(windows, target_features).shape == (2, 1, 2)


@pytest.mark.needs_run
def test_clip_output_mode_predictions_are_clipped(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    torch, _, _ = require_torch()
    bundle = _tiny_bundle("clip")
    with torch.no_grad():
        bundle.model.head[-1].bias.fill_(500.0)
    loaded = SequenceModelBundle.load(
        bundle.save(tmp_path / "bundle"), expected_site_id="test_site"
    )
    windows = np.zeros((2, 4, 2), dtype=np.float32)
    target_features = np.zeros((2, 2, 1), dtype=np.float32)
    prediction = loaded.predict(windows, target_features)
    assert float(prediction.max()) <= 100.0
    assert float(prediction.min()) >= 0.0


@pytest.mark.needs_run
def test_gpu_saved_bundle_loads_on_cpu_with_matching_outputs(tmp_path: Path) -> None:
    """T5.5b: a bundle saved from GPU weights loads and matches on CPU."""
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    torch, _, _ = require_torch()
    if not torch.cuda.is_available():
        pytest.skip("no GPU/ROCm visible to PyTorch")
    bundle = _tiny_bundle("sigmoid")
    bundle.model.to(device="cuda")
    bundle.device = "cuda"
    path = bundle.save(tmp_path / "bundle")
    windows = np.arange(24, dtype=np.float32).reshape(2, 4, 3)[:, :, :2]
    target_features = np.zeros((2, 2, 1), dtype=np.float32)
    gpu_predictions = bundle.predict(windows, target_features)
    cpu_bundle = SequenceModelBundle.load(path, device="cpu", expected_site_id="test_site")
    cpu_predictions = cpu_bundle.predict(windows, target_features)
    np.testing.assert_allclose(gpu_predictions, cpu_predictions, atol=1e-4)


def test_load_rejects_missing_or_mismatched_target_feature_scaler(tmp_path: Path) -> None:
    directory = _write_bundle_metadata(tmp_path / "missing_target")
    (directory / SCALER_FILE).write_text(json.dumps(_scaler_payload(("a", "b"))), encoding="utf-8")
    payload = json.loads((directory / BUNDLE_FILE).read_text(encoding="utf-8"))
    payload["target_scaler_file"] = TARGET_SCALER_FILE
    (directory / BUNDLE_FILE).write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(BundleError, match="missing target scaler file"):
        SequenceModelBundle.load(directory, verify=False)

    bad_payload = _scaler_payload(("wrong_name",))
    (directory / TARGET_SCALER_FILE).write_text(json.dumps(bad_payload), encoding="utf-8")
    with pytest.raises(BundleError, match="target-feature scaler order"):
        SequenceModelBundle.load(directory, verify=False)

    (directory / TARGET_SCALER_FILE).write_text("{not json", encoding="utf-8")
    with pytest.raises(BundleError, match="invalid target scaler file"):
        SequenceModelBundle.load(directory, verify=False)


def test_load_onnx_bundle_loads_and_passes_target_feature_scaler(
    tmp_path: Path, monkeypatch
) -> None:
    from cloudcast.models.bundle_guard import sha256_file

    directory = _write_bundle_metadata(tmp_path / "onnx_target_scaler")
    (directory / SCALER_FILE).write_text(json.dumps(_scaler_payload(("a", "b"))), encoding="utf-8")
    target_scaler_payload = {
        "kind": "standardise+mean-impute",
        "channel_names": ["target_hour_sin"],
        "impute": [0.0],
        "mean": [2.0],
        "scale": [4.0],
    }
    target_scaler_path = directory / TARGET_SCALER_FILE
    target_scaler_path.write_text(json.dumps(target_scaler_payload), encoding="utf-8")
    onnx_path = directory / "model.onnx"
    onnx_path.write_bytes(b"fake-onnx")
    payload = json.loads((directory / BUNDLE_FILE).read_text(encoding="utf-8"))
    payload["target_scaler_file"] = TARGET_SCALER_FILE
    payload["onnx_file"] = "model.onnx"
    payload["onnx_sha256"] = sha256_file(onnx_path)
    payload["sha256"] = {TARGET_SCALER_FILE: sha256_file(target_scaler_path)}
    (directory / BUNDLE_FILE).write_text(json.dumps(payload), encoding="utf-8")

    captured: dict = {}

    class _FakeRuntime:
        def predict(self, windows: np.ndarray, target_features: np.ndarray) -> np.ndarray:
            return np.zeros((1, 1, 2), dtype=np.float64)

    def fake_load_runtime(path: Path, **kwargs) -> _FakeRuntime:
        captured["path"] = path
        captured.update(kwargs)
        return _FakeRuntime()

    monkeypatch.setattr(sequence_bundle_module, "load_onnx_runtime", fake_load_runtime)
    loaded = SequenceModelBundle.load(directory, expected_site_id="test_site")
    expected_scaler = WindowScaler(("target_hour_sin",), (0.0,), (2.0,), (4.0,))
    assert loaded.target_feature_scaler == expected_scaler
    assert captured["target_feature_scaler"] == expected_scaler
    loaded.target_feature_scaler = None
    assert loaded.predict(np.zeros((1, 4, 2)), np.zeros((1, 2, 1))).shape == (1, 1, 2)


def test_onnx_runtime_applies_target_feature_scaler() -> None:
    from types import SimpleNamespace

    from cloudcast.models.sequence_onnx import OnnxSequenceRuntime, SequenceOnnxError

    class _Session:
        def __init__(self) -> None:
            self.feeds: list[dict[str, np.ndarray]] = []

        def get_inputs(self):
            return [
                SimpleNamespace(name="x"),
                SimpleNamespace(name="target_features"),
            ]

        def get_outputs(self):
            return [SimpleNamespace(name="output")]

        def run(self, outputs, feeds):
            self.feeds.append(feeds)
            return [np.zeros((1, 1, 2), dtype=np.float32)]

    scaler = WindowScaler(("a", "b"), (0.0, 0.0), (1.0, 2.0), (2.0, 4.0))
    target_scaler = WindowScaler(("target_hour_sin",), (0.0,), (2.0,), (4.0,))
    session = _Session()
    runtime = OnnxSequenceRuntime(
        session,
        scaler=scaler,
        window_h=4,
        channel_names=("a", "b"),
        target_feature_names=("target_hour_sin",),
        target_names=("cloud_cover",),
        horizons=(1, 3),
        target_feature_scaler=target_scaler,
    )
    windows = np.zeros((1, 4, 2), dtype=np.float32)
    target_features = np.array([[[6.0], [10.0]]], dtype=np.float32)
    result = runtime.predict(windows, target_features)
    assert result.shape == (1, 1, 2)
    np.testing.assert_allclose(session.feeds[0]["target_features"], [[[1.0], [2.0]]], atol=1e-6)

    with pytest.raises(SequenceOnnxError, match="target-feature scaler order"):
        OnnxSequenceRuntime(
            _Session(),
            scaler=scaler,
            window_h=4,
            channel_names=("a", "b"),
            target_feature_names=("target_hour_sin",),
            target_names=("cloud_cover",),
            horizons=(1, 3),
            target_feature_scaler=WindowScaler(("wrong",), (0.0,), (0.0,), (1.0,)),
        )


def test_load_onnx_bundle_passes_target_ranges_mapping(tmp_path: Path, monkeypatch) -> None:
    """Regression: ONNX load must pass the named ranges mapping, not an ordered list."""
    from cloudcast.models.bundle_guard import sha256_file

    directory = _write_bundle_metadata(tmp_path / "onnx_bundle")
    payload = json.loads((directory / BUNDLE_FILE).read_text(encoding="utf-8"))
    payload["target_ranges"] = {"cloud_cover": [0.0, 100.0]}
    onnx_path = directory / "model.onnx"
    onnx_path.write_bytes(b"fake-onnx")
    digest = sha256_file(onnx_path)
    payload["onnx_file"] = "model.onnx"
    payload["onnx_sha256"] = digest
    (directory / BUNDLE_FILE).write_text(json.dumps(payload), encoding="utf-8")
    (directory / SCALER_FILE).write_text(json.dumps(_scaler_payload(("a", "b"))), encoding="utf-8")

    captured: dict = {}

    class _FakeRuntime:
        def predict(self, windows: np.ndarray, target_features: np.ndarray) -> np.ndarray:
            return np.zeros((1, 1, 2), dtype=np.float64)

    def fake_load_runtime(path: Path, **kwargs) -> _FakeRuntime:
        captured["path"] = path
        captured.update(kwargs)
        return _FakeRuntime()

    monkeypatch.setattr(sequence_bundle_module, "load_onnx_runtime", fake_load_runtime)
    loaded = SequenceModelBundle.load(directory, expected_site_id="test_site")
    assert loaded.backend == "onnx"
    assert isinstance(captured["target_ranges"], dict)
    assert captured["target_ranges"] == {"cloud_cover": (0.0, 100.0)}
    assert loaded.target_ranges == {"cloud_cover": (0.0, 100.0)}
    assert loaded.predict(np.zeros((1, 4, 2)), np.zeros((1, 2, 1))).shape == (1, 1, 2)
