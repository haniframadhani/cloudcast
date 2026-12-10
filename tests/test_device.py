"""Device selection without importing real torch in tests."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from cloudcast.utils import device as device_module
from cloudcast.utils.device import DeviceError, get_device


def test_cpu_is_returned_without_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(device_module, "_torch", lambda: None)
    assert get_device({"device": "cpu"}) == "cpu"
    assert get_device("cpu") == "cpu"


def test_invalid_device_is_rejected() -> None:
    with pytest.raises(DeviceError, match="device must be one of"):
        get_device({"device": "tpu"})


def test_auto_falls_back_to_cpu_without_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(device_module, "_torch", lambda: None)
    assert get_device({"device": "auto"}) == "cpu"
    assert get_device() == "cpu"


def test_gpu_without_torch_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(device_module, "_torch", lambda: None)
    with pytest.raises(DeviceError, match="PyTorch is not installed"):
        get_device({"device": "gpu"})


def _fake_torch(available: bool) -> SimpleNamespace:
    return SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: available, get_device_name=lambda _i: "Fake GPU"),
        version=SimpleNamespace(hip="6.2" if available else None),
    )


def test_auto_selects_gpu_when_torch_sees_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(device_module, "_torch", lambda: _fake_torch(True))
    assert get_device({"device": "auto"}) == "cuda"


def test_gpu_raises_when_torch_sees_no_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(device_module, "_torch", lambda: _fake_torch(False))
    with pytest.raises(DeviceError, match="torch.cuda.is_available"):
        get_device({"device": "gpu"})


def test_cpu_setting_never_touches_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    def explode() -> None:
        raise AssertionError("torch must not be imported for device: cpu")

    monkeypatch.setattr(device_module, "_torch", explode)
    assert get_device({"device": "cpu"}) == "cpu"
