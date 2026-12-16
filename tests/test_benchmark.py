"""Synthetic CPU/GPU benchmark helpers and report rendering (T5.5)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cloudcast.benchmark import (
    BENCHMARK_JSON,
    BENCHMARK_MD,
    render_benchmark_md,
    resolve_benchmark_devices,
    run_benchmark,
    validate_benchmark_options,
    write_benchmark_report,
)
from cloudcast.utils.device import DeviceError
from tests.helpers import synthetic_hourly_table, write_yaml


def test_resolve_benchmark_devices() -> None:
    assert resolve_benchmark_devices("auto", cuda_available=False) == ["cpu"]
    assert resolve_benchmark_devices("auto", cuda_available=True) == ["cpu", "cuda"]
    assert resolve_benchmark_devices("cpu", cuda_available=True) == ["cpu"]
    assert resolve_benchmark_devices("gpu", cuda_available=True) == ["cuda"]
    with pytest.raises(DeviceError, match="gpu requested"):
        resolve_benchmark_devices("gpu", cuda_available=False)
    with pytest.raises(DeviceError, match="device must be one of"):
        resolve_benchmark_devices("tpu", cuda_available=False)


def test_validate_benchmark_options() -> None:
    assert validate_benchmark_options(3, 8) == (3, 8)
    with pytest.raises(ValueError, match="steps"):
        validate_benchmark_options(0, 8)
    with pytest.raises(ValueError, match="batch_size"):
        validate_benchmark_options(3, 0)


def _payload(gpu_visible: bool = False) -> dict:
    return {
        "site_id": "test_site",
        "run_id": "run_1",
        "model": "gru",
        "experiment_name": "gru_baseline",
        "torch_version": "2.3.0",
        "backend": "ROCm 6.0" if gpu_visible else None,
        "git_hash": "abc1234",
        "requested_device": "auto",
        "window_h": 48,
        "input_channels": 40,
        "num_targets": 1,
        "horizons": 24,
        "batch_size": 64,
        "steps": 2,
        "warmup_steps": 1,
        "threads": 4,
        "gpu_visible": gpu_visible,
        "gpu_speedup_cpu_over_gpu": 3.5 if gpu_visible else None,
        "results": [
            {
                "device": "cpu",
                "status": "ok",
                "parameters": 12345,
                "seconds_per_step": 0.2,
                "samples_per_second": 320.0,
            }
        ],
    }


def test_render_benchmark_md_cpu_only_and_gpu() -> None:
    cpu_md = render_benchmark_md(_payload())
    assert "# Sequence benchmark — test_site — run_1" in cpu_md
    assert "CPU only" in cpu_md
    assert "No GPU visible" in cpu_md
    assert "12,345" in cpu_md

    gpu_payload = _payload(gpu_visible=True)
    gpu_payload["results"].append(
        {
            "device": "cuda",
            "status": "ok",
            "parameters": 12345,
            "seconds_per_step": 0.05,
            "samples_per_second": 1280.0,
        }
    )
    gpu_md = render_benchmark_md(gpu_payload)
    assert "ROCm 6.0" in gpu_md
    assert "3.50×" in gpu_md
    assert "| cuda | ok |" in gpu_md


def test_render_benchmark_md_handles_failed_gpu() -> None:
    payload = _payload(gpu_visible=True)
    payload["gpu_speedup_cpu_over_gpu"] = None
    payload["results"].append({"device": "cuda", "status": "failed", "error": "out of memory"})
    text = render_benchmark_md(payload)
    assert "failed (out of memory)" in text
    assert "GPU timing unavailable" in text


def test_write_benchmark_report(tmp_path: Path) -> None:
    paths = write_benchmark_report(_payload(), tmp_path / "bench")
    assert set(paths) == {"json", "md"}
    assert paths["json"].name == BENCHMARK_JSON
    assert paths["md"].name == BENCHMARK_MD
    stored = json.loads(paths["json"].read_text())
    assert stored["results"][0]["device"] == "cpu"


@pytest.mark.needs_run
def test_run_benchmark_cpu_tiny_synthetic(repo: Path) -> None:
    """Synthetic forward/backward timing; human/CI only (AGENTS.md rule 11)."""
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    frame = synthetic_hourly_table(hours=48)
    frame = frame.reset_index().rename(columns={"time_utc": "time_utc"})
    if "time_utc" not in frame.columns:
        frame = frame.rename(columns={frame.columns[0]: "time_utc"})
    interim = repo / "data" / "test_site" / "interim"
    interim.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(interim / "era5_hourly.parquet", index=False)
    config = repo / "configs" / "gru_bench.yaml"
    write_yaml(
        config,
        {
            "model": "gru",
            "name": "gru_bench",
            "targets": ["cloud_cover"],
            "window_h": 8,
            "batch_size": 2,
            "max_epochs": 1,
            "num_threads": 1,
            "params": {"hidden_size": 4, "head_hidden": 4, "horizon_embedding": 2},
            "feature_groups": {"moisture": False},
            "seed": 0,
        },
    )
    payload = run_benchmark("test_site", config, repo, device="cpu", steps=1, batch_size=2)
    assert payload["results"][0]["status"] == "ok"
    assert payload["results"][0]["seconds_per_step"] > 0.0
    out = Path(payload["out_dir"])
    assert (out / BENCHMARK_JSON).is_file()
    assert (out / BENCHMARK_MD).is_file()
