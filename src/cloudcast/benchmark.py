"""Synthetic CPU vs GPU speed benchmark for sequence models (TASKS.md T5.5).

The benchmark measures forward + backward + optimizer steps on synthetic
batches that have the same tensor shapes as the site's configured sequence
model. It never reads labels for training, never updates a saved model and
never writes predictions; it only reports step timing so the human can compare
CPU and AMD GPU (ROCm) throughput.

Run by the human on the target machine:

``python -m cloudcast benchmark --site <site_id> --config configs/gru_baseline.yaml``
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cloudcast.features.build import load_interim
from cloudcast.features.dataset import target_time_feature_names
from cloudcast.features.windows import build_sequence_channels
from cloudcast.models.sequence import (
    build_sequence_model,
    count_parameters,
    masked_loss,
    require_torch,
)
from cloudcast.utils.config import (
    DEVICES,
    load_deep_model_config,
    load_features,
    load_site,
    project_root,
)
from cloudcast.utils.device import DeviceError
from cloudcast.utils.repro import git_hash, unique_run_id

DEFAULT_WARMUP_STEPS = 1
BENCHMARK_JSON = "benchmark.json"
BENCHMARK_MD = "benchmark.md"


def resolve_benchmark_devices(requested: str, *, cuda_available: bool) -> list[str]:
    """Devices to time for a requested ``device`` setting (pure helper).

    ``auto`` always benchmarks CPU and adds ``cuda`` when torch sees a GPU
    (AMD via ROCm or CUDA); ``cpu`` only CPU; ``gpu`` requires a visible GPU.
    """
    if requested not in DEVICES:
        raise DeviceError(f"device must be one of {DEVICES}, got {requested!r}")
    if requested == "cpu":
        return ["cpu"]
    if requested == "gpu":
        if not cuda_available:
            raise DeviceError(
                "device: gpu requested but torch.cuda.is_available() is False; "
                "check the ROCm/CUDA install or benchmark with --device cpu"
            )
        return ["cuda"]
    return ["cpu", "cuda"] if cuda_available else ["cpu"]


def validate_benchmark_options(steps: int, batch_size: int) -> tuple[int, int]:
    """Validate positive benchmark step and batch sizes."""
    if int(steps) < 1:
        raise ValueError(f"steps must be >= 1, got {steps!r}")
    if int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
    return int(steps), int(batch_size)


def _torch_backend(torch: Any) -> str | None:
    if not torch.cuda.is_available():
        return None
    if getattr(torch.version, "hip", None):
        return f"ROCm {torch.version.hip}"
    if getattr(torch.version, "cuda", None):
        return f"CUDA {torch.version.cuda}"
    return "cuda"


def _benchmark_one_device(
    torch: Any,
    *,
    model_kind: str,
    params: dict[str, Any],
    output_mode: str,
    input_channels: int,
    num_targets: int,
    horizons: tuple[int, ...],
    target_feature_dim: int,
    window_h: int,
    batch_size: int,
    steps: int,
    warmup_steps: int,
    learning_rate: float,
    weight_decay: float,
    gradient_clip_norm: float | None,
    loss_name: str,
    huber_delta: float,
    device: str,
    seed: int,
    threads: int,
) -> dict[str, Any]:
    torch.set_num_threads(int(threads))
    torch.manual_seed(int(seed))
    if device == "cuda":
        torch.cuda.manual_seed_all(int(seed))
    model = build_sequence_model(
        model_kind,
        input_channels=input_channels,
        num_targets=num_targets,
        horizons=horizons,
        target_feature_dim=target_feature_dim,
        params=params,
        output_mode=output_mode,
        window_h=int(window_h),
    )
    model.to(device=device)
    model.train()
    parameters = count_parameters(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay)
    )
    generator = torch.Generator(device="cpu").manual_seed(int(seed) + 1)
    x = torch.randn(batch_size, window_h, input_channels, generator=generator).to(device=device)
    target_features = torch.randn(
        batch_size, len(horizons), target_feature_dim, generator=generator
    ).to(device=device)
    y = (100.0 * torch.rand(batch_size, num_targets, len(horizons), generator=generator)).to(
        device=device
    )
    mask = torch.ones(batch_size, num_targets, len(horizons), dtype=torch.bool, device=device)
    clip = None if gradient_clip_norm is None else float(gradient_clip_norm)

    def one_step() -> None:
        optimizer.zero_grad(set_to_none=True)
        prediction = model(x, target_features)
        loss = masked_loss(
            prediction,
            y,
            mask,
            loss=loss_name,
            huber_delta=huber_delta,
        )
        loss.backward()
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()

    for _ in range(int(warmup_steps)):
        one_step()
    if device == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(int(steps)):
        one_step()
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    seconds_per_step = elapsed / int(steps)
    return {
        "device": device,
        "status": "ok",
        "parameters": int(parameters),
        "batch_size": int(batch_size),
        "steps": int(steps),
        "warmup_steps": int(warmup_steps),
        "seconds_total": elapsed,
        "seconds_per_step": seconds_per_step,
        "samples_per_second": (int(batch_size) / seconds_per_step)
        if seconds_per_step > 0
        else None,
        "threads": int(threads),
    }


def run_benchmark(
    site_id: str,
    model_config_path: Path,
    root: Path | None = None,
    *,
    device: str = "auto",
    steps: int = 5,
    batch_size: int | None = None,
    warmup_steps: int = DEFAULT_WARMUP_STEPS,
) -> dict[str, Any]:
    """Time synthetic training steps on CPU and (if visible) GPU, then write a report."""
    base = Path(root) if root is not None else project_root()
    site = load_site(site_id, base)
    features = load_features(base)
    model_config = load_deep_model_config(model_config_path, base)
    resolved_batch = int(model_config.batch_size if batch_size is None else batch_size)
    chosen_steps, chosen_batch = validate_benchmark_options(steps, resolved_batch)
    if int(warmup_steps) < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps!r}")
    if device not in DEVICES:
        raise DeviceError(f"device must be one of {DEVICES}, got {device!r}")

    table, source = load_interim(site_id, base)
    if table.empty:
        raise ValueError("interim table is empty; run `cloudcast clean` first")
    # Channel names only depend on the table schema, so inspect a short head.
    sample = table.iloc[: max(24, int(model_config.window_h))]
    groups = dict(features.feature_groups)
    groups.update(model_config.feature_groups)
    channels, _ = build_sequence_channels(sample, features, site, feature_groups=groups)
    target_names = tuple(model_config.targets) or tuple(features.targets)
    target_names = tuple(name for name in target_names if name in table.columns)
    if not target_names:
        raise ValueError("no requested target column is present in the interim table")
    target_feature_names = target_time_feature_names(features, groups)
    horizons = tuple(int(h) for h in features.horizons_h)

    torch, _, _ = require_torch()
    if device == "gpu":
        # Validate before running anything, preserving the standard error message.
        from cloudcast.utils.device import get_device

        get_device(device)
    requested_devices = resolve_benchmark_devices(
        device, cuda_available=bool(torch.cuda.is_available())
    )
    seed = int(model_config.seed if model_config.seed is not None else 0)
    results: list[dict[str, Any]] = []
    for target_device in requested_devices:
        try:
            results.append(
                _benchmark_one_device(
                    torch,
                    model_kind=model_config.model,
                    params=dict(model_config.params),
                    output_mode=model_config.output,
                    input_channels=len(channels.columns),
                    num_targets=len(target_names),
                    horizons=horizons,
                    target_feature_dim=len(target_feature_names),
                    window_h=int(model_config.window_h),
                    batch_size=chosen_batch,
                    steps=chosen_steps,
                    warmup_steps=int(warmup_steps),
                    learning_rate=float(model_config.learning_rate),
                    weight_decay=float(model_config.weight_decay),
                    gradient_clip_norm=model_config.gradient_clip_norm,
                    loss_name=model_config.loss,
                    huber_delta=float(model_config.huber_delta),
                    device=target_device,
                    seed=seed,
                    threads=int(model_config.num_threads),
                )
            )
        except (RuntimeError, MemoryError) as exc:
            if device == "gpu":
                raise
            results.append(
                {
                    "device": target_device,
                    "status": "failed",
                    "error": str(exc),
                    "batch_size": chosen_batch,
                    "steps": chosen_steps,
                }
            )

    cpu_result = next((row for row in results if row["device"] == "cpu"), None)
    gpu_result = next((row for row in results if row["device"] == "cuda"), None)
    speedup = None
    if (
        cpu_result
        and gpu_result
        and cpu_result.get("status") == "ok"
        and gpu_result.get("status") == "ok"
        and gpu_result.get("seconds_per_step")
    ):
        speedup = cpu_result["seconds_per_step"] / gpu_result["seconds_per_step"]
    payload: dict[str, Any] = {
        "site_id": site.site_id,
        "source": source,
        "model": model_config.model,
        "experiment_name": model_config.experiment_name,
        "config": str(model_config_path),
        "requested_device": device,
        "gpu_visible": bool(torch.cuda.is_available()),
        "torch_version": str(getattr(torch, "__version__", "unknown")),
        "backend": _torch_backend(torch),
        "window_h": int(model_config.window_h),
        "input_channels": int(len(channels.columns)),
        "num_targets": len(target_names),
        "target_feature_count": len(target_feature_names),
        "horizons": len(horizons),
        "batch_size": chosen_batch,
        "steps": chosen_steps,
        "warmup_steps": int(warmup_steps),
        "threads": int(model_config.num_threads),
        "seed": seed,
        "output": model_config.output,
        "loss": model_config.loss,
        "gpu_speedup_cpu_over_gpu": speedup,
        "results": results,
        "git_hash": git_hash(base),
        "created_utc": datetime.now(UTC).isoformat(),
    }
    bench_root = base / "experiments" / site.site_id / "benchmarks"
    run_id = unique_run_id(base, bench_root)
    out_dir = bench_root / run_id
    payload["run_id"] = run_id
    payload["out_dir"] = str(out_dir)
    write_benchmark_report(payload, out_dir)
    return payload


def render_benchmark_md(payload: dict[str, Any]) -> str:
    """Render a compact Markdown benchmark report."""
    lines = [
        f"# Sequence benchmark — {payload['site_id']} — {payload.get('run_id', '')}",
        "",
        f"Model: `{payload['model']}` ({payload.get('experiment_name')}) · "
        f"torch `{payload.get('torch_version')}` · backend: "
        f"`{payload.get('backend') or 'CPU only'}` · git `{payload.get('git_hash')}`",
        f"Requested device: `{payload.get('requested_device')}` · "
        f"window {payload.get('window_h')} h · {payload.get('input_channels')} channels · "
        f"{payload.get('num_targets')} targets × {payload.get('horizons')} horizons · "
        f"batch {payload.get('batch_size')} · steps {payload.get('steps')} "
        f"(warmup {payload.get('warmup_steps')}) · threads {payload.get('threads')}",
        "",
        "| device | status | parameters | sec/step | samples/s |",
        "|---|---|---|---|---|",
    ]
    for row in payload.get("results", []):
        if row.get("status") != "ok":
            lines.append(
                f"| {row['device']} | {row.get('status')} ({row.get('error', '')}) | — | — | — |"
            )
            continue
        lines.append(
            f"| {row['device']} | ok | {row.get('parameters', 0):,} | "
            f"{row['seconds_per_step']:.4f} | {row['samples_per_second']:.1f} |"
        )
    speedup = payload.get("gpu_speedup_cpu_over_gpu")
    lines.append("")
    if speedup is not None:
        lines.append(f"CPU / GPU step-time ratio (GPU speedup): **{speedup:.2f}×**")
    elif not payload.get("gpu_visible"):
        lines.append("No GPU visible to PyTorch; benchmarked CPU only.")
    else:
        lines.append("GPU timing unavailable or failed; see the table above.")
    lines.append("")
    lines.append("Synthetic batches only; no real labels or saved weights are touched.")
    return "\n".join(lines)


def write_benchmark_report(payload: dict[str, Any], out_dir: Path) -> dict[str, Path]:
    """Write ``benchmark.json`` and ``benchmark.md`` under ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / BENCHMARK_JSON
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path = out_dir / BENCHMARK_MD
    md_path.write_text(render_benchmark_md(payload) + "\n", encoding="utf-8", newline="\n")
    return {"json": json_path, "md": md_path}
