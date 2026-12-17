"""Calibration and coverage plots written under ``experiments/.../plots/`` (T6.3).

Matplotlib is imported lazily (and forced to the headless ``Agg`` backend) so a
training run without matplotlib installed still writes its metrics and records
a warning instead of failing. Plotting never touches models or data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from cloudcast.models.dependencies import MissingDependencyError

PLOT_FORMAT = "png"


def _pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise MissingDependencyError(
            "matplotlib is required to draw calibration plots; install it with "
            '`pip install -e ".[dev]"` or `pip install matplotlib`'
        ) from exc
    return plt


def _save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


def plot_quantile_calibration(summary: dict[str, Any], path: Path, *, title: str = "") -> Path:
    """Empirical versus nominal quantile coverage (calibration curve)."""
    plt = _pyplot()
    levels = [float(level) for level in summary.get("levels", [])]
    coverage = summary.get("coverage_by_level", {})
    from cloudcast.utils.metrics import level_key

    nominal = levels
    empirical = [coverage.get(level_key(level)) for level in levels]
    finite = [
        (x, float(y))
        for x, y in zip(nominal, empirical, strict=True)
        if y is not None and np.isfinite(float(y))
    ]
    fig, ax = plt.subplots(figsize=(5.0, 4.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="0.5", label="perfect calibration")
    if finite:
        ax.plot(
            [x for x, _ in finite],
            [y for _, y in finite],
            marker="o",
            label="quantile coverage",
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("nominal quantile level")
    ax.set_ylabel("empirical coverage P(y <= q)")
    ax.set_title(title or "Quantile calibration")
    ax.legend(loc="best")
    return _save(fig, path)


def plot_coverage_by_horizon(
    summary: dict[str, Any],
    path: Path,
    *,
    nominal: float = 0.80,
    tolerance: float = 0.05,
    title: str = "",
) -> Path:
    """Empirical 80 % interval coverage per horizon with the ±5 pp band."""
    plt = _pyplot()
    by_horizon = summary.get("by_horizon") or {}
    horizons: list[int] = []
    coverages: list[float] = []
    for key in sorted(by_horizon, key=lambda value: int(value)):
        value = by_horizon[key].get("coverage_80")
        if value is None or not np.isfinite(float(value)):
            continue
        horizons.append(int(key))
        coverages.append(float(value))
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.axhline(nominal, color="0.4", linestyle="--", label="nominal 0.80")
    ax.axhspan(
        nominal - tolerance,
        nominal + tolerance,
        color="green",
        alpha=0.12,
        label="±5 pp acceptance band",
    )
    if horizons:
        ax.plot(horizons, coverages, marker="o", label="coverage_80")
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("horizon (h)")
    ax.set_ylabel("empirical coverage")
    ax.set_title(title or "80% interval coverage by horizon")
    ax.legend(loc="best")
    return _save(fig, path)


def plot_reliability_top_label(summary: dict[str, Any], path: Path, *, title: str = "") -> Path:
    """Top-label reliability diagram (confidence vs accuracy) with ECE."""
    plt = _pyplot()
    reliability = summary.get("reliability_top_label") or {}
    rows = reliability.get("bins") or []
    points = [
        (float(row["confidence"]), float(row["accuracy"]))
        for row in rows
        if row.get("count")
        and row.get("confidence") is not None
        and row.get("accuracy") is not None
    ]
    fig, ax = plt.subplots(figsize=(5.0, 4.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="0.5", label="perfect reliability")
    if points:
        ax.plot(
            [x for x, _ in points],
            [y for _, y in points],
            marker="o",
            label="top label",
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("predicted confidence")
    ax.set_ylabel("observed accuracy")
    ece = reliability.get("ece")
    suffix = f" (ECE {float(ece):.3f})" if ece is not None else ""
    ax.set_title((title or "Top-label reliability") + suffix)
    ax.legend(loc="best")
    return _save(fig, path)


def plot_reliability_per_class(summary: dict[str, Any], path: Path, *, title: str = "") -> Path:
    """One-vs-rest reliability diagrams for every cloud-cover class."""
    plt = _pyplot()
    labels = list(summary.get("labels") or summary.get("class_labels") or [])
    curves = summary.get("reliability_per_class") or {}
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="0.5", label="perfect reliability")
    for label in labels:
        rows = curves.get(label) or []
        points = [
            (float(row["predicted"]), float(row["observed"]))
            for row in rows
            if row.get("count")
            and row.get("predicted") is not None
            and row.get("observed") is not None
        ]
        if not points:
            continue
        ax.plot(
            [x for x, _ in points],
            [y for _, y in points],
            marker="o",
            label=str(label),
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("observed frequency")
    ax.set_title(title or "Per-class reliability")
    ax.legend(loc="best")
    return _save(fig, path)


def _safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in "_-" else "_" for char in value)


def generate_calibration_plots(
    metrics: dict[str, Any],
    out_dir: Path,
    task: str,
) -> list[Path]:
    """Generate calibration/coverage plots for every target and split.

    Returns the written paths. Raises :class:`MissingDependencyError` when
    matplotlib is unavailable (the caller records a warning).
    """
    if task not in ("quantile", "classification"):
        return []
    out_dir = Path(out_dir)
    targets = metrics.get("target_metrics") or {}
    pending = [
        (split_name, target, block[split_name]["probabilistic"])
        for target, block in targets.items()
        for split_name in ("val", "test")
        if split_name in block and block[split_name].get("probabilistic") is not None
    ]
    if not pending:
        return []
    _pyplot()
    written: list[Path] = []
    for split_name, target, summary in pending:
        prefix = f"{split_name}_{_safe_name(str(target))}"
        if task == "quantile":
            written.append(
                plot_quantile_calibration(
                    summary,
                    out_dir / f"{prefix}_quantile_calibration.{PLOT_FORMAT}",
                    title=f"{target} ({split_name}) quantile calibration",
                )
            )
            if summary.get("by_horizon"):
                written.append(
                    plot_coverage_by_horizon(
                        summary,
                        out_dir / f"{prefix}_coverage_80_by_horizon.{PLOT_FORMAT}",
                        title=f"{target} ({split_name}) 80% interval coverage",
                    )
                )
        else:
            written.append(
                plot_reliability_top_label(
                    summary,
                    out_dir / f"{prefix}_reliability_top_label.{PLOT_FORMAT}",
                    title=f"{target} ({split_name}) top-label reliability",
                )
            )
            written.append(
                plot_reliability_per_class(
                    summary,
                    out_dir / f"{prefix}_reliability_per_class.{PLOT_FORMAT}",
                    title=f"{target} ({split_name}) per-class reliability",
                )
            )
    return written
