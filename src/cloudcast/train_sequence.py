"""Train sequence models (TASKS.md Phase 5, human-run).

``python -m cloudcast train --site <site_id> --config configs/gru_baseline.yaml``
builds causal windows (ending at issue time ``t0``), fits one sequence model
with a multi-horizon head per run on the chronological train split, uses
validation only for early stopping / LR scheduling, evaluates test once, and
writes the same experiment record shape as Phase 4 plus checkpoints and a
``weights.safetensors`` bundle. Agents never execute this module on real data
(AGENTS.md rule 11).
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from cloudcast.data.climate import maybe_site_climate_features
from cloudcast.features.build import load_interim
from cloudcast.features.windows import SequenceData, WindowedDataset, build_sequence_data
from cloudcast.models.checkpoint import (
    CHECKPOINT_FILE,
    capture_rng_state,
    load_checkpoint,
    save_checkpoint,
)
from cloudcast.models.dependencies import MissingDependencyError
from cloudcast.models.sequence import (
    SequenceError,
    build_sequence_model,
    count_parameters,
    masked_loss,
    require_torch,
)
from cloudcast.models.sequence_bundle import SequenceModelBundle
from cloudcast.models.split import Split, chronological_split
from cloudcast.probabilistic import (
    probabilistic_block,
    probabilistic_markdown_lines,
    quantile_columns,
)
from cloudcast.utils.config import (
    DeepModelConfig,
    FeaturesConfig,
    SiteConfig,
    TrainConfig,
    load_data,
    load_deep_model_config,
    load_features,
    load_site,
    load_train,
    project_root,
    resolve_target_ranges,
    resolve_target_weights,
)
from cloudcast.utils.device import get_device
from cloudcast.utils.metrics import (
    bias,
    mae,
    per_horizon_report,
    quantile_column,
    rmse,
    slice_report,
)
from cloudcast.utils.plots import generate_calibration_plots
from cloudcast.utils.repro import git_hash, unique_run_id
from cloudcast.utils.seeding import set_seed

SPLIT_NAMES = ("val", "test")


@dataclass(frozen=True)
class SequenceContext:
    """Everything one sequence run needs, loaded once."""

    site: SiteConfig
    data: Any
    features: FeaturesConfig
    train: TrainConfig
    model: DeepModelConfig
    source: str
    table: pd.DataFrame
    split: Split
    feature_groups: dict[str, bool]
    targets: tuple[str, ...]
    horizons: tuple[int, ...]
    climate: pd.DataFrame | None = None

    @property
    def all_targets(self) -> tuple[str, ...]:
        """Primary cloud targets followed by configured auxiliary targets."""
        auxiliary = tuple(getattr(self.model, "auxiliary_targets", ()) or ())
        return tuple(self.targets) + auxiliary


def load_sequence_context(
    site_id: str,
    model_config_path: Path,
    root: Path | None = None,
    *,
    feature_groups: dict[str, bool] | None = None,
    seed: int | None = None,
) -> SequenceContext:
    """Load configs and interim data, validate targets and derive the split."""
    base = Path(root) if root is not None else project_root()
    site = load_site(site_id, base)
    data_cfg = load_data(base)
    features = load_features(base)
    train = load_train(base)
    model = load_deep_model_config(model_config_path, base)
    if model.horizons_h is not None:
        features = replace(features, horizons_h=model.horizons_h)
    if seed is not None:
        model = replace(model, seed=int(seed))
    table, source = load_interim(site_id, base)

    groups = dict(features.feature_groups)
    groups.update(model.feature_groups)
    if feature_groups:
        groups.update({key: bool(value) for key, value in feature_groups.items()})

    missed_auxiliary = [
        name for name in getattr(model, "auxiliary_targets", ()) if name not in table.columns
    ]
    if missed_auxiliary:
        raise SequenceError(
            f"auxiliary target(s) missing from the interim table: {missed_auxiliary}; "
            "download/clean the variables or remove them from auxiliary_targets"
        )

    split = chronological_split(
        table.index,
        val_years=train.val_years,
        test_years=train.test_years,
        purge_gap_h=features.purge_gap_h,
    )
    requested = tuple(model.targets) or tuple(features.targets)
    targets = tuple(name for name in requested if name in table.columns)
    if not targets:
        raise SequenceError("no target column found; check configs/features.yaml")
    horizons = tuple(int(h) for h in features.horizons_h)
    climate = (
        maybe_site_climate_features(site_id, table.index, base)
        if groups.get("climate", False)
        else None
    )
    return SequenceContext(
        site=site,
        data=data_cfg,
        features=features,
        train=train,
        model=model,
        source=source,
        table=table,
        split=split,
        feature_groups=groups,
        targets=targets,
        horizons=horizons,
        climate=climate,
    )


def _model_seed(ctx: SequenceContext) -> int:
    return int(ctx.train.seed if ctx.model.seed is None else ctx.model.seed)


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


def _fingerprint(ctx: SequenceContext, data: SequenceData, seed: int) -> str:
    payload = {
        "site_id": ctx.site.site_id,
        "model": ctx.model.model,
        "params": ctx.model.params,
        "output": ctx.model.output,
        "loss": ctx.model.loss,
        "huber_delta": ctx.model.huber_delta,
        "targets": list(data.target_names),
        "horizons": list(data.horizons),
        "window_h": data.window_h,
        "channels": list(data.channel_names),
        "target_features": list(data.target_feature_names),
        "source": ctx.source,
        "splits": ctx.split.boundaries(),
        "seed": int(seed),
    }
    target_feature_scaler = getattr(data, "target_feature_scaler", None)
    if target_feature_scaler is not None:
        payload["target_feature_scaler"] = target_feature_scaler.payload()
    if ctx.model.quantiles:
        payload["quantiles"] = list(ctx.model.quantiles)
    auxiliary = tuple(getattr(ctx.model, "auxiliary_targets", ()) or ())
    if auxiliary:
        payload["auxiliary_targets"] = list(auxiliary)
    target_ranges = getattr(ctx.model, "target_ranges", None) or {}
    if target_ranges:
        payload["target_ranges"] = {
            str(name): [float(bounds[0]), float(bounds[1])]
            for name, bounds in target_ranges.items()
        }
    target_weights = getattr(ctx.model, "target_weights", None) or {}
    if target_weights:
        payload["target_weights"] = {
            str(name): float(weight) for name, weight in target_weights.items()
        }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _resolve_resume(base: Path, site_id: str, resume: str | None) -> tuple[str, Path, Path] | None:
    """Return ``(run_id, run_dir, checkpoint_dir)`` for ``--resume`` or None."""
    if resume is None:
        return None
    experiments_dir = base / "experiments" / site_id
    candidate = Path(resume)
    possible: list[Path] = []
    if candidate.is_absolute():
        possible.append(candidate)
    else:
        possible.extend([base / candidate, experiments_dir / candidate])
    resolved: Path | None = None
    for path in possible:
        if path.is_file() and path.name == CHECKPOINT_FILE:
            resolved = path.parent
            break
        if path.is_dir():
            if (path / CHECKPOINT_FILE).is_file():
                resolved = path
                break
            for child in (path / "checkpoints" / "last", path / "last"):
                if (child / CHECKPOINT_FILE).is_file():
                    resolved = child
                    break
            if resolved is not None:
                break
    if resolved is None:
        raise SequenceError(
            f"resume checkpoint not found for {resume!r}; pass a run id under "
            f"experiments/{site_id}/ or a checkpoint directory containing {CHECKPOINT_FILE}"
        )
    resolved = resolved.resolve()
    # Checkpoints live in experiments/<site_id>/<run_id>/checkpoints/<best|last>.
    if resolved.parent.name != "checkpoints":
        raise SequenceError(
            f"resume checkpoint must be a directory under checkpoints/ (e.g. "
            f"experiments/{site_id}/<run_id>/checkpoints/last)"
        )
    run_dir = resolved.parent.parent
    try:
        relative = run_dir.relative_to(experiments_dir.resolve())
    except ValueError as exc:
        raise SequenceError(
            f"resume checkpoint must be under experiments/{site_id}/<run_id>/checkpoints/"
        ) from exc
    parts = relative.parts
    if not parts:
        raise SequenceError("could not infer run id from resume checkpoint path")
    run_id = parts[0]
    canonical = experiments_dir / run_id
    return run_id, canonical, canonical / "checkpoints" / resolved.name


def _make_loader(torch, dataset: WindowedDataset, config: DeepModelConfig):
    # With shuffle=True the DataLoader uses the global torch RNG, which is
    # seeded at run start and restored from checkpoints on --resume.
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=int(config.batch_size),
        shuffle=bool(config.shuffle),
        num_workers=int(config.num_workers),
        drop_last=False,
    )


def _eval_loader(torch, dataset: WindowedDataset, config: DeepModelConfig):
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=int(config.batch_size),
        shuffle=False,
        num_workers=int(config.num_workers),
        drop_last=False,
    )


def _build_scheduler(torch, optimizer, spec: dict[str, Any], max_epochs: int):
    kind = spec.get("type", "none")
    if kind == "none":
        return None
    if kind == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(spec.get("factor", 0.5)),
            patience=int(spec.get("patience", 2)),
            min_lr=float(spec.get("min_lr", 0.0)),
        )
    if kind == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=int(spec.get("t_max", max_epochs)),
            eta_min=float(spec.get("eta_min", 0.0)),
        )
    raise SequenceError(f"unsupported lr_scheduler type {kind!r}")


def _move_batch(batch, device: str):
    return tuple(item.to(device=device) for item in batch)


def _median_quantile_index(levels: tuple[float, ...]) -> int:
    for index, level in enumerate(levels):
        if abs(float(level) - 0.5) <= 1e-9:
            return index
    raise SequenceError("quantiles must include 0.5 for the point forecast")


def _ordered_target_ranges(data: SequenceData) -> tuple[tuple[float, float], ...]:
    return tuple(data.target_ranges.get(name, (0.0, 100.0)) for name in data.target_names)


def _target_weight_vector(
    config: DeepModelConfig,
    target_names: tuple[str, ...],
) -> list[float] | None:
    """Per-target loss weights, or None when every weight is the default 1.0."""
    resolved = resolve_target_weights(config, target_names)
    values = [float(resolved[name]) for name in target_names]
    if all(abs(weight - 1.0) <= 1e-12 for weight in values):
        return None
    return values


def _clamp_to_ranges(
    torch,
    tensor,
    target_ranges: tuple[tuple[float, float], ...],
):
    shape = (1, len(target_ranges)) + (1,) * (tensor.ndim - 2)
    low = torch.tensor(
        [bounds[0] for bounds in target_ranges],
        dtype=tensor.dtype,
        device=tensor.device,
    ).view(shape)
    high = torch.tensor(
        [bounds[1] for bounds in target_ranges],
        dtype=tensor.dtype,
        device=tensor.device,
    ).view(shape)
    return torch.minimum(torch.maximum(tensor, low), high)


def _label_count(torch, mask_f, target_weights: list[float] | None) -> float:
    if target_weights is None:
        return float(mask_f.sum().detach().cpu())
    weight = torch.as_tensor(
        target_weights,
        dtype=mask_f.dtype,
        device=mask_f.device,
    ).view(1, -1, 1)
    return float((mask_f * weight).sum().detach().cpu())


def _evaluate_loss_and_mae(
    torch,
    model,
    loader,
    device: str,
    config: DeepModelConfig,
    *,
    target_weights: list[float] | None = None,
    target_ranges: tuple[tuple[float, float], ...] | None = None,
    primary_target_count: int | None = None,
) -> dict[str, float]:
    model.eval()
    loss_sum = 0.0
    loss_count = 0.0
    raw_count = 0.0
    abs_sum = 0.0
    abs_count = 0.0
    median_index = _median_quantile_index(config.quantiles) if config.quantiles else None
    with torch.no_grad():
        for batch in loader:
            x, target_features, y, mask = _move_batch(batch, device)
            prediction = model(x, target_features)
            mask_f = mask.to(dtype=prediction.dtype)
            raw_count += float(mask_f.sum().detach().cpu())
            count = _label_count(torch, mask_f, target_weights)
            if count <= 0.0:
                continue
            loss = masked_loss(
                prediction,
                y,
                mask,
                loss=config.loss,
                huber_delta=config.huber_delta,
                quantile_levels=config.quantiles or None,
                target_weights=target_weights,
            )
            loss_sum += float(loss.detach().cpu()) * count
            loss_count += count
            point = prediction[..., median_index] if median_index is not None else prediction
            if target_ranges is not None:
                clipped = _clamp_to_ranges(torch, point, target_ranges)
            else:
                clipped = point.clamp(0.0, 100.0)
            if primary_target_count is not None:
                clipped = clipped[:, :primary_target_count, :]
                y_eval = y[:, :primary_target_count, :]
                mask_eval = mask_f[:, :primary_target_count, :]
            else:
                y_eval = y
                mask_eval = mask_f
            abs_sum += float(((clipped - y_eval).abs() * mask_eval).sum().detach().cpu())
            abs_count += float(mask_eval.sum().detach().cpu())
    if loss_count <= 0.0:
        raise SequenceError("validation batch has no valid labels")
    if abs_count <= 0.0:
        raise SequenceError("validation split has no valid primary-target labels")
    return {
        "loss": loss_sum / loss_count,
        "mae": abs_sum / abs_count,
        "count": int(raw_count),
    }


def _predict_dataset(
    torch,
    model,
    dataset: WindowedDataset,
    config: DeepModelConfig,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(predictions, labels, masks)`` arrays over the dataset."""
    loader = _eval_loader(torch, dataset, config)
    preds: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            x, target_features, y, mask = _move_batch(batch, device)
            prediction = model.predict_percent(x, target_features)
            preds.append(prediction.detach().cpu().numpy())
            ys.append(y.detach().cpu().numpy())
            masks.append(mask.detach().cpu().numpy())
    if not preds:
        point_shape = (0, len(dataset.target_names), len(dataset.horizons))
        pred_shape = (*point_shape, len(config.quantiles)) if config.quantiles else point_shape
        return (
            np.zeros(pred_shape, dtype=np.float32),
            np.zeros(point_shape, dtype=np.float32),
            np.zeros(point_shape, dtype=bool),
        )
    return (
        np.concatenate(preds, axis=0),
        np.concatenate(ys, axis=0),
        np.concatenate(masks, axis=0),
    )


def _prediction_frames(
    data: SequenceData,
    dataset: WindowedDataset,
    predictions: np.ndarray,
    labels: np.ndarray,
    masks: np.ndarray,
    split_name: str,
    quantile_levels: tuple[float, ...] = (),
) -> pd.DataFrame:
    """Convert aligned model outputs to the Phase 4 predictions DataFrame shape.

    Quantile runs add ``y_q<level>`` columns and use the median quantile as
    ``y_pred``; point runs keep the exact original column set.
    """
    n_samples = len(dataset.issue_positions)
    n_horizons = len(data.horizons)
    levels = tuple(float(level) for level in quantile_levels)
    base_columns = [
        "issue_time",
        "target_time",
        "horizon_h",
        "y_true",
        "y_pred",
        "split",
        "target",
    ]
    q_columns = quantile_columns(levels)
    if n_samples == 0:
        return pd.DataFrame(columns=base_columns + q_columns)
    if levels:
        if predictions.ndim != 4 or predictions.shape[-1] != len(levels):
            raise SequenceError(
                f"quantile predictions must have shape (batch, targets, horizons, {len(levels)})"
            )
        median_index = _median_quantile_index(levels)
    else:
        if predictions.ndim != 3:
            raise SequenceError("point predictions must have shape (batch, targets, horizons)")
        median_index = -1
    positions = np.asarray(dataset.issue_positions, dtype=np.int64)
    horizon_values = np.asarray(data.horizons, dtype=np.int64)
    issue_idx = np.repeat(positions, n_horizons)
    horizon_idx = np.tile(np.arange(n_horizons), n_samples)
    target_pos = issue_idx + horizon_values[horizon_idx]
    table_len = len(data.table_index)
    time_index = data.table_index
    frames: list[pd.DataFrame] = []
    for target_index, target_name in enumerate(data.target_names):
        mask_flat = masks[:, target_index, :].reshape(-1).astype(bool)
        valid = mask_flat & (target_pos >= 0) & (target_pos < table_len)
        if not valid.any():
            continue
        rows = np.flatnonzero(valid)
        if levels:
            point_prediction = predictions[:, target_index, :, median_index].reshape(-1)
        else:
            point_prediction = predictions[:, target_index, :].reshape(-1)
        payload: dict[str, Any] = {
            "issue_time": pd.DatetimeIndex(time_index[issue_idx[rows]]),
            "target_time": pd.DatetimeIndex(time_index[target_pos[rows]]),
            "horizon_h": horizon_values[horizon_idx[rows]],
            "y_true": labels[:, target_index, :].reshape(-1)[rows],
            "y_pred": point_prediction[rows],
            "split": split_name,
            "target": target_name,
        }
        for quantile_index, level in enumerate(levels):
            payload[quantile_column(level)] = predictions[
                :, target_index, :, quantile_index
            ].reshape(-1)[rows]
        frames.append(pd.DataFrame(payload))
    if not frames:
        return pd.DataFrame(columns=base_columns + q_columns)
    return pd.concat(frames, ignore_index=True)


def _metrics_for(
    ctx: SequenceContext,
    predictions: pd.DataFrame,
    splits: tuple[str, ...],
) -> dict[str, Any]:
    timezone = ctx.site.timezone if ctx.site.timezone != "auto" else None
    all_targets = tuple(getattr(ctx, "all_targets", ctx.targets))
    report: dict[str, Any] = {}
    for split_name in splits:
        split_block = predictions[predictions["split"] == split_name]
        if split_block.empty:
            continue
        split_report: dict[str, Any] = {}
        for target in all_targets:
            block = split_block[split_block["target"] == target]
            if block.empty:
                continue
            wide = block.pivot_table(
                index="target_time", columns="horizon_h", values="y_pred", aggfunc="first"
            )
            wide = wide.rename(columns=lambda value: f"h_{int(value)}")
            for horizon in ctx.horizons:
                column = f"h_{horizon}"
                if column not in wide.columns:
                    wide[column] = np.nan
            wide = wide[[f"h_{horizon}" for horizon in ctx.horizons]].sort_index()
            actual = ctx.table[target]
            per_horizon = per_horizon_report(wide, actual)
            split_block_report: dict[str, Any] = {
                "per_horizon": per_horizon.to_dict(orient="records"),
                "overall": {
                    "mae": mae(actual.reindex(block["target_time"]), block["y_pred"]),
                    "rmse": rmse(actual.reindex(block["target_time"]), block["y_pred"]),
                    "bias": bias(actual.reindex(block["target_time"]), block["y_pred"]),
                    "n": int(len(block)),
                },
                "slices": {
                    key: frame.to_dict(orient="records")
                    for key, frame in slice_report(wide, actual, timezone).items()
                },
            }
            if ctx.model.quantiles:
                probabilistic = probabilistic_block(
                    block, "quantile", quantiles=ctx.model.quantiles
                )
                if probabilistic is not None:
                    split_block_report["probabilistic"] = probabilistic
            split_report[target] = split_block_report
        report[split_name] = split_report
    # Reorient to target -> split -> report, matching Phase 4 metrics.json.
    by_target: dict[str, Any] = {}
    for target in all_targets:
        by_target[target] = {
            split_name: report[split_name][target]
            for split_name in splits
            if split_name in report and target in report[split_name]
        }
    return by_target


def _config_payload(
    ctx: SequenceContext,
    data: SequenceData,
    seed: int,
    resolved_device: str,
) -> dict[str, Any]:
    return _jsonable(
        {
            "site": asdict(ctx.site),
            "data": {"source": ctx.data.source, "interim_dir": ctx.data.interim_dir},
            "features": asdict(ctx.features),
            "train": asdict(ctx.train),
            "model": asdict(ctx.model),
            "targets": list(data.target_names),
            "primary_targets": list(ctx.targets),
            "horizons_h": list(data.horizons),
            "window_h": data.window_h,
            "channels": list(data.channel_names),
            "target_features": list(data.target_feature_names),
            "feature_groups": ctx.feature_groups,
            "purge_gap_h": ctx.features.purge_gap_h,
            "splits": ctx.split.boundaries(),
            "seed": int(seed),
            "device": resolved_device,
        }
    )


def _render_metrics_md(metrics: dict[str, Any]) -> str:
    lines = [
        f"# {metrics['model']} ({metrics.get('experiment_name', metrics['model'])}) — "
        f"{metrics['site_id']} — {metrics['run_id']}",
        "",
        f"Source: `{metrics['source']}` · device: `{metrics['device']}` · "
        f"threads: {metrics.get('threads')} · git: `{metrics['git_hash']}`",
        f"Splits: `{json.dumps(metrics['splits'])}`",
        f"Window: {metrics.get('window_h')} h · output: `{metrics.get('output')}` · "
        f"loss: `{metrics.get('loss')}`",
        *(
            [f"Task: `quantile` · quantiles: `{metrics.get('quantiles')}`"]
            if metrics.get("quantiles")
            else []
        ),
        "",
        "Validation was used for early stopping and LR scheduling; "
        "**test is the honest hold-out**.",
        "",
    ]
    training = metrics.get("training", {})
    if training:
        best_mae = training.get("best_val_mae")
        best_mae_text = f"{float(best_mae):.3f}" if best_mae is not None else "n/a"
        lines.append(
            f"Training: {training.get('epochs_run')} epoch(s), best epoch "
            f"{training.get('best_epoch')}, best val MAE {best_mae_text}, "
            f"early_stopped={training.get('early_stopped')}, "
            f"{training.get('parameter_count')} parameters."
        )
        lines.append("")
    for target, block in metrics["target_metrics"].items():
        lines.append(f"## `{target}`")
        for split_name in SPLIT_NAMES:
            if split_name not in block:
                continue
            overall = block[split_name]["overall"]
            lines.append(
                f"- **{split_name}**: MAE {overall['mae']:.3f} · RMSE {overall['rmse']:.3f} "
                f"· bias {overall['bias']:+.3f} · n {overall['n']}"
            )
            per_horizon = {
                row["horizon_h"]: round(row["mae"], 2) for row in block[split_name]["per_horizon"]
            }
            lines.append(f"  - MAE/h: {per_horizon}")
            probabilistic = block[split_name].get("probabilistic")
            if probabilistic is not None:
                lines.extend(
                    probabilistic_markdown_lines(
                        target,
                        split_name,
                        probabilistic,
                        metrics.get("task", "regression"),
                    )
                )
        lines.append("")
    for warning in metrics.get("warnings") or []:
        lines.append(f"- Warning: {warning}")
    if metrics.get("warnings"):
        lines.append("")
    if metrics.get("plots"):
        lines.append("Calibration plots:")
        lines.extend(f"- `{path}`" for path in metrics["plots"])
        lines.append("")
    lines.append(
        "Next: run `python -m cloudcast evaluate --site "
        f"{metrics['site_id']} --run {metrics['run_id']}` for the baseline comparison."
    )
    return "\n".join(lines)


def write_sequence_experiment(
    ctx: SequenceContext,
    data: SequenceData,
    run_id: str,
    metrics: dict[str, Any],
    predictions: pd.DataFrame,
    out_dir: Path,
    *,
    seed: int,
    resolved_device: str,
) -> dict[str, Path]:
    """Write config, metrics, predictions and notes for one sequence run."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    config_path = out_dir / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(_config_payload(ctx, data, seed, resolved_device), sort_keys=False),
        encoding="utf-8",
    )
    paths["config"] = config_path

    git_path = out_dir / "git_hash.txt"
    git_path.write_text(metrics["git_hash"] + "\n", encoding="utf-8")
    paths["git_hash"] = git_path

    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(_jsonable(metrics), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    paths["metrics_json"] = metrics_path

    md_path = out_dir / "metrics.md"
    md_path.write_text(_render_metrics_md(metrics), encoding="utf-8", newline="\n")
    paths["metrics_md"] = md_path

    predictions_path = out_dir / "predictions.parquet"
    predictions.to_parquet(predictions_path, index=False)
    paths["predictions"] = predictions_path

    notes_path = out_dir / "notes.md"
    notes_path.write_text(
        "\n".join(
            [
                f"# Run {run_id}",
                "",
                f"Hypothesis: {metrics['model']} sequence model ({metrics.get('experiment_name')}) "
                "beats persistence and climatology at 3-24 h on the test split.",
                "",
                f"Model: `{metrics['model']}` · window {metrics.get('window_h')} h · "
                f"output `{metrics.get('output')}` · loss `{metrics.get('loss')}` · "
                f"horizons {metrics['horizons_h']} · targets {list(metrics['targets'])}.",
                f"Splits: `{json.dumps(metrics['splits'])}`.",
                "",
                "Validation selected early stopping / LR schedule; the test split was "
                "evaluated once. Do not tune on test.",
                "",
                "Next: `python -m cloudcast evaluate --site "
                f"{metrics['site_id']} --run {run_id}` and review `comparison.md`.",
                "",
            ]
        ),
        encoding="utf-8",
        newline="\n",
    )
    paths["notes"] = notes_path
    return paths


def run_sequence_training(
    site_id: str,
    model_config_path: Path,
    root: Path | None = None,
    *,
    device: str = "auto",
    resume: str | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Train one sequence run end to end (human-run; never called by default tests)."""
    base = Path(root) if root is not None else project_root()
    ctx = load_sequence_context(site_id, model_config_path, base, seed=seed)
    config = ctx.model
    run_seed = _model_seed(ctx)
    resolved_device = get_device(device)
    torch, _, _ = require_torch()

    set_seed(run_seed)
    torch.set_num_threads(int(config.num_threads))
    all_targets = ctx.all_targets
    data = build_sequence_data(
        ctx.table,
        ctx.features,
        ctx.site,
        ctx.split,
        targets=all_targets,
        horizons=ctx.horizons,
        window_h=config.window_h,
        feature_groups=ctx.feature_groups,
        climate_features=ctx.climate,
        target_ranges=resolve_target_ranges(config, all_targets),
    )
    target_weights = _target_weight_vector(config, data.target_names)
    target_ranges = _ordered_target_ranges(data)
    primary_target_count = len(ctx.targets)
    train_dataset = data.dataset_for(
        ctx.split.train,
        stride=config.train_stride_h,
        max_windows=config.max_train_windows,
        seed=run_seed,
    )
    val_dataset = data.dataset_for(ctx.split.val)
    test_dataset = data.dataset_for(ctx.split.test)
    if len(train_dataset) == 0 or len(val_dataset) == 0 or len(test_dataset) == 0:
        raise SequenceError(
            "empty sequence dataset: "
            f"train={len(train_dataset)} val={len(val_dataset)} test={len(test_dataset)}; "
            f"check window_h={config.window_h} against the split history"
        )

    experiments_dir = base / "experiments" / site_id
    resume_info = _resolve_resume(base, site_id, resume)
    if resume_info is not None:
        run_id, run_dir, resume_checkpoint = resume_info
    else:
        run_id = unique_run_id(base, experiments_dir)
        run_dir = experiments_dir / run_id
        resume_checkpoint = None
    models_dir = base / "models" / site_id / run_id / "sequence"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = run_dir / "checkpoints"
    train_log_path = run_dir / "train_log.jsonl"

    fingerprint = _fingerprint(ctx, data, run_seed)
    checkpoint_metadata = {
        "site_id": ctx.site.site_id,
        "run_id": run_id,
        "model": config.model,
        "fingerprint": fingerprint,
        "source": ctx.source,
        "splits": ctx.split.boundaries(),
    }

    model = build_sequence_model(
        config.model,
        input_channels=len(data.channel_names),
        num_targets=len(data.target_names),
        horizons=data.horizons,
        target_feature_dim=len(data.target_feature_names),
        params=config.params,
        output_mode=config.output,
        quantile_levels=config.quantiles or None,
        target_ranges=target_ranges,
        window_h=int(data.window_h),
    )
    parameter_count = count_parameters(model)
    model.to(device=resolved_device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
    )
    scheduler = _build_scheduler(torch, optimizer, config.lr_scheduler, config.max_epochs)

    start_epoch = 0
    best_epoch: int | None = None
    best_val_mae = float("inf")
    best_val_loss = float("inf")
    best_val_score = float("inf")
    selection_metric = "val_loss" if config.quantiles else "val_mae"
    patience = 0
    history: list[dict[str, Any]] = []
    early_stopped = False
    if resume_checkpoint is not None:
        checkpoint_path = Path(resume_checkpoint)
        if not (checkpoint_path / CHECKPOINT_FILE).is_file():
            raise SequenceError(f"resume checkpoint not found: {checkpoint_path}")
        existing = json.loads((checkpoint_path / CHECKPOINT_FILE).read_text(encoding="utf-8"))
        saved_fingerprint = (existing.get("metadata") or {}).get("fingerprint")
        if saved_fingerprint != fingerprint:
            raise SequenceError(
                "resume checkpoint does not match the current site/config/targets/window/seed"
            )
        payload = load_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            device=resolved_device,
            restore_rng=True,
        )
        if scheduler is not None and payload.get("scheduler_state") is not None:
            scheduler.load_state_dict(payload["scheduler_state"])
        start_epoch = int(payload.get("epoch", -1)) + 1
        best_epoch = payload.get("best_epoch")
        if payload.get("best_val_mae") is not None:
            best_val_mae = float(payload["best_val_mae"])
        if payload.get("best_val_loss") is not None:
            best_val_loss = float(payload["best_val_loss"])
        if payload.get("best_val_score") is not None:
            best_val_score = float(payload["best_val_score"])
        elif not config.quantiles and payload.get("best_val_mae") is not None:
            best_val_score = float(payload["best_val_mae"])
        patience = int(payload.get("patience", 0))
        history = list(payload.get("history") or [])

    train_loader = _make_loader(torch, train_dataset, config)
    val_loader = _eval_loader(torch, val_dataset, config)
    if resume is None or not train_log_path.is_file():
        train_log_path.write_text("", encoding="utf-8")

    epochs_run_this_call = 0
    for epoch in range(start_epoch, int(config.max_epochs)):
        epoch_started = time.perf_counter()
        lr_used = float(optimizer.param_groups[0]["lr"])
        model.train()
        train_loss_sum = 0.0
        train_count = 0.0
        for batch in train_loader:
            x, target_features, y, mask = _move_batch(batch, resolved_device)
            prediction = model(x, target_features)
            mask_f = mask.to(dtype=prediction.dtype)
            count = _label_count(torch, mask_f, target_weights)
            if count <= 0.0:
                continue
            loss = masked_loss(
                prediction,
                y,
                mask,
                loss=config.loss,
                huber_delta=config.huber_delta,
                quantile_levels=config.quantiles or None,
                target_weights=target_weights,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if config.gradient_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.gradient_clip_norm))
            optimizer.step()
            train_loss_sum += float(loss.detach().cpu()) * count
            train_count += count
        if train_count <= 0.0:
            raise SequenceError("training split has no valid labels")
        train_loss = train_loss_sum / train_count
        val_stats = _evaluate_loss_and_mae(
            torch,
            model,
            val_loader,
            resolved_device,
            config,
            target_weights=target_weights,
            target_ranges=target_ranges,
            primary_target_count=primary_target_count,
        )
        val_loss = float(val_stats["loss"])
        val_mae = float(val_stats["mae"])
        score = val_loss if selection_metric == "val_loss" else val_mae
        if scheduler is not None:
            if config.lr_scheduler.get("type") == "plateau":
                scheduler.step(score)
            else:
                scheduler.step()
        improved = score < best_val_score - float(config.early_stopping_min_delta)
        if improved:
            best_val_score = score
            best_val_loss = val_loss
            best_val_mae = val_mae
            best_epoch = epoch
            patience = 0
        else:
            patience += 1
        seconds = time.perf_counter() - epoch_started
        record = {
            "epoch": int(epoch),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_mae": val_mae,
            "selection_metric": selection_metric,
            "selection_score": score,
            "lr": lr_used,
            "seconds": seconds,
            "improved": bool(improved),
            "n_train": int(len(train_dataset)),
            "n_val": int(val_stats["count"]),
            "device": resolved_device,
            "threads": int(config.num_threads),
        }
        history.append(record)
        with train_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(_jsonable(record), sort_keys=True) + "\n")
        epochs_run_this_call += 1

        rng_state = capture_rng_state()
        common = {
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_val_mae": best_val_mae,
            "best_val_loss": best_val_loss if np.isfinite(best_val_loss) else None,
            "best_val_score": best_val_score if np.isfinite(best_val_score) else None,
            "selection_metric": selection_metric,
            "patience": patience,
            "history": history,
            "scheduler": scheduler,
            "metadata": checkpoint_metadata,
            "rng_state": rng_state,
        }
        save_checkpoint(checkpoints_dir / "last", model, optimizer, **common)
        if improved:
            save_checkpoint(checkpoints_dir / "best", model, optimizer, **common)
        if patience >= int(config.early_stopping_patience):
            early_stopped = True
            break

    best_checkpoint = checkpoints_dir / "best"
    if not (best_checkpoint / CHECKPOINT_FILE).is_file():
        best_checkpoint = checkpoints_dir / "last"
    if not (best_checkpoint / CHECKPOINT_FILE).is_file():
        raise SequenceError("training finished without any checkpoint")
    load_checkpoint(best_checkpoint, model, device=resolved_device, restore_rng=False)

    prediction_frames: list[pd.DataFrame] = []
    for split_name, dataset in (("val", val_dataset), ("test", test_dataset)):
        preds, labels, masks = _predict_dataset(torch, model, dataset, config, resolved_device)
        prediction_frames.append(
            _prediction_frames(
                data,
                dataset,
                preds,
                labels,
                masks,
                split_name,
                config.quantiles,
            )
        )
    predictions = pd.concat(prediction_frames, ignore_index=True)
    target_metrics = _metrics_for(ctx, predictions, SPLIT_NAMES)

    last_record = history[-1] if history else {}
    metrics: dict[str, Any] = {
        "site_id": site_id,
        "run_id": run_id,
        "model": config.model,
        "experiment_name": config.experiment_name,
        "task": "quantile" if config.quantiles else "regression",
        "quantiles": list(config.quantiles),
        "source": ctx.source,
        "device": resolved_device,
        "threads": int(config.num_threads),
        "git_hash": git_hash(base),
        "created_utc": datetime.now(UTC).isoformat(),
        "seed": run_seed,
        "purge_gap_h": ctx.features.purge_gap_h,
        "splits": ctx.split.boundaries(),
        "targets": list(data.target_names),
        "primary_targets": list(ctx.targets),
        "auxiliary_targets": list(getattr(config, "auxiliary_targets", ()) or ()),
        "target_ranges": {
            name: [float(bounds[0]), float(bounds[1])]
            for name, bounds in data.target_ranges.items()
        },
        "target_weights": resolve_target_weights(config, data.target_names),
        "horizons_h": list(data.horizons),
        "window_h": int(data.window_h),
        "output": config.output,
        "loss": config.loss,
        "huber_delta": config.huber_delta,
        "feature_count": int(len(data.channel_names)),
        "channel_names": list(data.channel_names),
        "target_feature_names": list(data.target_feature_names),
        "feature_groups": ctx.feature_groups,
        "model_params": config.params,
        "early_stopping_patience": int(config.early_stopping_patience),
        "training": {
            "epochs_run": len(history),
            "epochs_this_call": epochs_run_this_call,
            "best_epoch": best_epoch,
            "selection_metric": selection_metric,
            "best_val_score": best_val_score if np.isfinite(best_val_score) else None,
            "best_val_mae": best_val_mae if np.isfinite(best_val_mae) else None,
            "best_val_loss": best_val_loss if np.isfinite(best_val_loss) else None,
            "early_stopped": bool(early_stopped),
            "last_train_loss": last_record.get("train_loss"),
            "last_val_loss": last_record.get("val_loss"),
            "last_val_mae": last_record.get("val_mae"),
            "parameter_count": parameter_count,
            "resumed": resume is not None,
            "history": history,
        },
        "target_metrics": target_metrics,
    }
    warnings: list[str] = []
    try:
        plot_paths = generate_calibration_plots(metrics, run_dir / "plots", metrics["task"])
    except MissingDependencyError as exc:
        plot_paths = []
        warnings.append(str(exc))
    metrics["plots"] = [str(Path(path).relative_to(run_dir)) for path in plot_paths]
    metrics["warnings"] = warnings
    write_sequence_experiment(
        ctx,
        data,
        run_id,
        metrics,
        predictions,
        run_dir,
        seed=run_seed,
        resolved_device=resolved_device,
    )

    bundle = SequenceModelBundle(
        model_kind=config.model,
        arch_params=dict(config.params),
        output_mode=config.output,
        window_h=int(data.window_h),
        channel_names=data.channel_names,
        target_feature_names=data.target_feature_names,
        target_names=data.target_names,
        horizons=data.horizons,
        scaler=data.scaler,
        target_ranges=data.target_ranges,
        target_feature_scaler=data.target_feature_scaler,
        site={
            "site_id": ctx.site.site_id,
            "latitude": ctx.site.latitude,
            "longitude": ctx.site.longitude,
            "timezone": ctx.site.timezone,
        },
        metadata={
            "run_id": run_id,
            "task": metrics["task"],
            "quantiles": list(config.quantiles),
            "primary_targets": list(ctx.targets),
            "auxiliary_targets": list(getattr(config, "auxiliary_targets", ()) or ()),
            "target_weights": resolve_target_weights(config, data.target_names),
            "source": ctx.source,
            "seed": run_seed,
            "purge_gap_h": ctx.features.purge_gap_h,
            "split": ctx.split.boundaries(),
            "output": config.output,
            "loss": config.loss,
            "splits": ctx.split.boundaries(),
            "git_hash": metrics["git_hash"],
        },
        model=model,
        device=resolved_device,
        quantile_levels=config.quantiles,
    )
    bundle.save(models_dir)
    metrics["bundle_dir"] = str(models_dir)
    metrics["run_dir"] = str(run_dir)
    metrics["models_dir"] = str(models_dir)
    return metrics
