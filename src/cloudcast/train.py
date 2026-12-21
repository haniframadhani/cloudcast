"""Train tabular multi-horizon models (TASKS.md Phase 4, human-run).

``python -m cloudcast train --site <site_id> --config configs/lgbm_baseline.yaml``
builds causal features, trains one model per (target, horizon) on the
chronological train split, uses validation only for early stopping and the
optional hyper-parameter search, evaluates the test split once, and writes a
complete experiment record under ``experiments/<site_id>/<run_id>/`` plus the
fitted bundles under ``models/<site_id>/<run_id>/``.

Agents never execute this module on real data (AGENTS.md rule 11).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from cloudcast.data.climate import maybe_site_climate_features
from cloudcast.data.nwp import NwpError, maybe_site_nwp_features
from cloudcast.features.build import load_interim
from cloudcast.features.dataset import build_direct_dataset, issue_index_for_targets
from cloudcast.features.lags import build_issue_features
from cloudcast.models.dependencies import MissingDependencyError
from cloudcast.models.gbm import (
    fit_lightgbm,
    fit_lightgbm_classifier,
    fit_quantile_lightgbm,
    search_lightgbm,
    shap_importance,
)
from cloudcast.models.linear import fit_ridge
from cloudcast.models.split import Split, chronological_split
from cloudcast.models.tabular_bundle import TabularModelBundle
from cloudcast.probabilistic import (
    attach_classification,
    attach_quantiles,
    probabilistic_block,
    probabilistic_markdown_lines,
)
from cloudcast.utils.config import (
    FEATURE_GROUPS,
    DataConfig,
    FeaturesConfig,
    ModelConfig,
    SiteConfig,
    TrainConfig,
    load_data,
    load_features,
    load_model_config,
    load_site,
    load_train,
    project_root,
)
from cloudcast.utils.device import get_device
from cloudcast.utils.metrics import (
    CLASS_BINS,
    CLASS_LABELS,
    bias,
    mae,
    per_horizon_report,
    rmse,
    slice_report,
)
from cloudcast.utils.plots import generate_calibration_plots
from cloudcast.utils.repro import unique_run_id

SPLIT_NAMES = ("val", "test")


@dataclass(frozen=True)
class TrainingContext:
    """Everything a run needs, loaded once and reused across targets."""

    site: SiteConfig
    data: DataConfig
    features: FeaturesConfig
    train: TrainConfig
    model: ModelConfig
    source: str
    table: pd.DataFrame
    issue: pd.DataFrame
    group_map: dict[str, str]
    split: Split
    feature_groups: dict[str, bool]
    targets: tuple[str, ...]
    horizons: tuple[int, ...]
    climate: pd.DataFrame | None = None
    nwp: pd.DataFrame | None = None
    nwp_config: Any | None = None


def load_context(
    site_id: str,
    model_config_path: Path,
    root: Path | None = None,
    *,
    feature_groups: dict[str, bool] | None = None,
) -> TrainingContext:
    """Load configs, interim data and build the causal issue-time features."""
    base = Path(root) if root is not None else project_root()
    site = load_site(site_id, base)
    data = load_data(base)
    features = load_features(base)
    train = load_train(base)
    model = load_model_config(model_config_path, base)
    if model.horizons_h is not None:
        features = replace(features, horizons_h=model.horizons_h)
    if model.multi_horizon != "per_horizon":
        raise ValueError(
            "multi_horizon: long is not implemented for training yet; use "
            "per_horizon (the direct dataset builder can still emit long frames)"
        )
    table, source = load_interim(site_id, base)

    groups = dict(features.feature_groups)
    groups.update(model.feature_groups)
    if feature_groups:
        groups.update({key: bool(value) for key, value in feature_groups.items()})
    climate = (
        maybe_site_climate_features(site_id, table.index, base)
        if groups.get("climate", False)
        else None
    )
    issue, group_map = build_issue_features(
        table,
        features,
        site,
        feature_groups=groups,
        climate_features=climate,
    )
    horizons = tuple(features.horizons_h)
    nwp: pd.DataFrame | None = None
    nwp_config = None
    if model.use_nwp:
        nwp_result = maybe_site_nwp_features(site_id, horizons, base)
        if nwp_result is None:
            raise NwpError(
                "use_nwp is true but configs/nwp.yaml was not found; add the NWP config "
                "and run `download-nwp` and `clean-nwp` first"
            )
        nwp, nwp_config = nwp_result

    split = chronological_split(
        table.index,
        val_years=train.val_years,
        test_years=train.test_years,
        purge_gap_h=features.purge_gap_h,
    )
    targets = tuple(model.targets) or tuple(features.targets)
    targets = tuple(name for name in targets if name in table.columns)
    if not targets:
        raise ValueError("no target column found; check configs/features.yaml")
    return TrainingContext(
        site=site,
        data=data,
        features=features,
        train=train,
        model=model,
        source=source,
        table=table,
        issue=issue,
        group_map=group_map,
        split=split,
        feature_groups=groups,
        targets=targets,
        horizons=horizons,
        climate=climate,
        nwp=nwp,
        nwp_config=nwp_config,
    )


def _split_index(ctx: TrainingContext, name: str) -> pd.DatetimeIndex:
    if name == "train":
        return ctx.split.train
    if name == "val":
        return ctx.split.val
    if name == "test":
        return ctx.split.test
    raise ValueError(f"unknown split {name!r}")


def _dataset_for(
    ctx: TrainingContext,
    target: str,
    horizon: int,
    split_name: str,
    feature_groups: dict[str, bool],
):
    target_index = _split_index(ctx, split_name)
    issue_index = issue_index_for_targets(target_index, horizon, ctx.issue.index)
    return build_direct_dataset(
        ctx.issue,
        ctx.table,
        ctx.features,
        ctx.site,
        [horizon],
        issue_index=issue_index,
        targets=[target],
        feature_groups=feature_groups,
        horizon_features=ctx.nwp,
    )


def _arrays(dataset, target: str) -> tuple[np.ndarray, np.ndarray]:
    X = dataset.X().to_numpy()
    y = dataset.y(target).to_numpy(dtype=float)
    finite = np.isfinite(y)
    return X[finite], y[finite]


def _subsample(
    X: np.ndarray, y: np.ndarray, max_rows: int | None, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    if max_rows is None or len(y) <= max_rows:
        return X, y
    chosen = np.random.default_rng(seed).choice(len(y), size=int(max_rows), replace=False)
    chosen.sort()
    return X[chosen], y[chosen]


def _model_seed(ctx: TrainingContext) -> int:
    return ctx.train.seed if ctx.model.seed is None else ctx.model.seed


def _search_params(
    ctx: TrainingContext,
    target: str,
    feature_groups: dict[str, bool],
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    """Random search on validation horizons only (never touches test)."""
    search = ctx.model.search
    if ctx.model.model != "lightgbm" or ctx.model.task != "regression" or not search.get("enabled"):
        return dict(ctx.model.params), [], "fixed"
    horizons = tuple(search.get("horizons_h") or ctx.horizons)
    train_sets: list[tuple[np.ndarray, np.ndarray]] = []
    val_sets: list[tuple[np.ndarray, np.ndarray]] = []
    feature_names: tuple[str, ...] = ()
    for horizon in horizons:
        train_dataset = _dataset_for(ctx, target, horizon, "train", feature_groups)
        val_dataset = _dataset_for(ctx, target, horizon, "val", feature_groups)
        feature_names = train_dataset.feature_names
        X_train, y_train = _arrays(train_dataset, target)
        X_val, y_val = _arrays(val_dataset, target)
        train_sets.append((X_train, y_train))
        val_sets.append((X_val, y_val))
    best, score, trials = search_lightgbm(
        train_sets,
        val_sets,
        feature_names,
        base_params=ctx.model.params,
        grid=search["param_grid"],
        n_trials=int(search["n_trials"]),
        num_boost_round=ctx.model.num_boost_round,
        early_stopping_rounds=ctx.model.early_stopping_rounds,
        seed=_model_seed(ctx),
    )
    return best, trials, f"random_search(val_mae={score:.4f})"


def _importance(
    model, feature_names: tuple[str, ...], kind: str, importance_type: str = "gain"
) -> pd.DataFrame:
    if kind == "lightgbm":
        frame = model.importance(importance_type)
        return frame.sort_values("importance", ascending=False, ignore_index=True)
    coefficients = np.abs(np.asarray(model.coef, dtype=float))
    frame = pd.DataFrame({"feature": list(feature_names), "importance": coefficients})
    return frame.sort_values("importance", ascending=False, ignore_index=True)


def _prediction_frame(dataset, target: str, split_name: str) -> pd.DataFrame:
    y_all = dataset.y(target).to_numpy(dtype=float)
    mask = np.isfinite(y_all)
    frame = dataset.frame.loc[mask, ["issue_time", "target_time", "horizon_h"]].copy()
    frame["y_true"] = y_all[mask]
    frame["split"] = split_name
    frame["target"] = target
    return frame.reset_index(drop=True)


def _fit_one(
    ctx: TrainingContext,
    target: str,
    horizon: int,
    feature_groups: dict[str, bool],
    *,
    params: dict[str, Any],
    save_root: Path | None,
    seed: int,
    splits: tuple[str, ...] = SPLIT_NAMES,
) -> dict[str, Any]:
    train_dataset = _dataset_for(ctx, target, horizon, "train", feature_groups)
    val_dataset = _dataset_for(ctx, target, horizon, "val", feature_groups)
    feature_names = train_dataset.feature_names
    X_train, y_train = _arrays(train_dataset, target)
    X_val, y_val = _arrays(val_dataset, target)
    val_frame = _prediction_frame(val_dataset, target, "val")
    # The long-format frames are large; free them before the model's own arrays.
    del train_dataset, val_dataset
    if len(y_train) < 2 or len(y_val) < 2:
        raise ValueError(f"{target} h={horizon}: not enough train/val rows")

    X_train, y_train = _subsample(X_train, y_train, ctx.model.max_train_rows, seed)
    task = ctx.model.task
    bundle_kind = ctx.model.model
    if task == "quantile":
        model = fit_quantile_lightgbm(
            X_train,
            y_train,
            feature_names,
            quantiles=ctx.model.quantiles,
            params=params,
            num_boost_round=ctx.model.num_boost_round,
            early_stopping_rounds=ctx.model.early_stopping_rounds,
            X_val=X_val,
            y_val=y_val,
            seed=seed,
        )
        bundle_kind = "lightgbm_quantile"
        info: dict[str, Any] = {
            "best_iteration": model.best_iteration,
            "best_iterations": model.best_iterations,
            "params": params,
            "quantiles": list(ctx.model.quantiles),
        }
    elif task == "classification":
        model = fit_lightgbm_classifier(
            X_train,
            y_train,
            feature_names,
            bins=CLASS_BINS,
            calibration=ctx.model.calibration,
            params=params,
            num_boost_round=ctx.model.num_boost_round,
            early_stopping_rounds=ctx.model.early_stopping_rounds,
            X_val=X_val,
            y_val=y_val,
            seed=seed,
        )
        bundle_kind = "lightgbm_classifier"
        info = {
            "best_iteration": model.best_iteration,
            "params": params,
            "calibration": dict(getattr(model, "calibration", {}) or {}),
            "temperature": float(getattr(model, "temperature", 1.0)),
        }
    elif ctx.model.model == "ridge":
        model = fit_ridge(X_train, y_train, feature_names, alpha=ctx.model.alpha)
        info = {"alpha": ctx.model.alpha}
    else:
        model = fit_lightgbm(
            X_train,
            y_train,
            feature_names,
            params=params,
            num_boost_round=ctx.model.num_boost_round,
            early_stopping_rounds=ctx.model.early_stopping_rounds,
            X_val=X_val,
            y_val=y_val,
            seed=seed,
        )
        info = {"best_iteration": model.best_iteration, "params": params}
    info.update(
        {
            "n_train": int(len(y_train)),
            "n_val": int(len(y_val)),
            "feature_count": int(len(feature_names)),
        }
    )
    del X_train, y_train
    bias_offset = 0.0
    if ctx.model.calibrate_bias and task == "regression":
        raw_val = np.asarray(model.predict(X_val), dtype=float)
        bias_offset = bias(y_val, raw_val)
        info["bias_offset"] = bias_offset
        info["val_bias_after"] = bias(y_val, np.clip(raw_val - bias_offset, 0.0, 100.0))
    shap_frame: pd.DataFrame | None = None
    if (
        task == "regression"
        and ctx.model.model == "lightgbm"
        and ctx.model.shap_max_rows is not None
        and horizon == ctx.horizons[0]
    ):
        # TreeSHAP explains one horizon only: it is an interpretation aid, not a
        # model input, and the result never feeds a metric.
        shap_frame = shap_importance(model, X_val, max_rows=ctx.model.shap_max_rows, seed=seed)

    bundle = TabularModelBundle(
        kind=bundle_kind,
        target=target,
        feature_names=feature_names,
        horizons=(horizon,),
        site={
            "site_id": ctx.site.site_id,
            "latitude": ctx.site.latitude,
            "longitude": ctx.site.longitude,
            "timezone": ctx.site.timezone,
        },
        metadata={
            "horizon_h": horizon,
            "source": ctx.source,
            "purge_gap_h": ctx.features.purge_gap_h,
            "split": ctx.split.boundaries(),
            **info,
        },
        model=model,
        bias=bias_offset,
        quantiles=ctx.model.quantiles if task == "quantile" else (),
        class_labels=CLASS_LABELS if task == "classification" else (),
        bins=CLASS_BINS if task == "classification" else (),
        temperature=(
            float(getattr(model, "temperature", 1.0)) if task == "classification" else 1.0
        ),
    )
    if save_root is not None:
        bundle.save(save_root / target / f"h_{horizon:02d}")

    predictions: dict[str, pd.DataFrame] = {}
    for split_name in splits:
        if split_name == "val":
            frame, X_pred = val_frame.copy(), X_val
        else:
            dataset = _dataset_for(ctx, target, horizon, split_name, feature_groups)
            X_pred, _ = _arrays(dataset, target)
            frame = _prediction_frame(dataset, target, split_name)
            del dataset
        if task == "quantile":
            frame["y_pred"] = bundle.predict(X_pred)
            frame = attach_quantiles(frame, bundle.predict_quantiles(X_pred), ctx.model.quantiles)
        elif task == "classification":
            frame["y_pred"] = bundle.predict(X_pred)
            frame = attach_classification(frame, bundle.predict_proba(X_pred))
        else:
            frame["y_pred"] = bundle.predict(X_pred)
        predictions[split_name] = frame

    return {
        "bundle": bundle,
        "info": info,
        "predictions": predictions,
        "importance": _importance(model, feature_names, ctx.model.model, ctx.model.importance_type),
        "shap": shap_frame,
    }


def _metrics_for(
    ctx: TrainingContext,
    target: str,
    predictions: pd.DataFrame,
    splits: tuple[str, ...],
    timezone: str | None,
) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for split_name in splits:
        block = predictions[predictions["split"] == split_name]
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
        split_report: dict[str, Any] = {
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
        probabilistic = probabilistic_block(
            block,
            ctx.model.task,
            quantiles=ctx.model.quantiles,
            bins=CLASS_BINS,
        )
        if probabilistic is not None:
            split_report["probabilistic"] = probabilistic
        report[split_name] = split_report
    return report


def _train_target(
    ctx: TrainingContext,
    target: str,
    feature_groups: dict[str, bool],
    *,
    splits: tuple[str, ...] = SPLIT_NAMES,
    save_root: Path | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    seed = _model_seed(ctx)
    if params is None:
        params, search_trials, params_source = _search_params(ctx, target, feature_groups)
    else:
        search_trials, params_source = [], "provided"
    importance_frames: list[pd.DataFrame] = []
    training: dict[str, Any] = {}
    prediction_frames: list[pd.DataFrame] = []
    shap_frame: pd.DataFrame | None = None
    for horizon in ctx.horizons:
        result = _fit_one(
            ctx,
            target,
            horizon,
            feature_groups,
            params=params,
            save_root=save_root,
            seed=seed,
            splits=splits,
        )
        prediction_frames.extend(
            result["predictions"][name] for name in splits if name in result["predictions"]
        )
        training[str(horizon)] = result["info"]
        importance_frames.append(result["importance"])
        if shap_frame is None and result.get("shap") is not None:
            shap_frame = result["shap"]
    predictions = pd.concat(prediction_frames, ignore_index=True)
    importance = (
        pd.concat(importance_frames, ignore_index=True)
        .groupby("feature", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False, ignore_index=True)
    )
    timezone = ctx.site.timezone if ctx.site.timezone != "auto" else None
    metrics = _metrics_for(ctx, target, predictions, splits, timezone)
    return {
        "predictions": predictions,
        "metrics": metrics,
        "importance": importance,
        "shap": shap_frame,
        "training": training,
        "params": params,
        "params_source": params_source,
        "search_trials": search_trials,
    }


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


def _config_payload(ctx: TrainingContext) -> dict[str, Any]:
    payload = {
        "site": asdict(ctx.site),
        "data": {"source": ctx.data.source, "interim_dir": ctx.data.interim_dir},
        "features": asdict(ctx.features),
        "train": asdict(ctx.train),
        "model": asdict(ctx.model),
        "targets": list(ctx.targets),
        "horizons_h": list(ctx.horizons),
        "feature_groups": ctx.feature_groups,
        "purge_gap_h": ctx.features.purge_gap_h,
        "splits": ctx.split.boundaries(),
    }
    if ctx.climate is not None:
        payload["climate_features"] = list(ctx.climate.columns)
    if ctx.nwp_config is not None:
        payload["nwp"] = {
            "api_url": ctx.nwp_config.api_url,
            "model": ctx.nwp_config.model,
            "variables": list(ctx.nwp_config.variables),
            "lead_days": [int(day) for day in ctx.nwp_config.lead_days],
            "start_date": ctx.nwp_config.start_date,
            "end_date": ctx.nwp_config.end_date,
        }
    if ctx.nwp is not None:
        payload["nwp_horizon_features"] = [
            str(name) for name in ctx.nwp.columns if name not in ("issue_time", "horizon_h")
        ]
    return _jsonable(payload)


def _render_metrics_md(metrics: dict[str, Any]) -> str:
    lines = [
        f"# {metrics['model']} — {metrics['site_id']} — {metrics['run_id']}",
        "",
        f"Source: `{metrics['source']}` · device: `{metrics['device']}` · "
        f"git: `{metrics['git_hash']}`",
        f"Splits: `{json.dumps(metrics['splits'])}`",
        f"Task: `{metrics.get('task', 'regression')}`"
        + (f" · quantiles: `{metrics['quantiles']}`" if metrics.get("quantiles") else "")
        + (
            f" · calibration: `{metrics['calibration']}`"
            if metrics.get("calibration") and metrics.get("calibration") != "none"
            else ""
        ),
        "",
        "Validation was used for early stopping/search; **test is the honest hold-out**.",
        "",
    ]
    if metrics.get("calibrate_bias"):
        lines.extend(
            [
                "Bias calibration: a per-horizon offset fitted on validation is "
                "subtracted at predict time (test is untouched).",
                "",
            ]
        )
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
    top = metrics.get("feature_importance", {})
    for target, rows in top.items():
        lines.append(f"### Top features — `{target}`")
        for row in rows[:10]:
            lines.append(f"- {row['feature']}: {row['importance']:.3f}")
        lines.append("")
    shap = metrics.get("shap_importance", {})
    for target, rows in shap.items():
        lines.append(f"### Top SHAP features — `{target}` (horizon {metrics['horizons_h'][0]} h)")
        for row in rows[:10]:
            lines.append(f"- {row['feature']}: {row['mean_abs_shap']:.3f}")
        lines.append("")
    lines.append(
        "Next: run `python -m cloudcast evaluate --site "
        f"{metrics['site_id']} --run {metrics['run_id']}` for the baseline comparison."
    )
    return "\n".join(lines)


def write_experiment(
    ctx: TrainingContext,
    run_id: str,
    metrics: dict[str, Any],
    predictions: pd.DataFrame,
    out_dir: Path,
) -> dict[str, Path]:
    """Write config, metrics, predictions and notes for one run (T4.7)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    config_path = out_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(_config_payload(ctx), sort_keys=False), encoding="utf-8")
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
                f"Hypothesis: {metrics['model']} direct multi-horizon beats persistence "
                "and climatology at 3-24 h on the test split.",
                "",
                f"Model: `{metrics['model']}` · horizons {metrics['horizons_h']} · "
                f"targets {list(metrics['targets'])} · {metrics['feature_count']} features.",
                f"Splits: `{json.dumps(metrics['splits'])}`.",
                "",
                "Validation selected early-stopping rounds (and the optional search); "
                "the test split was evaluated once. Do not tune on test.",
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


def run_training(
    site_id: str,
    model_config_path: Path,
    root: Path | None = None,
    *,
    device: str = "auto",
) -> dict[str, Any]:
    """Train, evaluate and log one tabular run (human-run; never called by tests)."""
    base = Path(root) if root is not None else project_root()
    ctx = load_context(site_id, model_config_path, base)
    experiments_dir = base / "experiments" / site_id
    run = unique_run_id(base, experiments_dir)
    run_dir = experiments_dir / run
    models_dir = base / "models" / site_id / run
    created = datetime.now(UTC).isoformat()
    resolved_device = get_device(device)

    prediction_frames: list[pd.DataFrame] = []
    targets_metrics: dict[str, Any] = {}
    importance: dict[str, list[dict[str, Any]]] = {}
    shap: dict[str, list[dict[str, Any]]] = {}
    training: dict[str, Any] = {}
    for target in ctx.targets:
        result = _train_target(
            ctx,
            target,
            ctx.feature_groups,
            save_root=models_dir,
        )
        prediction_frames.append(result["predictions"])
        targets_metrics[target] = result["metrics"]
        importance[target] = result["importance"].head(30).to_dict(orient="records")
        if result["shap"] is not None:
            shap[target] = result["shap"].head(30).to_dict(orient="records")
        training[target] = {
            "params": result["params"],
            "params_source": result["params_source"],
            "search_trials": result["search_trials"],
            "horizons": result["training"],
        }
    predictions = pd.concat(prediction_frames, ignore_index=True)
    metrics: dict[str, Any] = {
        "site_id": site_id,
        "run_id": run,
        "model": ctx.model.model,
        "experiment_name": ctx.model.experiment_name,
        "task": ctx.model.task,
        "quantiles": list(ctx.model.quantiles),
        "calibration": ctx.model.calibration,
        "source": ctx.source,
        "device": resolved_device,
        "git_hash": _git_hash(base),
        "created_utc": created,
        "seed": _model_seed(ctx),
        "purge_gap_h": ctx.features.purge_gap_h,
        "splits": ctx.split.boundaries(),
        "targets": list(ctx.targets),
        "horizons_h": list(ctx.horizons),
        "feature_count": int(ctx.issue.shape[1]),
        "feature_groups": ctx.feature_groups,
        "calibrate_bias": ctx.model.calibrate_bias,
        "target_metrics": targets_metrics,
        "feature_importance": importance,
        "shap_importance": shap,
        "training": training,
    }
    if ctx.climate is not None:
        metrics["climate_features"] = list(ctx.climate.columns)
    if ctx.nwp_config is not None:
        metrics["nwp"] = {
            "model": ctx.nwp_config.model,
            "variables": list(ctx.nwp_config.variables),
            "lead_days": [int(day) for day in ctx.nwp_config.lead_days],
        }
    warnings: list[str] = []
    if ctx.nwp is not None and len(ctx.nwp):
        issue_times = pd.to_datetime(ctx.nwp["issue_time"], utc=True)
        nwp_start = issue_times.min()
        train_issue = issue_times[issue_times >= ctx.split.train.min()]
        if train_issue.empty or train_issue.min() > ctx.split.train.min():
            warnings.append(
                "NWP features start at "
                f"{nwp_start.isoformat()} after the train split starts at "
                f"{ctx.split.train.min().isoformat()}; rows before NWP coverage have "
                "NaN NWP features (splits were not changed)"
            )
    try:
        plot_paths = generate_calibration_plots(metrics, run_dir / "plots", ctx.model.task)
    except MissingDependencyError as exc:
        plot_paths = []
        warnings.append(str(exc))
    metrics["plots"] = [str(Path(path).relative_to(run_dir)) for path in plot_paths]
    metrics["warnings"] = warnings
    write_experiment(ctx, run, metrics, predictions, run_dir)
    metrics["run_dir"] = str(run_dir)
    metrics["models_dir"] = str(models_dir)
    return metrics


def _git_hash(base: Path) -> str:
    from cloudcast.utils.repro import git_hash

    return git_hash(base)


def run_ablations(
    site_id: str,
    model_config_path: Path,
    root: Path | None = None,
    *,
    groups: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Drop one feature group at a time and report validation MAE (T4.6).

    Trains on the train split and evaluates validation only; the test split is
    never read. The human runs this command.
    """
    base = Path(root) if root is not None else project_root()
    ctx = load_context(site_id, model_config_path, base)
    target = ctx.targets[0]
    variants: list[str | None] = [
        None,
        *(groups or [g for g in FEATURE_GROUPS if g != "cloud_history"]),
    ]
    rows: list[dict[str, Any]] = []
    for variant in variants:
        groups_map = dict(ctx.feature_groups)
        if variant is not None:
            groups_map[variant] = False
        issue, group_map = build_issue_features(
            ctx.table,
            ctx.features,
            ctx.site,
            feature_groups=groups_map,
            climate_features=ctx.climate,
        )
        variant_ctx = replace(ctx, issue=issue, group_map=group_map, feature_groups=groups_map)
        result = _train_target(variant_ctx, target, groups_map, splits=("val",), save_root=None)
        overall = result["metrics"]["val"]["overall"]
        rows.append(
            {
                "variant": variant or "full",
                "target": target,
                "mean_val_mae": overall["mae"],
                "feature_count": int(issue.shape[1]),
                "per_horizon": result["metrics"]["val"]["per_horizon"],
            }
        )
    experiments_dir = base / "experiments" / site_id
    run = unique_run_id(base, experiments_dir) + "_ablations"
    out_dir = experiments_dir / run
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "site_id": site_id,
        "run_id": run,
        "model": ctx.model.model,
        "target": target,
        "split": "val",
        "variants": rows,
    }
    (out_dir / "ablations.json").write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = [f"# Ablations — {site_id} — {target}", "", "Validation MAE only.", ""]
    for row in rows:
        lines.append(
            f"- **{row['variant']}**: MAE {row['mean_val_mae']:.3f} "
            f"({row['feature_count']} features)"
        )
    (out_dir / "ablations.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    payload["run_dir"] = str(out_dir)
    return payload
