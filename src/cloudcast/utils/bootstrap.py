"""Paired block bootstrap for model-to-model differences (EVALUATION.md §7).

Compares two runs on the *same* rows and reports the difference in MAE with a
confidence interval. Blocks are calendar-aligned windows of ``block_days``
(default 7) over the forecast *issue* time, so every horizon and every row that
belongs to one week is resampled together. That keeps the strong
auto-correlation of hourly cloud cover and the cross-horizon correlation intact;
an i.i.d. bootstrap over rows would report intervals that are far too narrow.

The quantity bootstrapped is ``MAE_A - MAE_B`` (negative = run A better). A
skill difference against a fixed baseline scales this linearly:
``skill_A - skill_B = -(MAE_A - MAE_B) / MAE_baseline``, so the interval maps
one-to-one and is not recomputed here.

All timestamps are UTC. Inputs are the ``predictions.parquet`` files written by
``train`` (columns ``issue_time``, ``target_time``, ``horizon_h``, ``y_true``,
``y_pred``, ``split``, ``target``).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cloudcast.utils.config import project_root

BLOCK_DAYS = 7
DEFAULT_RESAMPLES = 1000
DEFAULT_ALPHA = 0.05
DEFAULT_HORIZON_MIN = 3
PAIR_KEYS = ("issue_time", "target_time", "horizon_h")
REQUIRED_COLUMNS = (*PAIR_KEYS, "y_true", "y_pred", "split", "target")
REPORT_JSON = "bootstrap.json"
REPORT_MD = "bootstrap.md"


class BootstrapError(ValueError):
    """Predictions are missing, misaligned or malformed."""


def block_index(issue_time: pd.Series, block_days: int = BLOCK_DAYS) -> pd.Series:
    """Return the integer block id of each issue time (UTC, epoch-aligned).

    Blocks are ``block_days`` long and aligned to the Unix epoch, so the ids do
    not depend on which rows a run happens to contain.
    """
    if block_days < 1:
        raise BootstrapError("block_days must be >= 1")
    times = pd.to_datetime(issue_time, utc=True)
    nanoseconds = times.astype("datetime64[ns, UTC]").astype("int64")
    return pd.Series(nanoseconds // (block_days * 86_400 * 10**9), index=issue_time.index)


def _prepare(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    missing = [name for name in REQUIRED_COLUMNS if name not in frame.columns]
    if missing:
        raise BootstrapError(f"{label} predictions are missing columns: {', '.join(missing)}")
    prepared = frame.loc[:, list(REQUIRED_COLUMNS)].copy()
    try:
        prepared["issue_time"] = pd.to_datetime(prepared["issue_time"], utc=True)
        prepared["target_time"] = pd.to_datetime(prepared["target_time"], utc=True)
    except (TypeError, ValueError) as exc:
        raise BootstrapError(f"{label} has unparseable timestamps: {exc}") from exc
    horizon = pd.to_numeric(prepared["horizon_h"], errors="coerce")
    if not np.isfinite(horizon).all():
        raise BootstrapError(f"{label} has non-finite horizon_h values")
    prepared["horizon_h"] = horizon.astype("int64")
    prepared["y_true"] = pd.to_numeric(prepared["y_true"], errors="coerce")
    prepared["y_pred"] = pd.to_numeric(prepared["y_pred"], errors="coerce")
    if prepared.empty:
        raise BootstrapError(f"{label} has no rows")
    duplicated = prepared.duplicated(subset=list(PAIR_KEYS))
    if duplicated.any():
        raise BootstrapError(
            f"{label} has {int(duplicated.sum())} duplicate (issue_time, target_time, "
            "horizon_h) row(s); predictions must be one row per pair"
        )
    return prepared


def _pair(run_a: pd.DataFrame, run_b: pd.DataFrame) -> pd.DataFrame:
    merged = run_a.merge(
        run_b,
        on=list(PAIR_KEYS),
        how="inner",
        suffixes=("_a", "_b"),
        validate="one_to_one",
    )
    if merged.empty:
        raise BootstrapError("the two runs share no (issue_time, target_time, horizon_h) rows")
    if len(merged) != len(run_a) or len(merged) != len(run_b):
        raise BootstrapError(
            "the two runs cover different rows: "
            f"A has {len(run_a)}, B has {len(run_b)}, paired {len(merged)}. "
            "Compare runs trained on the same split and horizon set."
        )
    finite = (
        np.isfinite(merged["y_true_a"])
        & np.isfinite(merged["y_pred_a"])
        & np.isfinite(merged["y_true_b"])
        & np.isfinite(merged["y_pred_b"])
    )
    merged = merged.loc[finite]
    if merged.empty:
        raise BootstrapError("no pair has a finite label and prediction in both runs")
    if not np.allclose(merged["y_true_a"], merged["y_true_b"], rtol=0.0, atol=1e-6):
        raise BootstrapError("the two runs disagree on y_true; they are not comparable")
    return merged


def _mae_from_sums(sums: np.ndarray, counts: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        values = np.where(counts > 0, sums / counts, np.nan)
    return values


def _summarize(draws: np.ndarray, alpha: float) -> dict[str, float]:
    finite = draws[np.isfinite(draws)]
    if finite.size == 0:
        return {
            "diff_ci_low": float("nan"),
            "diff_ci_high": float("nan"),
            "prob_a_better": float("nan"),
            "p_two_sided": float("nan"),
        }
    low, high = np.percentile(finite, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    below = float(np.mean(finite <= 0.0))
    above = float(np.mean(finite >= 0.0))
    return {
        "diff_ci_low": float(low),
        "diff_ci_high": float(high),
        "prob_a_better": float(np.mean(finite < 0.0)),
        # Two-sided bootstrap sign test: twice the smaller tail, capped at 1.
        "p_two_sided": float(min(1.0, 2.0 * min(below, above))),
    }


def paired_block_bootstrap(
    run_a: pd.DataFrame,
    run_b: pd.DataFrame,
    *,
    horizon_min: int = DEFAULT_HORIZON_MIN,
    block_days: int = BLOCK_DAYS,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, Any]:
    """Paired 7-day block bootstrap of the MAE difference between two runs.

    Both frames must already be filtered to one split and one target. Rows are
    paired on ``(issue_time, target_time, horizon_h)``; pairs with a non-finite
    prediction or label in either run are dropped. ``diff = MAE_A - MAE_B``, so
    a negative value means run A is better. The aggregate subset is
    ``horizon_h >= horizon_min`` (the acceptance rule), reported as ``accepted``
    for the default; ``all_h`` covers every horizon present.

    Returns a JSON-serialisable payload with point estimates, the bootstrap
    interval, the probability that A is better and a two-sided bootstrap
    p-value. All times are UTC; MAE is in percentage points.
    """
    if n_resamples < 1:
        raise BootstrapError("n_resamples must be >= 1")
    if not 0.0 < alpha < 1.0:
        raise BootstrapError("alpha must be between 0 and 1")

    prepared_a = _prepare(run_a, "run A")
    prepared_b = _prepare(run_b, "run B")
    paired = _pair(prepared_a, prepared_b)

    blocks = block_index(paired["issue_time"], block_days)
    horizons = np.sort(paired["horizon_h"].unique())
    error_a = (paired["y_true_a"] - paired["y_pred_a"]).abs()
    error_b = (paired["y_true_b"] - paired["y_pred_b"]).abs()
    work = pd.DataFrame(
        {
            "block": blocks.to_numpy(),
            "horizon": paired["horizon_h"].to_numpy(),
            "error_a": error_a.to_numpy(),
            "error_b": error_b.to_numpy(),
        }
    )

    sums_a = work.pivot_table(
        index="block", columns="horizon", values="error_a", aggfunc="sum", fill_value=0.0
    ).reindex(columns=horizons, fill_value=0.0)
    sums_b = work.pivot_table(
        index="block", columns="horizon", values="error_b", aggfunc="sum", fill_value=0.0
    ).reindex(columns=horizons, fill_value=0.0)
    counts = work.pivot_table(
        index="block", columns="horizon", values="error_a", aggfunc="count", fill_value=0
    ).reindex(columns=horizons, fill_value=0)

    matrix_a = sums_a.to_numpy(dtype=float)
    matrix_b = sums_b.to_numpy(dtype=float)
    matrix_n = counts.to_numpy(dtype=float)
    n_blocks = matrix_a.shape[0]
    if n_blocks < 2:
        raise BootstrapError(
            f"only {n_blocks} block(s) of {block_days} days; need at least 2 for a bootstrap"
        )

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_blocks, size=(n_resamples, n_blocks))
    multiplicity = np.zeros((n_resamples, n_blocks), dtype=float)
    for row in range(n_resamples):
        multiplicity[row] = np.bincount(draws[row], minlength=n_blocks)

    boot_sums_a = multiplicity @ matrix_a
    boot_sums_b = multiplicity @ matrix_b
    boot_counts = multiplicity @ matrix_n

    acceptance = horizons >= horizon_min
    if not acceptance.any():
        raise BootstrapError(f"no horizons >= {horizon_min} h in the paired rows")

    def _aggregate(mask: np.ndarray) -> dict[str, Any]:
        subset_counts = matrix_n[:, mask].sum()
        subset_sums_a = matrix_a[:, mask].sum()
        subset_sums_b = matrix_b[:, mask].sum()
        point_a = float(subset_sums_a / subset_counts) if subset_counts > 0 else float("nan")
        point_b = float(subset_sums_b / subset_counts) if subset_counts > 0 else float("nan")
        rows = int(subset_counts)
        # Per-resample MAE over the subset, pooled by row count across horizons.
        sums_subset_a = boot_sums_a[:, mask].sum(axis=1)
        sums_subset_b = boot_sums_b[:, mask].sum(axis=1)
        counts_subset = boot_counts[:, mask].sum(axis=1)
        subset_diff = _mae_from_sums(sums_subset_a, counts_subset) - _mae_from_sums(
            sums_subset_b, counts_subset
        )
        summary = _summarize(subset_diff, alpha)
        return {
            "mae_a": point_a,
            "mae_b": point_b,
            "diff": point_a - point_b,
            "n_rows": rows,
            **summary,
        }

    metrics = {
        "all_h": _aggregate(np.ones_like(acceptance)),
        "accepted": _aggregate(acceptance),
    }

    per_horizon: list[dict[str, Any]] = []
    for position, horizon in enumerate(horizons):
        mask = np.zeros_like(acceptance)
        mask[position] = True
        entry = _aggregate(mask)
        entry["horizon_h"] = int(horizon)
        per_horizon.append(entry)

    return {
        "horizon_min": int(horizon_min),
        "block_days": int(block_days),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "alpha": float(alpha),
        "n_rows": int(len(paired)),
        "n_blocks": int(n_blocks),
        "horizons_h": [int(h) for h in horizons],
        "metrics": metrics,
        "per_horizon": per_horizon,
    }


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{value:+.{digits}f}"


def _num(value: float | None, digits: int = 3) -> str:
    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{value:.{digits}f}"


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def render_markdown(payload: dict[str, Any]) -> str:
    """Render a human-readable paired-bootstrap report."""
    run_a = payload["runs"]["a"]
    run_b = payload["runs"]["b"]
    lines = [
        f"# Paired block bootstrap — {payload['site_id']}",
        "",
        f"A: `{run_a}` · B: `{run_b}` · target `{payload['target']}` · split `{payload['split']}`",
        (
            f"Blocks: {payload['block_days']} days over issue time · "
            f"{payload['n_blocks']} blocks · {payload['n_rows']} paired rows · "
            f"{payload['n_resamples']} resamples · seed {payload['seed']}"
        ),
        "",
        "`diff = MAE_A − MAE_B` (negative = A better). Intervals are "
        f"{100 * (1 - payload['alpha']):.0f}% percentile intervals from a paired block bootstrap.",
        "",
        "| subset | MAE A | MAE B | diff | CI low | CI high | P(A better) | p (2-sided) | rows |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for label, title in (("all_h", "all h"), ("accepted", f"h≥{payload['horizon_min']}")):
        block = payload["metrics"][label]
        lines.append(
            f"| {title} | {_num(block['mae_a'])} | {_num(block['mae_b'])} | "
            f"{_fmt(block['diff'])} | {_fmt(block['diff_ci_low'])} | "
            f"{_fmt(block['diff_ci_high'])} | {_num(block['prob_a_better'])} | "
            f"{_num(block['p_two_sided'])} | {block['n_rows']} |"
        )
    lines.extend(
        [
            "",
            "Per-horizon MAE difference:",
            "",
            "| h | MAE A | MAE B | diff | CI low | CI high | P(A better) |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for row in payload["per_horizon"]:
        lines.append(
            f"| {row['horizon_h']} | {_num(row['mae_a'])} | {_num(row['mae_b'])} | "
            f"{_fmt(row['diff'])} | {_fmt(row['diff_ci_low'])} | {_fmt(row['diff_ci_high'])} | "
            f"{_num(row['prob_a_better'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def compare_runs(
    site_id: str,
    run_a: str,
    run_b: str,
    *,
    split: str = "test",
    target: str = "cloud_cover",
    horizon_min: int = DEFAULT_HORIZON_MIN,
    block_days: int = BLOCK_DAYS,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
    alpha: float = DEFAULT_ALPHA,
    root: Path | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Load two runs' predictions, bootstrap the MAE difference, write JSON + MD."""
    base = Path(root) if root is not None else project_root()
    frames: dict[str, pd.DataFrame] = {}
    for label, run_id in (("a", run_a), ("b", run_b)):
        path = base / "experiments" / site_id / run_id / "predictions.parquet"
        if not path.is_file():
            raise BootstrapError(
                f"predictions.parquet not found for run {run_id!r}: {path}. "
                "Predictions are git-ignored; re-train or restore the run before comparing."
            )
        frame = pd.read_parquet(path)
        selected = frame[(frame["split"] == split) & (frame["target"] == target)]
        if selected.empty:
            raise BootstrapError(
                f"run {run_id!r} has no rows for split {split!r} and target {target!r}"
            )
        frames[label] = selected

    payload = paired_block_bootstrap(
        frames["a"],
        frames["b"],
        horizon_min=horizon_min,
        block_days=block_days,
        n_resamples=n_resamples,
        seed=seed,
        alpha=alpha,
    )
    payload = {
        "site_id": site_id,
        "split": split,
        "target": target,
        "runs": {"a": run_a, "b": run_b},
        **payload,
    }

    destination = (
        Path(out_dir)
        if out_dir is not None
        else base / "experiments" / site_id / "bootstrap" / f"{run_a}__vs__{run_b}"
    )
    destination.mkdir(parents=True, exist_ok=True)
    (destination / REPORT_JSON).write_text(
        json.dumps(_json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (destination / REPORT_MD).write_text(
        render_markdown(payload) + "\n", encoding="utf-8", newline="\n"
    )
    return payload
