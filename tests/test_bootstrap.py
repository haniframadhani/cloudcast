"""Paired block bootstrap utilities (EVALUATION.md §7)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cloudcast.utils.bootstrap import (
    REPORT_JSON,
    REPORT_MD,
    BootstrapError,
    block_index,
    compare_runs,
    paired_block_bootstrap,
    render_markdown,
)


def _frame(
    *,
    horizons: tuple[int, ...] = (1, 2, 3, 4, 24),
    days: int = 56,
    error: float = 1.0,
    noise_seed: int | None = None,
) -> pd.DataFrame:
    """One split/target of predictions with constant (or seeded) absolute error."""
    issue = pd.date_range("2024-01-01", periods=days * 24, freq="h", tz="UTC")
    rng = np.random.default_rng(noise_seed) if noise_seed is not None else None
    parts = []
    for horizon in horizons:
        times = issue[: len(issue) - horizon]
        y_true = (
            rng.uniform(20.0, 80.0, size=len(times))
            if rng is not None
            else np.full(len(times), 50.0)
        )
        y_pred = y_true + error
        parts.append(
            pd.DataFrame(
                {
                    "issue_time": times,
                    "target_time": times + pd.Timedelta(hours=horizon),
                    "horizon_h": horizon,
                    "y_true": y_true,
                    "y_pred": y_pred,
                    "split": "test",
                    "target": "cloud_cover",
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def test_block_index_increments_every_block_days() -> None:
    times = pd.date_range("2024-01-01", periods=24 * 21, freq="h", tz="UTC")
    blocks = block_index(pd.Series(times), block_days=7)
    later = block_index(pd.Series(times + pd.Timedelta(days=7)), block_days=7)
    assert (later.to_numpy() == blocks.to_numpy() + 1).all()
    # A 24 h span crosses at most one boundary when blocks are 7 days long.
    assert blocks.iloc[-1] - blocks.iloc[0] == 3
    with pytest.raises(BootstrapError):
        block_index(pd.Series(times), block_days=0)


def test_identical_runs_give_zero_difference() -> None:
    frame = _frame()
    payload = paired_block_bootstrap(frame, frame.copy(), n_resamples=200, seed=3)
    assert payload["n_rows"] == len(frame)
    assert payload["metrics"]["accepted"]["mae_a"] == pytest.approx(
        payload["metrics"]["accepted"]["mae_b"]
    )
    assert payload["metrics"]["accepted"]["diff"] == pytest.approx(0.0)
    assert payload["metrics"]["accepted"]["diff_ci_low"] == pytest.approx(0.0)
    assert payload["metrics"]["accepted"]["diff_ci_high"] == pytest.approx(0.0)
    assert payload["metrics"]["accepted"]["p_two_sided"] == pytest.approx(1.0)


def test_constant_advantage_has_exact_interval() -> None:
    run_a = _frame(error=1.0)
    run_b = _frame(error=3.0)
    payload = paired_block_bootstrap(run_a, run_b, n_resamples=200, seed=0)
    block = payload["metrics"]["accepted"]
    assert block["mae_a"] == pytest.approx(1.0)
    assert block["mae_b"] == pytest.approx(3.0)
    assert block["diff"] == pytest.approx(-2.0)
    assert block["diff_ci_low"] == pytest.approx(-2.0)
    assert block["diff_ci_high"] == pytest.approx(-2.0)
    assert block["prob_a_better"] == pytest.approx(1.0)
    assert block["p_two_sided"] == pytest.approx(0.0)
    # Every horizon carries the same -2 difference.
    for row in payload["per_horizon"]:
        assert row["diff"] == pytest.approx(-2.0)


def test_acceptance_subset_uses_horizon_min() -> None:
    # A is much worse at h=1-2 and better at h>=3.
    frames = {1: [], 2: [], 3: [], 4: []}
    issue = pd.date_range("2024-01-01", periods=28 * 24, freq="h", tz="UTC")
    for horizon in frames:
        times = issue[: len(issue) - horizon]
        y_true = np.full(len(times), 50.0)
        err_a = 10.0 if horizon < 3 else 0.5
        err_b = 0.5 if horizon < 3 else 2.0
        base = {
            "issue_time": times,
            "target_time": times + pd.Timedelta(hours=horizon),
            "horizon_h": horizon,
            "y_true": y_true,
            "split": "test",
            "target": "cloud_cover",
        }
        frames[horizon] = (
            pd.DataFrame({**base, "y_pred": y_true + err_a}),
            pd.DataFrame({**base, "y_pred": y_true + err_b}),
        )
    run_a = pd.concat([pair[0] for pair in frames.values()], ignore_index=True)
    run_b = pd.concat([pair[1] for pair in frames.values()], ignore_index=True)
    payload = paired_block_bootstrap(run_a, run_b, horizon_min=3, n_resamples=100)
    assert payload["metrics"]["all_h"]["diff"] > 0
    assert payload["metrics"]["accepted"]["diff"] < 0
    accepted = payload["metrics"]["accepted"]["n_rows"]
    assert accepted == sum(len(frames[h][0]) for h in (3, 4))
    assert payload["horizons_h"] == [1, 2, 3, 4]


def test_bootstrap_is_deterministic_for_a_seed() -> None:
    run_a = _frame(error=1.0, noise_seed=1)
    run_b = run_a.copy()
    run_b["y_pred"] = run_b["y_true"] + 1.5 + 0.5 * np.sin(np.arange(len(run_b)) / 50.0)
    first = paired_block_bootstrap(run_a, run_b, n_resamples=200, seed=7)
    second = paired_block_bootstrap(run_a, run_b, n_resamples=200, seed=7)
    third = paired_block_bootstrap(run_a, run_b, n_resamples=200, seed=8)
    assert first == second
    assert (
        first["metrics"]["accepted"]["diff_ci_low"],
        first["metrics"]["accepted"]["diff_ci_high"],
    ) != (
        third["metrics"]["accepted"]["diff_ci_low"],
        third["metrics"]["accepted"]["diff_ci_high"],
    )


def test_different_row_coverage_raises() -> None:
    run_a = _frame(days=14)
    run_b = _frame(days=14).iloc[:-1].copy()
    with pytest.raises(BootstrapError, match="cover different rows"):
        paired_block_bootstrap(run_a, run_b, n_resamples=50)
    disjoint = _frame(days=14)
    disjoint["issue_time"] = disjoint["issue_time"] + pd.Timedelta(days=1000)
    disjoint["target_time"] = disjoint["target_time"] + pd.Timedelta(days=1000)
    with pytest.raises(BootstrapError, match="share no"):
        paired_block_bootstrap(run_a, disjoint, n_resamples=50)


def test_y_true_mismatch_raises() -> None:
    run_a = _frame(days=14)
    run_b = _frame(days=14)
    run_b.loc[0, "y_true"] = run_a.loc[0, "y_true"] + 1.0
    with pytest.raises(BootstrapError, match="y_true"):
        paired_block_bootstrap(run_a, run_b, n_resamples=50)


def test_non_finite_pairs_are_dropped() -> None:
    run_a = _frame(days=14)
    run_b = _frame(days=14)
    run_b.loc[:4, "y_pred"] = np.nan
    payload = paired_block_bootstrap(run_a, run_b, n_resamples=50)
    assert payload["n_rows"] == len(run_a) - 5


def test_duplicate_keys_and_missing_columns_raise() -> None:
    frame = _frame(days=7)
    duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(BootstrapError, match="duplicate"):
        paired_block_bootstrap(duplicated, frame, n_resamples=50)
    with pytest.raises(BootstrapError, match="missing columns"):
        paired_block_bootstrap(frame.drop(columns=["y_pred"]), frame, n_resamples=50)


def test_need_at_least_two_blocks() -> None:
    frame = _frame(days=3)
    with pytest.raises(BootstrapError, match="at least 2"):
        paired_block_bootstrap(frame, frame, n_resamples=50)


def test_compare_runs_writes_json_and_markdown(tmp_path: Path) -> None:
    site = "test_site"
    run_a, run_b = "run_a", "run_b"
    for run_id, frame in ((run_a, _frame(error=1.0)), (run_b, _frame(error=2.0))):
        path = tmp_path / "experiments" / site / run_id / "predictions.parquet"
        path.parent.mkdir(parents=True)
        frame.to_parquet(path, index=False)

    payload = compare_runs(
        site,
        run_a,
        run_b,
        n_resamples=100,
        seed=11,
        root=tmp_path,
    )
    destination = tmp_path / "experiments" / site / "bootstrap" / f"{run_a}__vs__{run_b}"
    data = json.loads((destination / REPORT_JSON).read_text(encoding="utf-8"))
    markdown = (destination / REPORT_MD).read_text(encoding="utf-8")
    assert data == payload
    assert payload["runs"] == {"a": run_a, "b": run_b}
    assert payload["split"] == "test"
    assert payload["target"] == "cloud_cover"
    assert payload["metrics"]["accepted"]["diff"] == pytest.approx(-1.0)
    assert "Paired block bootstrap" in markdown
    assert "Per-horizon MAE difference" in markdown
    assert str(run_a) in markdown and str(run_b) in markdown
    assert payload == json.loads(json.dumps(payload, allow_nan=False))  # JSON-safe (no NaN)


def test_compare_runs_missing_predictions_raises(tmp_path: Path) -> None:
    with pytest.raises(BootstrapError, match="predictions.parquet not found"):
        compare_runs("test_site", "a", "b", root=tmp_path)
    path = tmp_path / "experiments" / "test_site" / "a" / "predictions.parquet"
    path.parent.mkdir(parents=True)
    _frame(days=7).to_parquet(path, index=False)
    with pytest.raises(BootstrapError, match="predictions.parquet not found"):
        compare_runs("test_site", "a", "b", root=tmp_path)


def test_compare_runs_filters_split_and_target(tmp_path: Path) -> None:
    site = "test_site"
    for run_id, error in (("a", 1.0), ("b", 2.0)):
        frame = _frame(error=error)
        extra = frame.copy()
        extra["split"] = "val"
        extra["target"] = "cloud_cover_low"
        combined = pd.concat([frame, extra], ignore_index=True)
        path = tmp_path / "experiments" / site / run_id / "predictions.parquet"
        path.parent.mkdir(parents=True)
        combined.to_parquet(path, index=False)

    payload = compare_runs(
        site, "a", "b", split="val", target="cloud_cover_low", n_resamples=50, root=tmp_path
    )
    assert payload["metrics"]["accepted"]["diff"] == pytest.approx(-1.0)


def test_render_markdown_handles_missing_values() -> None:
    payload = {
        "site_id": "test_site",
        "split": "test",
        "target": "cloud_cover",
        "runs": {"a": "run_a", "b": "run_b"},
        "horizon_min": 3,
        "block_days": 7,
        "n_blocks": 2,
        "n_rows": 10,
        "n_resamples": 10,
        "seed": 0,
        "alpha": 0.05,
        "metrics": {
            "all_h": {
                "mae_a": float("nan"),
                "mae_b": 1.0,
                "diff": float("nan"),
                "diff_ci_low": None,
                "diff_ci_high": None,
                "prob_a_better": 0.5,
                "p_two_sided": 1.0,
                "n_rows": 0,
            },
            "accepted": {
                "mae_a": 1.0,
                "mae_b": 2.0,
                "diff": -1.0,
                "diff_ci_low": -1.1,
                "diff_ci_high": -0.9,
                "prob_a_better": 1.0,
                "p_two_sided": 0.0,
                "n_rows": 10,
            },
        },
        "per_horizon": [
            {
                "horizon_h": 3,
                "mae_a": 1.0,
                "mae_b": 2.0,
                "diff": -1.0,
                "diff_ci_low": -1.1,
                "diff_ci_high": -0.9,
                "prob_a_better": 1.0,
            }
        ],
    }
    markdown = render_markdown(payload)
    assert "n/a" in markdown
    assert "| 3 |" in markdown
