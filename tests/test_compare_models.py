"""Multi-seed model comparison report (TASKS.md T5.6)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cloudcast.compare import ComparisonError
from cloudcast.compare_models import (
    REPORT_JSON,
    REPORT_MD,
    build_model_comparison,
    compare_models,
    render_markdown,
)

HORIZONS = [1, 3, 24]
SPLITS = {
    "train": "2018-01-01T00:00:00+00:00 .. 2021-12-24T00:00:00+00:00",
    "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T00:00:00+00:00",
    "test": "2024-01-01T00:00:00+00:00 .. 2025-12-31T23:00:00+00:00",
}


def _baseline_report() -> dict:
    return {
        "site_id": "test_site",
        "source": "era5",
        "horizons_h": HORIZONS,
        "test": {
            "cloud_cover": {
                "baselines": {
                    "persistence": {
                        "per_horizon": [
                            {"horizon_h": 1, "mae": 10.0},
                            {"horizon_h": 3, "mae": 30.0},
                            {"horizon_h": 24, "mae": 50.0},
                        ]
                    },
                    "climatology": {
                        "per_horizon": [
                            {"horizon_h": 1, "mae": 20.0},
                            {"horizon_h": 3, "mae": 40.0},
                            {"horizon_h": 24, "mae": 60.0},
                        ]
                    },
                    "diurnal_persistence": {
                        "per_horizon": [
                            {"horizon_h": 1, "mae": 9.0},
                            {"horizon_h": 3, "mae": 35.0},
                            {"horizon_h": 24, "mae": 55.0},
                        ]
                    },
                }
            }
        },
        "val": {
            "cloud_cover": {
                "baselines": {
                    "persistence": {
                        "per_horizon": [
                            {"horizon_h": 1, "mae": 8.0},
                            {"horizon_h": 3, "mae": 24.0},
                            {"horizon_h": 24, "mae": 45.0},
                        ]
                    },
                    "climatology": {
                        "per_horizon": [
                            {"horizon_h": 1, "mae": 15.0},
                            {"horizon_h": 3, "mae": 30.0},
                            {"horizon_h": 24, "mae": 50.0},
                        ]
                    },
                    "diurnal_persistence": {
                        "per_horizon": [
                            {"horizon_h": 1, "mae": 7.0},
                            {"horizon_h": 3, "mae": 28.0},
                            {"horizon_h": 24, "mae": 48.0},
                        ]
                    },
                }
            }
        },
    }


def _metrics(
    *,
    model: str = "gru",
    experiment_name: str | None = "gru_baseline",
    seed: int = 0,
    run_id: str = "run",
    mae: tuple[float, float, float] = (10.0, 20.0, 30.0),
    splits: dict | None = None,
    source: str = "era5",
    with_val: bool = True,
) -> dict:
    def per_horizon(offset: float) -> list[dict]:
        return [
            {
                "horizon_h": horizon,
                "mae": value + offset,
                "rmse": value + offset + 2.0,
                "bias": 0.5,
                "n": 100,
            }
            for horizon, value in zip(HORIZONS, mae, strict=True)
        ]

    target_metrics: dict = {
        "cloud_cover": {
            "test": {
                "per_horizon": per_horizon(0.0),
                "overall": {"mae": 20.0, "rmse": 25.0, "bias": 0.5, "n": 300},
            }
        }
    }
    if with_val:
        target_metrics["cloud_cover"]["val"] = {
            "per_horizon": per_horizon(-1.0),
            "overall": {"mae": 19.0, "rmse": 24.0, "bias": 0.5, "n": 300},
        }
    metrics = {
        "site_id": "test_site",
        "run_id": run_id,
        "model": model,
        "source": source,
        "seed": seed,
        "purge_gap_h": 192,
        "splits": splits or SPLITS,
        "horizons_h": HORIZONS,
        "targets": ["cloud_cover"],
        "target_metrics": target_metrics,
    }
    if experiment_name is not None:
        metrics["experiment_name"] = experiment_name
    return metrics


def test_build_model_comparison_groups_seeds_mean_and_sample_std() -> None:
    baseline = _metrics(
        model="lightgbm",
        experiment_name=None,
        seed=0,
        run_id="baseline",
        mae=(12.0, 18.0, 25.0),
    )
    runs = [
        ("baseline", baseline),
        ("gru_0", _metrics(seed=0, run_id="gru_0", mae=(10.0, 20.0, 30.0))),
        ("gru_1", _metrics(seed=1, run_id="gru_1", mae=(11.0, 21.0, 31.0))),
        ("gru_2", _metrics(seed=2, run_id="gru_2", mae=(12.0, 22.0, 32.0))),
    ]
    payload = build_model_comparison("test_site", runs, _baseline_report())
    assert payload["required_seeds"] == 3
    assert payload["baseline_run"]["run_id"] == "baseline"
    target = payload["targets"]["cloud_cover"]
    gru = target["groups"]["gru_baseline"]
    assert gru["n_seeds"] == 3
    assert gru["seeds"] == [0, 1, 2]
    assert gru["warnings"] == []
    test = gru["splits"]["test"]
    row = next(row for row in test["per_horizon"] if row["horizon_h"] == 3)
    assert row["mae_mean"] == pytest.approx(21.0)
    assert row["mae_std"] == pytest.approx(1.0)
    # Baseline h=3 MAE is 18.0.
    assert row["delta_vs_baseline_mae"] == pytest.approx(3.0)
    # skill vs persistence: per-seed values 1 - {20,21,22}/30.
    expected_skill = sum(1.0 - value / 30.0 for value in (20.0, 21.0, 22.0)) / 3
    assert row["skill_vs_persistence_mean"] == pytest.approx(expected_skill)
    # all_h per seed is the mean over horizons, then averaged across seeds.
    agg_all = test["aggregates"]["all_h"]
    # Seed 0: (10+20+30)/3=20; seed1 21; seed2 22 -> mean 21, std 1.
    assert agg_all["mae"]["mean"] == pytest.approx(21.0)
    assert agg_all["mae"]["std"] == pytest.approx(1.0)
    agg3 = test["aggregates"]["h_ge_3"]
    # h>=3 = h 3 and 24 -> per-seed means 25, 26, 27 -> mean 26.
    assert agg3["mae"]["mean"] == pytest.approx(26.0)
    # Baseline all_h = mean(12, 18, 25) = 55/3.
    assert agg_all["delta_vs_baseline_mae"] == pytest.approx(21.0 - 55.0 / 3.0)
    assert agg3["delta_vs_baseline_mae"] == pytest.approx(26.0 - 21.5)
    # LightGBM itself is grouped too because it is among selected runs.
    assert "lightgbm" in target["groups"]
    assert target["baseline"]["run_id"] == "baseline"
    assert target["baseline"]["splits"]["test"]["aggregates"]["all_h"]["mae"]["mean"] == (
        pytest.approx(55.0 / 3.0)
    )


def test_warns_when_fewer_than_three_seeds() -> None:
    runs = [("gru_0", _metrics(seed=0, run_id="gru_0"))]
    payload = build_model_comparison(
        "test_site",
        runs,
        _baseline_report(),
        baseline_run=("baseline", _metrics(model="lightgbm", experiment_name=None)),
    )
    group = payload["targets"]["cloud_cover"]["groups"]["gru_baseline"]
    assert group["n_seeds"] == 1
    assert any("requires >= 3" in warning for warning in group["warnings"])
    assert group["splits"]["test"]["per_horizon"][0]["mae_std"] is None


def test_comparison_rejects_incompatible_runs_and_baseline() -> None:
    runs = [
        ("a", _metrics(seed=0, run_id="a")),
        (
            "b",
            _metrics(
                seed=1,
                run_id="b",
                splits={**SPLITS, "test": "2024-01-01..2025-12-31"},
            ),
        ),
    ]
    with pytest.raises(ComparisonError, match="not comparable") as excinfo:
        build_model_comparison("test_site", runs, _baseline_report())
    assert "splits" in str(excinfo.value)
    assert "--run/--runs" in str(excinfo.value)

    baseline = _metrics(
        model="lightgbm",
        experiment_name=None,
        source="ecmwf_ifs",
    )
    with pytest.raises(ComparisonError, match="baseline run"):
        build_model_comparison(
            "test_site",
            [("a", _metrics(seed=0))],
            _baseline_report(),
            baseline_run=("bad", baseline),
        )


def test_render_markdown_contains_summary_and_per_horizon_table() -> None:
    runs = [
        ("gru_0", _metrics(seed=0, run_id="gru_0")),
        ("gru_1", _metrics(seed=1, run_id="gru_1")),
    ]
    payload = build_model_comparison(
        "test_site",
        runs,
        _baseline_report(),
        baseline_run=("base", _metrics(model="lightgbm", experiment_name=None)),
    )
    markdown = render_markdown(payload)
    assert "# Multi-model comparison — test_site" in markdown
    assert "gru_baseline" in markdown
    assert "Per-horizon MAE (test)" in markdown
    assert "warning" in markdown
    assert "Baseline:" in markdown


def _write_run(root: Path, run_id: str, metrics: dict) -> None:
    run_dir = root / "experiments" / "test_site" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")


def test_compare_models_reads_disk_and_writes_reports(tmp_path: Path) -> None:
    baseline_dir = tmp_path / "experiments" / "test_site" / "baselines"
    baseline_dir.mkdir(parents=True)
    (baseline_dir / "metrics.json").write_text(json.dumps(_baseline_report()), encoding="utf-8")
    _write_run(
        tmp_path,
        "base_run",
        _metrics(model="lightgbm", experiment_name=None, run_id="base_run"),
    )
    for seed in range(3):
        run_id = f"gru_{seed}"
        _write_run(tmp_path, run_id, _metrics(seed=seed, run_id=run_id))
    # Non-run directories are ignored during discovery.
    (tmp_path / "experiments" / "test_site" / "notes_only").mkdir()

    payload = compare_models("test_site", root=tmp_path)
    report_dir = tmp_path / "experiments" / "test_site"
    assert (report_dir / REPORT_JSON).is_file()
    assert (report_dir / REPORT_MD).is_file()
    assert payload["baseline_run"]["run_id"] == "base_run"
    stored = json.loads((report_dir / REPORT_JSON).read_text())
    assert "gru_baseline" in stored["targets"]["cloud_cover"]["groups"]
    assert "Model comparison" not in stored  # JSON payload, not Markdown
    assert "Multi-model comparison" in (report_dir / REPORT_MD).read_text()


def test_compare_models_accepts_selected_runs_and_baseline_override(tmp_path: Path) -> None:
    baseline_dir = tmp_path / "experiments" / "test_site" / "baselines"
    baseline_dir.mkdir(parents=True)
    (baseline_dir / "metrics.json").write_text(json.dumps(_baseline_report()), encoding="utf-8")
    _write_run(
        tmp_path,
        "base_run",
        _metrics(model="lightgbm", experiment_name=None, run_id="base_run"),
    )
    _write_run(tmp_path, "custom", _metrics(seed=0, run_id="custom", mae=(11.0, 19.0, 29.0)))
    _write_run(tmp_path, "gru_0", _metrics(seed=0, run_id="gru_0"))

    payload = compare_models(
        "test_site",
        run_ids=["custom", "gru_0"],
        baseline_run="custom",
        root=tmp_path,
        out_dir=tmp_path / "out",
    )
    assert payload["baseline_run"]["run_id"] == "custom"
    assert set(payload["targets"]["cloud_cover"]["groups"]) == {"gru_baseline"}
    assert payload["targets"]["cloud_cover"]["baseline"]["run_id"] == "custom"
    assert (tmp_path / "out" / REPORT_MD).is_file()


def test_compare_models_explicit_runs_ignore_incompatible_baseline_run(tmp_path: Path) -> None:
    baseline_dir = tmp_path / "experiments" / "test_site" / "baselines"
    baseline_dir.mkdir(parents=True)
    long_horizons = [1, 3, 168]
    long_baseline = _baseline_report()
    long_baseline["horizons_h"] = long_horizons
    (baseline_dir / "metrics.json").write_text(json.dumps(long_baseline), encoding="utf-8")

    # Old 1-24 h LightGBM run: not compatible with the selected 7-day run.
    _write_run(
        tmp_path,
        "old_lgbm",
        _metrics(model="lightgbm", experiment_name=None, run_id="old_lgbm"),
    )
    long_run = _metrics(run_id="gru_7")
    long_run["horizons_h"] = long_horizons
    long_run["purge_gap_h"] = 336
    for split_name, offset in (("val", 4.0), ("test", 5.0)):
        long_run["target_metrics"]["cloud_cover"][split_name]["per_horizon"] = [
            {"horizon_h": h, "mae": offset + i, "rmse": offset + i + 2, "bias": 0.5, "n": 100}
            for i, h in enumerate(long_horizons)
        ]
    _write_run(tmp_path, "gru_7", long_run)

    payload = compare_models("test_site", run_ids=["gru_7"], root=tmp_path)
    assert payload["baseline_run"] is None
    assert "gru_baseline" in payload["targets"]["cloud_cover"]["groups"]
    assert "baseline" not in payload["targets"]["cloud_cover"]


def _long_metrics(
    run_id: str,
    *,
    model: str,
    experiment_name: str,
    test_end: str,
) -> dict:
    metrics = _metrics(
        model=model,
        experiment_name=experiment_name,
        run_id=run_id,
        splits={**SPLITS, "test": f"2024-01-01T00:00:00+00:00 .. {test_end}"},
    )
    metrics["horizons_h"] = [1, 3, 168]
    metrics["purge_gap_h"] = 336
    for split_name, offset in (("val", 4.0), ("test", 5.0)):
        metrics["target_metrics"]["cloud_cover"][split_name]["per_horizon"] = [
            {"horizon_h": h, "mae": offset + i, "rmse": offset + i + 2, "bias": 0.5, "n": 100}
            for i, h in enumerate(metrics["horizons_h"])
        ]
    return metrics


def test_compare_models_days_selects_policy_and_newest_snapshot(tmp_path: Path) -> None:
    baseline_dir = tmp_path / "experiments" / "test_site" / "baselines"
    baseline_dir.mkdir(parents=True)
    long_baseline = _baseline_report()
    long_baseline["horizons_h"] = [1, 3, 168]
    long_baseline["purge_gap_h"] = 336
    (baseline_dir / "metrics.json").write_text(json.dumps(long_baseline), encoding="utf-8")

    # A 1-24 h run and an older 7-day snapshot must not enter the 7-day report.
    _write_run(
        tmp_path,
        "short_lgbm",
        _metrics(model="lightgbm", experiment_name=None, run_id="short_lgbm"),
    )
    _write_run(
        tmp_path,
        "old7",
        _long_metrics(
            "old7",
            model="gru",
            experiment_name="gru_7day",
            test_end="2025-12-31T23:00:00+00:00",
        ),
    )
    for run_id, model, label in (
        ("new7_gru", "gru", "gru_7day"),
        ("new7_lstm", "lstm", "lstm_7day"),
        ("new7_lgbm", "lightgbm", "lgbm_7day"),
    ):
        _write_run(
            tmp_path,
            run_id,
            _long_metrics(
                run_id,
                model=model,
                experiment_name=label,
                test_end="2026-06-30T23:00:00+00:00",
            ),
        )

    payload = compare_models("test_site", days=7, root=tmp_path)
    assert payload["compatibility"]["horizons_h"] == [1, 3, 168]
    assert payload["baseline_run"]["run_id"] == "new7_lgbm"
    groups = payload["targets"]["cloud_cover"]["groups"]
    assert set(groups) == {"gru_7day", "lstm_7day", "lgbm_7day"}
    assert all("old7" not in group["run_ids"] for group in groups.values())
    assert all("short_lgbm" not in group["run_ids"] for group in groups.values())


def test_compare_models_days_rejects_explicit_selection_and_missing_policy(
    tmp_path: Path,
) -> None:
    with pytest.raises(ComparisonError, match="cannot be combined"):
        compare_models("test_site", run_ids=["anything"], days=7, root=tmp_path)
    baseline_dir = tmp_path / "experiments" / "test_site" / "baselines"
    baseline_dir.mkdir(parents=True)
    (baseline_dir / "metrics.json").write_text(json.dumps(_baseline_report()), encoding="utf-8")
    _write_run(tmp_path, "short", _metrics(run_id="short"))
    with pytest.raises(ComparisonError, match="no runs with a 3-day horizon"):
        compare_models("test_site", days=3, root=tmp_path)


def test_compare_models_error_cases(tmp_path: Path) -> None:
    with pytest.raises(ComparisonError, match="no runs"):
        compare_models("test_site", root=tmp_path)
    baseline_dir = tmp_path / "experiments" / "test_site" / "baselines"
    baseline_dir.mkdir(parents=True)
    (baseline_dir / "metrics.json").write_text(json.dumps(_baseline_report()), encoding="utf-8")
    _write_run(tmp_path, "gru_0", _metrics(run_id="gru_0"))
    with pytest.raises(ComparisonError, match="not found"):
        compare_models("test_site", run_ids=["missing"], root=tmp_path)
    with pytest.raises(ComparisonError, match="no target_metrics"):
        broken = _metrics(run_id="broken")
        broken["target_metrics"] = {}
        _write_run(tmp_path, "broken", broken)
        compare_models("test_site", run_ids=["broken"], root=tmp_path)
    (baseline_dir / "metrics.json").unlink()
    with pytest.raises(ComparisonError, match="baselines/metrics.json"):
        compare_models("test_site", run_ids=["gru_0"], root=tmp_path)


def test_compare_models_recomputes_matching_baseline_in_memory(tmp_path: Path, monkeypatch) -> None:
    baseline_dir = tmp_path / "experiments" / "test_site" / "baselines"
    baseline_dir.mkdir(parents=True)
    stale = _baseline_report()
    stale_text = json.dumps(stale)
    (baseline_dir / "metrics.json").write_text(stale_text, encoding="utf-8")

    long_horizons = [1, 3, 168]
    long_metrics = _metrics(run_id="gru_0")
    long_metrics["horizons_h"] = long_horizons
    long_metrics["purge_gap_h"] = 336
    for split_name, offset in (("val", 4.0), ("test", 5.0)):
        long_metrics["target_metrics"]["cloud_cover"][split_name]["per_horizon"] = [
            {"horizon_h": h, "mae": offset + i, "rmse": offset + i + 2, "bias": 0.5, "n": 100}
            for i, h in enumerate(long_horizons)
        ]
    _write_run(tmp_path, "gru_0", long_metrics)

    matching = _baseline_report()
    matching["horizons_h"] = long_horizons
    matching["purge_gap_h"] = 336
    for split_name in ("val", "test"):
        for block in matching[split_name]["cloud_cover"]["baselines"].values():
            block["per_horizon"] = [
                {"horizon_h": 1, "mae": 20.0},
                {"horizon_h": 3, "mae": 30.0},
                {"horizon_h": 168, "mae": 40.0},
            ]
    calls: list[dict] = []

    def fake_evaluate(site_id, root=None, *, horizons_h=None, purge_gap_h=None):
        calls.append({"horizons_h": horizons_h, "purge_gap_h": purge_gap_h})
        return matching

    monkeypatch.setattr("cloudcast.compare_models.evaluate_site", fake_evaluate)
    payload = compare_models("test_site", root=tmp_path)
    assert calls == [{"horizons_h": long_horizons, "purge_gap_h": 336}]
    assert payload["compatibility"]["horizons_h"] == long_horizons
    assert (baseline_dir / "metrics.json").read_text(encoding="utf-8") == stale_text
