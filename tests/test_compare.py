"""Model vs baseline comparison table (TASKS.md T4.7)."""

from __future__ import annotations

import json

import pytest

from cloudcast.compare import build_comparison, compare_run


def _model_metrics() -> dict:
    return {
        "site_id": "test_site",
        "run_id": "run_1",
        "model": "lightgbm",
        "horizons_h": [1, 3, 24],
        "target_metrics": {
            "cloud_cover": {
                "val": {
                    "per_horizon": [
                        {"horizon_h": 1, "mae": 5.0},
                        {"horizon_h": 3, "mae": 10.0},
                        {"horizon_h": 24, "mae": 20.0},
                    ]
                },
                "test": {
                    "per_horizon": [
                        {"horizon_h": 1, "mae": 6.0},
                        {"horizon_h": 3, "mae": 12.0},
                        {"horizon_h": 24, "mae": 24.0},
                    ]
                },
            }
        },
    }


def _baseline_report() -> dict:
    return {
        "test": {
            "cloud_cover": {
                "baselines": {
                    "persistence": {
                        "per_horizon": [
                            {"horizon_h": 1, "mae": 10.0},
                            {"horizon_h": 3, "mae": 24.0},
                            {"horizon_h": 24, "mae": 40.0},
                        ]
                    },
                    "climatology": {
                        "per_horizon": [
                            {"horizon_h": 1, "mae": 12.0},
                            {"horizon_h": 3, "mae": 24.0},
                            {"horizon_h": 24, "mae": 48.0},
                        ]
                    },
                    "diurnal_persistence": {
                        "per_horizon": [
                            {"horizon_h": 1, "mae": 9.0},
                            {"horizon_h": 3, "mae": 30.0},
                            {"horizon_h": 24, "mae": 60.0},
                        ]
                    },
                }
            }
        }
    }


def test_build_comparison_computes_skills() -> None:
    payload = build_comparison(_model_metrics(), _baseline_report())
    row = next(
        item for item in payload["rows"] if item["split"] == "test" and item["horizon_h"] == 3
    )
    assert row["model_mae"] == 12.0
    assert row["skill_vs_persistence"] == pytest.approx(0.5)
    assert row["skill_vs_climatology"] == pytest.approx(0.5)
    summary = payload["summary"]["cloud_cover"]["test"]
    assert summary["n_horizons"] == 2  # h=3 and h=24
    assert summary["mean_model_mae"] == pytest.approx(18.0)
    assert summary["horizons_beating_persistence"] == 2


def test_compare_run_writes_files(tmp_path) -> None:
    run_dir = tmp_path / "experiments" / "test_site" / "run_1"
    run_dir.mkdir(parents=True)
    (run_dir / "metrics.json").write_text(json.dumps(_model_metrics()), encoding="utf-8")
    baseline = tmp_path / "experiments" / "test_site" / "baselines"
    baseline.mkdir(parents=True)
    (baseline / "metrics.json").write_text(json.dumps(_baseline_report()), encoding="utf-8")

    payload = compare_run("test_site", "run_1", tmp_path)
    assert payload["run_id"] == "run_1"
    assert (run_dir / "comparison.json").is_file()
    assert "Comparison vs baselines" in (run_dir / "comparison.md").read_text()


def test_compare_run_reports_missing_metrics(tmp_path) -> None:
    with pytest.raises(Exception, match="not found"):
        compare_run("test_site", "missing", tmp_path)
