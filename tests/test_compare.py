"""Model vs baseline comparison table (TASKS.md T4.7)."""

from __future__ import annotations

import json

import pytest

from cloudcast.compare import baseline_report_matches, build_comparison, compare_run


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


def test_baseline_report_matches_metadata() -> None:
    report = _baseline_report()
    assert baseline_report_matches(report, [1, 3, 24], 192)  # legacy report: no metadata
    assert baseline_report_matches({**report, "horizons_h": [1, 3, 24]}, [1, 3, 24], 192)
    assert not baseline_report_matches({**report, "horizons_h": [1, 3, 24]}, [1, 168])
    assert not baseline_report_matches({**report, "purge_gap_h": 192}, [1, 3, 24], 336)
    assert not baseline_report_matches({**report, "horizons_h": "bad"}, [1, 3, 24])


def test_compare_run_recomputes_matching_baselines_without_overwriting(
    tmp_path, monkeypatch
) -> None:
    long_metrics = {
        **_model_metrics(),
        "horizons_h": [1, 3, 168],
        "purge_gap_h": 336,
    }
    long_metrics["target_metrics"]["cloud_cover"]["test"]["per_horizon"].append(
        {"horizon_h": 168, "mae": 30.0}
    )
    long_metrics["target_metrics"]["cloud_cover"]["val"]["per_horizon"].append(
        {"horizon_h": 168, "mae": 28.0}
    )
    run_dir = tmp_path / "experiments" / "test_site" / "run_1"
    run_dir.mkdir(parents=True)
    (run_dir / "metrics.json").write_text(json.dumps(long_metrics), encoding="utf-8")
    baseline = tmp_path / "experiments" / "test_site" / "baselines"
    baseline.mkdir(parents=True)
    stale_report = {**_baseline_report(), "horizons_h": [1, 3, 24], "purge_gap_h": 192}
    stale_text = json.dumps(stale_report)
    (baseline / "metrics.json").write_text(stale_text, encoding="utf-8")

    matching = {
        "horizons_h": [1, 3, 168],
        "purge_gap_h": 336,
        "test": {
            "cloud_cover": {
                "baselines": {
                    name: {
                        "per_horizon": [
                            {"horizon_h": 1, "mae": 10.0},
                            {"horizon_h": 3, "mae": 24.0},
                            {"horizon_h": 168, "mae": 40.0},
                        ]
                    }
                    for name in ("persistence", "climatology", "diurnal_persistence")
                }
            }
        },
    }
    calls: list[dict] = []

    def fake_evaluate(site_id, root=None, *, horizons_h=None, purge_gap_h=None):
        calls.append({"site_id": site_id, "horizons_h": horizons_h, "purge_gap_h": purge_gap_h})
        return matching

    monkeypatch.setattr("cloudcast.compare.evaluate_site", fake_evaluate)
    payload = compare_run("test_site", "run_1", tmp_path)
    assert calls == [{"site_id": "test_site", "horizons_h": [1, 3, 168], "purge_gap_h": 336}]
    assert any(row["horizon_h"] == 168 for row in payload["rows"])
    assert (baseline / "metrics.json").read_text(encoding="utf-8") == stale_text


def test_compare_run_creates_missing_baseline_with_run_policy(tmp_path, monkeypatch) -> None:
    run_dir = tmp_path / "experiments" / "test_site" / "run_1"
    run_dir.mkdir(parents=True)
    (run_dir / "metrics.json").write_text(json.dumps(_model_metrics()), encoding="utf-8")
    calls: list[dict] = []

    def fake_evaluate(site_id, root=None, *, horizons_h=None, purge_gap_h=None):
        calls.append({"horizons_h": horizons_h, "purge_gap_h": purge_gap_h})
        return {
            "site_id": "test_site",
            "source": "era5",
            "horizons_h": [1, 3, 24],
            "purge_gap_h": 192,
            "splits": {},
            "test": _baseline_report()["test"],
        }

    monkeypatch.setattr("cloudcast.compare.evaluate_site", fake_evaluate)
    compare_run("test_site", "run_1", tmp_path)
    assert calls == [{"horizons_h": [1, 3, 24], "purge_gap_h": None}]
    assert (tmp_path / "experiments" / "test_site" / "baselines" / "metrics.json").is_file()
