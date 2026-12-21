"""CLI behaviour: setup-check works, model commands stop before doing work."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from cloudcast.cli import app
from cloudcast.utils.config import project_root

runner = CliRunner()


def _example_site_id() -> str:
    """The shipped example site, without hard-coding a location in the test."""
    paths = sorted((project_root() / "configs" / "sites").glob("*.yaml"))
    assert paths, "expected at least one example site config"
    return paths[0].stem


def test_setup_check_reports_environment() -> None:
    result = runner.invoke(app, ["setup-check"])
    assert result.exit_code == 0, result.output
    assert "python:" in result.output
    assert "torch:" in result.output
    assert "site configs:" in result.output


def test_help_lists_documented_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in (
        "setup-check",
        "download",
        "download-climate",
        "build-climate",
        "download-nwp",
        "clean-nwp",
        "validate-observations",
        "clean",
        "features",
        "train",
        "ablate",
        "evaluate",
        "compare-models",
        "compare-runs",
        "benchmark",
        "export",
        "promote",
        "list-models",
        "predict",
    ):
        assert command in result.output


def test_train_stops_cleanly_for_missing_site() -> None:
    """Missing site/config is rejected before any model code is touched."""
    result = runner.invoke(
        app,
        ["train", "--site", "no_such_site", "--config", "configs/lgbm_baseline.yaml"],
    )
    assert result.exit_code == 2
    assert "site config not found" in result.output


def test_sequence_train_stops_cleanly_for_missing_site() -> None:
    result = runner.invoke(
        app,
        ["train", "--site", "no_such_site", "--config", "configs/gru_baseline.yaml"],
    )
    assert result.exit_code == 2
    assert "site config not found" in result.output


def test_tabular_train_rejects_sequence_only_options() -> None:
    site_id = _example_site_id()
    for flag in (["--seed", "1"], ["--resume", "run_1"]):
        result = runner.invoke(
            app,
            [
                "train",
                "--site",
                site_id,
                "--config",
                "configs/lgbm_baseline.yaml",
                *flag,
            ],
        )
        assert result.exit_code == 2
        assert "--seed and --resume are supported for sequence models only" in result.output


def test_compare_models_stops_cleanly_without_runs() -> None:
    result = runner.invoke(app, ["compare-models", "--site", "no_such_site"])
    assert result.exit_code == 2
    assert "no runs" in result.output


def test_compare_runs_stops_cleanly_for_missing_predictions() -> None:
    result = runner.invoke(
        app,
        ["compare-runs", "--site", "no_such_site", "--run-a", "a", "--run-b", "b"],
    )
    assert result.exit_code == 2
    assert "predictions.parquet not found" in result.output


def test_benchmark_stops_cleanly_for_missing_site() -> None:
    result = runner.invoke(
        app,
        ["benchmark", "--site", "no_such_site", "--config", "configs/gru_baseline.yaml"],
    )
    assert result.exit_code == 2
    assert "site config not found" in result.output


def test_features_stops_cleanly_for_missing_site() -> None:
    result = runner.invoke(app, ["features", "--site", "no_such_site"])
    assert result.exit_code == 2
    assert "site config not found" in result.output


def test_train_requires_a_config_option() -> None:
    result = runner.invoke(app, ["train", "--site", "test_site"])
    assert result.exit_code != 0


def test_clean_reports_missing_site() -> None:
    result = runner.invoke(app, ["clean", "--site", "no_such_site"])
    assert result.exit_code == 2
    assert "site config not found" in result.output


def test_download_dry_run_makes_no_requests() -> None:
    result = runner.invoke(app, ["download", "--site", _example_site_id(), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "dry run: no requests made" in result.output
    assert "output dir:" in result.output


def test_download_reports_missing_site() -> None:
    result = runner.invoke(app, ["download", "--site", "no_such_site", "--dry-run"])
    assert result.exit_code == 2
    assert "site config not found" in result.output


def test_quality_without_interim_data_stops_cleanly() -> None:
    result = runner.invoke(app, ["quality", "--site", "no_such_site"])
    assert result.exit_code == 2
    assert "site config not found" in result.output


def test_download_nwp_dry_run_makes_no_requests() -> None:
    result = runner.invoke(app, ["download-nwp", "--site", _example_site_id(), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "dry run: no requests made" in result.output
    assert "output dir:" in result.output
    assert "leads=" in result.output


def test_phase7_commands_report_missing_site() -> None:
    commands = [
        ["download-climate", "--site", "no_such_site"],
        ["build-climate", "--site", "no_such_site"],
        ["download-nwp", "--site", "no_such_site", "--dry-run"],
        ["clean-nwp", "--site", "no_such_site"],
        ["validate-observations", "--site", "no_such_site", "--run", "run_1"],
    ]
    for command in commands:
        result = runner.invoke(app, command)
        assert result.exit_code == 2, (command, result.output)
        assert "site config not found" in result.output


def test_phase8_commands_report_missing_site() -> None:
    commands = [
        ["export", "--site", "no_such_site", "--run", "run_1"],
        ["promote", "--site", "no_such_site", "--version", "v1"],
        ["list-models", "--site", "no_such_site"],
        ["predict", "--site", "no_such_site"],
    ]
    for command in commands:
        result = runner.invoke(app, command)
        assert result.exit_code == 2, (command, result.output)
        assert "site config not found" in result.output


def test_predict_and_export_report_missing_model_with_train_hint(repo, monkeypatch) -> None:
    monkeypatch.setattr("cloudcast.cli.project_root", lambda: repo)

    export_result = runner.invoke(app, ["export", "--site", "test_site", "--run", "missing"])
    assert export_result.exit_code == 2
    assert "experiment run not found" in export_result.output
    assert "run `train` first" in export_result.output

    promote_result = runner.invoke(app, ["promote", "--site", "test_site", "--version", "missing"])
    assert promote_result.exit_code == 2
    assert "run `train` first" in promote_result.output

    predict_result = runner.invoke(app, ["predict", "--site", "test_site"])
    assert predict_result.exit_code == 2
    assert "run `train` first" in predict_result.output

    missing_bundle = runner.invoke(
        app, ["predict", "--site", "test_site", "--model", "missing_version"]
    )
    assert missing_bundle.exit_code == 2
    assert "model bundle not found" in missing_bundle.output
    assert "run `train` first" in missing_bundle.output


def test_list_models_reports_empty_registry(repo, monkeypatch) -> None:
    monkeypatch.setattr("cloudcast.cli.project_root", lambda: repo)
    result = runner.invoke(app, ["list-models", "--site", "test_site"])
    assert result.exit_code == 0, result.output
    assert "no exported models" in result.output


def test_export_cli_wires_packaging_and_prints_summary(monkeypatch) -> None:
    seen = {}

    def fake_export(site, run_id, root):
        seen["args"] = (site, run_id, root)
        return {
            "path": root / "models" / site / run_id,
            "manifest": {"kind": "sequence"},
            "files": ["a", "b"],
            "sequence_onnx": str(root / "models" / site / run_id / "sequence" / "model.onnx"),
        }

    monkeypatch.setattr("cloudcast.cli.export_run", fake_export)
    monkeypatch.setattr("cloudcast.cli.project_root", lambda: Path("/tmp/fake-root"))
    result = runner.invoke(app, ["export", "--site", "test_site", "--run", "run_1"])
    assert result.exit_code == 0, result.output
    assert seen["args"][0] == "test_site"
    assert seen["args"][1] == "run_1"
    assert "wrote" in result.output
    assert "kind: sequence; files: 2" in result.output
    assert "onnx:" in result.output


def test_promote_cli_passes_force_and_handles_already_active(monkeypatch) -> None:
    seen = {}

    def fake_promote(site, version, root, *, force=False):
        seen["call"] = (site, version, root, force)
        return {
            "changed": True,
            "site_id": site,
            "version": version,
            "validation_target": "cloud_cover",
            "validation_mae": 8.5,
            "previous_version": "old",
            "previous_validation_mae": 9.0,
            "forced": force,
        }

    monkeypatch.setattr("cloudcast.cli.promote_version", fake_promote)
    monkeypatch.setattr("cloudcast.cli.project_root", lambda: Path("/tmp/fake-root"))
    result = runner.invoke(app, ["promote", "--site", "test_site", "--version", "v2", "--force"])
    assert result.exit_code == 0, result.output
    assert seen["call"][0] == "test_site"
    assert seen["call"][1] == "v2"
    assert seen["call"][3] is True
    assert "promoted v2" in result.output
    assert "previous: old" in result.output
    assert "wrote" in result.output and "latest.json" in result.output

    monkeypatch.setattr(
        "cloudcast.cli.promote_version",
        lambda site, version, root, *, force=False: {
            "changed": False,
            "reason": "already active",
        },
    )
    again = runner.invoke(app, ["promote", "--site", "test_site", "--version", "v2"])
    assert again.exit_code == 0
    assert "already active" in again.output


def test_list_models_cli_formats_rows(monkeypatch) -> None:
    monkeypatch.setattr("cloudcast.cli.project_root", lambda: Path("/tmp/fake-root"))
    monkeypatch.setattr("cloudcast.cli.load_site", lambda site, root: object())
    rows = [
        {
            "version": "v2",
            "active": True,
            "kind": "sequence",
            "model": "gru",
            "validation_target": "cloud_cover",
            "validation_mae": 8.12345,
            "error": None,
        },
        {
            "version": "v1",
            "active": False,
            "kind": "tabular",
            "model": "lightgbm",
            "validation_target": "cloud_cover",
            "validation_mae": None,
            "error": "bad manifest",
        },
    ]
    monkeypatch.setattr("cloudcast.cli.list_model_versions", lambda site, root: rows)
    result = runner.invoke(app, ["list-models", "--site", "test_site"])
    assert result.exit_code == 0, result.output
    lines = result.output.strip().splitlines()
    assert lines[0].startswith("version\tactive\tkind")
    assert lines[1] == "v2\tyes\tsequence\tgru\tcloud_cover\t8.1235\t"
    assert lines[2] == "v1\tno\ttabular\tlightgbm\tcloud_cover\t-\tbad manifest"


def test_predict_cli_wires_options_warnings_and_files(repo, monkeypatch, tmp_path) -> None:
    seen = {}

    def fake_predict(site, **kwargs):
        seen["args"] = (site, kwargs)
        return {
            "site_id": site,
            "version": "v2",
            "issue_time": "2020-01-01T00:00:00+00:00",
            "frame": [1, 2, 3],
            "warnings": ["bundle was exported with numpy 1.0; installed version is 2.0"],
            "files": {
                "csv": tmp_path / "forecast.csv",
                "json": tmp_path / "forecast.json",
                "markdown": tmp_path / "forecast.md",
            },
        }

    monkeypatch.setattr("cloudcast.cli.run_prediction", fake_predict)
    monkeypatch.setattr("cloudcast.cli.project_root", lambda: repo)
    out_dir = tmp_path / "out"
    result = runner.invoke(
        app,
        [
            "predict",
            "--site",
            "test_site",
            "--model",
            "v2",
            "--refresh",
            "--issue-time",
            "2020-01-01T00:00:00Z",
            "--out-dir",
            str(out_dir),
        ],
    )
    assert result.exit_code == 0, result.output
    site, kwargs = seen["args"]
    assert site == "test_site"
    assert kwargs["model"] == "v2"
    assert kwargs["root"] == repo
    assert kwargs["refresh"] is True
    assert kwargs["issue_time"] == "2020-01-01T00:00:00Z"
    assert kwargs["out_dir"] == out_dir
    assert "warning: bundle was exported" in result.output
    assert "forecast site test_site version v2" in result.output
    assert "3 rows" in result.output
    assert "wrote" in result.output and "forecast.csv" in result.output


def test_predict_cli_reports_missing_dependency(monkeypatch) -> None:
    from cloudcast.models.dependencies import MissingDependencyError

    def fake_predict(site, **kwargs):
        raise MissingDependencyError("onnxruntime is required for ONNX inference")

    monkeypatch.setattr("cloudcast.cli.run_prediction", fake_predict)
    monkeypatch.setattr("cloudcast.cli.project_root", lambda: Path("/tmp/fake-root"))
    result = runner.invoke(app, ["predict", "--site", "test_site"])
    assert result.exit_code == 2
    assert "onnxruntime is required" in result.output


def test_phase8_help_lists_new_options() -> None:
    promote_help = runner.invoke(app, ["promote", "--help"])
    assert promote_help.exit_code == 0
    assert "--force" in promote_help.output
    predict_help = runner.invoke(app, ["predict", "--help"])
    assert predict_help.exit_code == 0
    for option in ("--model", "--refresh", "--issue-time", "--out-dir"):
        assert option in predict_help.output
