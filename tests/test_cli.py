"""CLI behaviour: setup-check works, model commands stop before doing work."""

from __future__ import annotations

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
