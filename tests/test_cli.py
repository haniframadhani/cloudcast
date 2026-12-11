"""CLI behaviour: setup-check works, model commands stop before doing work."""

from __future__ import annotations

from typer.testing import CliRunner

from cloudcast.cli import app

runner = CliRunner()


def test_setup_check_reports_environment() -> None:
    result = runner.invoke(app, ["setup-check"])
    assert result.exit_code == 0, result.output
    assert "python:" in result.output
    assert "torch:" in result.output
    assert "site configs:" in result.output


def test_help_lists_documented_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("setup-check", "download", "clean", "train", "evaluate", "export", "predict"):
        assert command in result.output


def test_train_stops_with_pending_message() -> None:
    result = runner.invoke(
        app,
        ["train", "--site", "test_site", "--config", "configs/train.yaml", "--device", "cpu"],
    )
    assert result.exit_code == 2
    assert "not implemented yet" in result.output


def test_train_requires_a_config_option() -> None:
    result = runner.invoke(app, ["train", "--site", "test_site"])
    assert result.exit_code != 0


def test_clean_reports_missing_site() -> None:
    result = runner.invoke(app, ["clean", "--site", "no_such_site"])
    assert result.exit_code == 2
    assert "site config not found" in result.output
