"""Command line interface: ``python -m cloudcast <command>``.

Only ``setup-check`` is implemented in this scaffold (Phase 0). Every model
command is registered with its final option names but stops with exit code 2
until its pipeline stage is built; agents never run the model commands
(AGENTS.md rule 11).
"""

from __future__ import annotations

import importlib.metadata
import platform
import sys
from pathlib import Path
from typing import Annotated

import typer

from cloudcast import __version__
from cloudcast.data.clean import CleanError, build_table, write_interim
from cloudcast.utils.config import ConfigError, load_data, load_site, load_train, project_root
from cloudcast.utils.device import DeviceError, get_device

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="Cloud-cover forecasting CLI. One trained model per site.",
)


def _distribution_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _torch_build() -> str:
    """Return a one-line torch build description without importing torch twice."""
    version = _distribution_version("torch")
    if version is None:
        return "not installed (device auto -> cpu)"
    try:
        import torch
    except ImportError:  # pragma: no cover - metadata and import disagree
        return f"{version} (import failed)"
    if getattr(torch.version, "hip", None):
        return f"{version} (ROCm {torch.version.hip})"
    if getattr(torch.version, "cuda", None):
        return f"{version} (CUDA {torch.version.cuda})"
    return f"{version} (CPU build)"


@app.callback()
def main() -> None:
    """Cloud-cover forecasting from Open-Meteo historical data."""


@app.command("setup-check")
def setup_check() -> None:
    """Report OS, Python, package, torch/device, onnxruntime, lightgbm."""
    root = project_root()
    typer.echo(f"os: {platform.system()} {platform.release()} ({platform.machine()})")
    typer.echo(f"python: {sys.version.split()[0]} ({sys.executable})")
    typer.echo(f"package: cloudcast {__version__}")
    typer.echo(f"torch: {_torch_build()}")
    for name in ("onnxruntime", "lightgbm", "scikit-learn"):
        typer.echo(f"{name}: {_distribution_version(name) or 'not installed'}")

    try:
        train_cfg = load_train(root)
        typer.echo(f"device (configs/train.yaml: {train_cfg.device}): {get_device(train_cfg)}")
    except (ConfigError, DeviceError) as exc:
        typer.echo(f"device: unavailable ({exc})")

    sites = sorted(path.stem for path in (root / "configs" / "sites").glob("*.yaml"))
    typer.echo(f"site configs: {', '.join(sites) if sites else 'none'}")


def _pending(command: str, task: str) -> None:
    typer.secho(
        f"'{command}' is not implemented yet ({task} in TASKS.md).",
        fg=typer.colors.YELLOW,
        err=True,
    )
    raise typer.Exit(code=2)


@app.command()
def download(
    site: Annotated[str, typer.Option("--site", help="Site id, e.g. the site config stem.")],
) -> None:
    """Download Open-Meteo history for one site (raw data is never overwritten)."""
    _pending("download", "T2.3")


@app.command()
def clean(
    site: Annotated[str, typer.Option("--site", help="Site id.")],
) -> None:
    """Build the hourly UTC parquet from raw downloads (no model involved)."""
    root = project_root()
    data_cfg = load_data(root)
    try:
        site_cfg = load_site(site, root)
        table, report = build_table(site_cfg.raw_dir(root), data_cfg.source)
    except (ConfigError, CleanError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc

    interim_dir = root / data_cfg.interim_dir.format(site_id=site)
    path = write_interim(table, report, interim_dir)
    typer.echo(f"wrote {path}")
    typer.echo(
        f"{report['rows']} rows, {report['columns']} columns, "
        f"{report['missing_hours']} missing hours, "
        f"{len(report['missing_by_column'])} columns with NaN"
    )


@app.command()
def features(
    site: Annotated[str, typer.Option("--site", help="Site id, e.g. the site config stem.")],
) -> None:
    """Build model-ready features from one site's interim data."""
    _pending("features", "T4.1-T4.3")


@app.command()
def train(
    site: Annotated[str, typer.Option("--site", help="Site id.")],
    config: Annotated[Path, typer.Option("--config", help="Run config YAML.")],
    device: Annotated[str, typer.Option("--device", help="auto | cpu | gpu.")] = "auto",
) -> None:
    """Train a model for one site (human-run; AGENTS.md rule 11)."""
    _pending("train", "T4.5")


@app.command()
def evaluate(
    site: Annotated[str, typer.Option("--site", help="Site id.")],
    run_id: Annotated[str, typer.Option("--run", help="Run id under experiments/<site_id>/.")],
) -> None:
    """Evaluate a finished run against the baselines (human-run)."""
    _pending("evaluate", "T3.4")


@app.command()
def export(
    site: Annotated[str, typer.Option("--site", help="Site id.")],
    run_id: Annotated[str, typer.Option("--run", help="Run id under experiments/<site_id>/.")],
) -> None:
    """Export a run to models/<site_id>/<version>/ (human-run)."""
    _pending("export", "T8.1b")


@app.command()
def promote(
    site: Annotated[str, typer.Option("--site", help="Site id.")],
    version: Annotated[str, typer.Option("--version", help="Version under models/<site_id>/.")],
) -> None:
    """Point models/<site_id>/latest.json at a version (human-run)."""
    _pending("promote", "T8.1f")


@app.command("list-models")
def list_models(
    site: Annotated[str, typer.Option("--site", help="Site id.")],
) -> None:
    """List exported versions and their metrics for one site."""
    _pending("list-models", "T8.1f")


@app.command()
def predict(
    site: Annotated[str, typer.Option("--site", help="Site id.")],
    model: Annotated[
        Path | None, typer.Option("--model", help="Bundle path; default is the active version.")
    ] = None,
) -> None:
    """Forecast from a saved bundle; never trains (human-run)."""
    _pending("predict", "T8.1")


if __name__ == "__main__":  # pragma: no cover
    app(prog_name="cloudcast")
