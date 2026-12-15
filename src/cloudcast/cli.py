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
from datetime import date, timedelta
from pathlib import Path
from typing import Annotated

import typer

from cloudcast import __version__
from cloudcast.compare import ComparisonError, compare_run
from cloudcast.data.clean import CleanError, build_table, write_interim
from cloudcast.data.download import (
    DownloadError,
    data_source_warning,
    plan_download,
    run,
)
from cloudcast.data.quality import build_site_report
from cloudcast.evaluate import evaluate_site, write_evaluate_report
from cloudcast.features.build import FeaturesError, build_site_features
from cloudcast.models.dependencies import MissingDependencyError
from cloudcast.train import run_ablations, run_training
from cloudcast.utils.config import (
    ConfigError,
    load_data,
    load_site,
    load_train,
    project_root,
)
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
    start_date: Annotated[
        date | None, typer.Option("--start-date", help="Override start date (YYYY-MM-DD).")
    ] = None,
    end_date: Annotated[
        date | None, typer.Option("--end-date", help="Override end date (YYYY-MM-DD).")
    ] = None,
    chunk_days: Annotated[
        int | None, typer.Option("--chunk-days", help="Request size in days (0 = one request).")
    ] = None,
    no_cache: Annotated[
        bool, typer.Option("--no-cache", help="Disable the on-disk request cache.")
    ] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print the request plan; make no requests.")
    ] = False,
) -> None:
    """Download Open-Meteo history for one site (raw data is never overwritten)."""
    root = project_root()
    try:
        plan = plan_download(
            site,
            root,
            start_date=start_date,
            end_date=end_date,
            chunk_days=chunk_days,
            no_cache=no_cache,
        )
        data_cfg = load_data(root)
    except (ConfigError, DownloadError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc

    site_cfg = plan.site
    typer.echo(
        f"site={site_cfg.site_id}  lat={site_cfg.latitude} lon={site_cfg.longitude}  "
        f"tz={site_cfg.timezone}"
    )
    typer.echo(
        f"dates={plan.start_date}..{plan.end_date}  requests={len(plan.requests)}  "
        f"models={list(site_cfg.models)}"
    )
    typer.echo(
        f"hourly vars={len(plan.hourly)}  daily vars={len(plan.daily)}  layout={site_cfg.layout}"
    )
    warning = data_source_warning(site_cfg, data_cfg)
    if warning:
        typer.secho(f"warning: {warning}", fg=typer.colors.YELLOW, err=True)
    if plan.end_date > date.today() - timedelta(days=5):
        typer.secho(
            "note: the newest ~5 days may be incomplete in the archive API (values can be NaN).",
            fg=typer.colors.YELLOW,
        )
    typer.echo(f"output dir: {plan.out_dir}")
    if dry_run:
        typer.echo("dry run: no requests made")
        return

    try:
        written = run(plan)
    except DownloadError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    if written:
        typer.echo(f"wrote {len(written)} file(s)")
    else:
        typer.echo("nothing new: every file already exists (raw data is immutable)")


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
def quality(
    site: Annotated[str, typer.Option("--site", help="Site id.")],
) -> None:
    """Write the by-year data-quality report from the interim parquet (no model involved)."""
    root = project_root()
    try:
        report, path = build_site_report(site, root)
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc

    index = report["time_index"]
    typer.echo(f"wrote {path}")
    typer.echo(
        f"{report['source']}: {index['rows']} rows, {index['missing_hours']} missing hours, "
        f"{len(report['missing_by_column'])} columns with NaN, "
        f"{sum(stats['count'] for stats in report['cloud'].values())} cloud values"
    )


@app.command()
def features(
    site: Annotated[str, typer.Option("--site", help="Site id, e.g. the site config stem.")],
) -> None:
    """Build model-ready features from one site's interim data."""
    root = project_root()
    try:
        frame, report, path = build_site_features(site, root)
    except (ConfigError, FeaturesError, FileNotFoundError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"wrote {path}")
    typer.echo(
        f"{report['rows']} rows, {report['feature_count']} features, "
        f"offset {report['fixed_utc_offset_hours']:+.1f} h; "
        f"groups {report['feature_groups']}"
    )


@app.command()
def train(
    site: Annotated[str, typer.Option("--site", help="Site id.")],
    config: Annotated[Path, typer.Option("--config", help="Model run config YAML.")],
    device: Annotated[str, typer.Option("--device", help="auto | cpu | gpu.")] = "auto",
) -> None:
    """Train a tabular model for one site (human-run; AGENTS.md rule 11)."""
    root = project_root()
    try:
        metrics = run_training(site, config, root, device=device)
    except (
        ConfigError,
        FeaturesError,
        FileNotFoundError,
        DeviceError,
        MissingDependencyError,
    ) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"wrote {metrics['run_dir']}")
    for target, block in metrics["target_metrics"].items():
        test = block.get("test", {}).get("overall")
        if test:
            typer.echo(
                f"{target}: test MAE {test['mae']:.3f}, RMSE {test['rmse']:.3f}, "
                f"bias {test['bias']:+.3f} (n={test['n']})"
            )


@app.command()
def ablate(
    site: Annotated[str, typer.Option("--site", help="Site id.")],
    config: Annotated[Path, typer.Option("--config", help="Model run config YAML.")],
    groups: Annotated[
        str | None,
        typer.Option(
            "--groups",
            help="Comma list of feature groups to drop; default drops each group in turn.",
        ),
    ] = None,
) -> None:
    """Feature-group ablations on validation only (human-run; T4.6)."""
    root = project_root()
    selected = tuple(part.strip() for part in (groups or "").split(",") if part.strip()) or None
    try:
        payload = run_ablations(site, config, root, groups=selected)
    except (ConfigError, FeaturesError, FileNotFoundError, MissingDependencyError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"wrote {payload['run_dir']}")
    for row in payload["variants"]:
        typer.echo(f"{row['variant']}: val MAE {row['mean_val_mae']:.3f}")


@app.command()
def evaluate(
    site: Annotated[str, typer.Option("--site", help="Site id.")],
    run_id: Annotated[
        str | None,
        typer.Option(
            "--run", help="Run id under experiments/<site_id>/ to compare with baselines."
        ),
    ] = None,
) -> None:
    """Evaluate baselines per horizon + slice, or compare a run (human-run)."""
    root = project_root()
    if run_id:
        try:
            payload = compare_run(site, run_id, root)
        except (ConfigError, ComparisonError, FileNotFoundError, ValueError) as exc:
            typer.secho(str(exc), fg=typer.colors.RED, err=True)
            raise typer.Exit(code=2) from exc
        typer.echo(f"wrote {root / 'experiments' / site / run_id / 'comparison.md'}")
        for target, splits in payload["summary"].items():
            test = splits.get("test")
            if test:
                typer.echo(
                    f"{target} test h>={payload['horizon_start_for_acceptance']}: "
                    f"MAE {test['mean_model_mae']:.3f}, "
                    f"skill vs persistence {test['mean_skill_vs_persistence']:+.3f}, "
                    f"vs climatology {test['mean_skill_vs_climatology']:+.3f}"
                )
        return

    try:
        report = evaluate_site(site, root)
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    out_dir = root / "experiments" / site / "baselines"
    json_path, md_path = write_evaluate_report(report, out_dir)
    typer.echo(f"wrote {json_path}")
    typer.echo(f"wrote {md_path}")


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
