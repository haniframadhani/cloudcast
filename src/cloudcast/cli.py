"""Command line interface: ``python -m cloudcast <command>``.

Model commands (train/evaluate/export/predict/promote/list-models) are for the
human to run (AGENTS.md rule 11); agents write code, configs and tests only.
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
from cloudcast.benchmark import run_benchmark
from cloudcast.compare import ComparisonError, compare_run
from cloudcast.compare_models import compare_models as build_model_comparison_report
from cloudcast.data.clean import CleanError, build_table, write_interim
from cloudcast.data.climate import ClimateError, clean_climate, download_climate
from cloudcast.data.download import (
    DownloadError,
    data_source_warning,
    plan_download,
    run,
)
from cloudcast.data.nwp import (
    NwpError,
    clean_nwp,
    download_nwp,
    plan_nwp_download,
)
from cloudcast.data.quality import build_site_report
from cloudcast.evaluate import evaluate_site, write_evaluate_report
from cloudcast.features.build import FeaturesError, build_site_features
from cloudcast.inference import InferenceError, run_prediction
from cloudcast.models.checkpoint import CheckpointError
from cloudcast.models.dependencies import MissingDependencyError
from cloudcast.models.sequence import SequenceError
from cloudcast.models.sequence_bundle import BundleError
from cloudcast.models.sequence_params import SEQUENCE_MODELS
from cloudcast.packaging import PackagingError, export_run, promote_version
from cloudcast.packaging import list_models as list_model_versions
from cloudcast.train import run_ablations, run_training
from cloudcast.train_sequence import run_sequence_training
from cloudcast.utils.bootstrap import (
    REPORT_JSON as BOOTSTRAP_JSON,
)
from cloudcast.utils.bootstrap import (
    REPORT_MD as BOOTSTRAP_MD,
)
from cloudcast.utils.bootstrap import (
    BootstrapError,
    compare_runs,
)
from cloudcast.utils.config import (
    ConfigError,
    load_data,
    load_site,
    load_train,
    project_root,
    read_model_name,
)
from cloudcast.utils.device import DeviceError, get_device
from cloudcast.validate_observations import (
    ObservationValidationError,
    validate_observations,
)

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


@app.command("download-climate")
def download_climate_command(
    site: Annotated[str, typer.Option("--site", help="Site id.")],
    source: Annotated[
        list[str] | None,
        typer.Option("--source", help="Climate source name to download; repeat for several."),
    ] = None,
) -> None:
    """Download raw climate-index files (ENSO/ONI, MJO); never overwrites raw data."""
    root = project_root()
    try:
        written = download_climate(site, root, sources=tuple(source) if source else None)
    except (ConfigError, ClimateError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    if written:
        typer.echo(f"wrote {len(written)} file(s)")
        for path in written:
            typer.echo(f"  {path}")
    else:
        typer.echo("nothing new: every raw climate file already exists (raw data is immutable)")


@app.command("build-climate")
def build_climate_command(
    site: Annotated[str, typer.Option("--site", help="Site id.")],
) -> None:
    """Parse raw climate-index files into the causal interim parquet."""
    root = project_root()
    try:
        records, report, path = clean_climate(site, root)
    except (ConfigError, ClimateError, FileNotFoundError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"wrote {path}")
    typer.echo(
        f"{report['rows']} rows, sources {report['sources']}, "
        f"valid {report['valid_start']} .. {report['valid_end']}, "
        f"available {report['available_start']} .. {report['available_end']}"
    )
    typer.echo(f"features: {', '.join(report['feature_names'])}")


@app.command("download-nwp")
def download_nwp_command(
    site: Annotated[str, typer.Option("--site", help="Site id.")],
    start_date: Annotated[
        date | None, typer.Option("--start-date", help="Override start date (YYYY-MM-DD).")
    ] = None,
    end_date: Annotated[
        date | None, typer.Option("--end-date", help="Override end date (YYYY-MM-DD).")
    ] = None,
    chunk_days: Annotated[
        int | None, typer.Option("--chunk-days", help="Request size in days (0 = one request).")
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print the request plan; make no requests.")
    ] = False,
) -> None:
    """Download Open-Meteo Previous Runs NWP chunks (raw data is immutable)."""
    root = project_root()
    try:
        plan = plan_nwp_download(
            site,
            root,
            start_date=start_date,
            end_date=end_date,
            chunk_days=chunk_days,
        )
    except (ConfigError, DownloadError, NwpError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    site_cfg = plan.site
    typer.echo(
        f"site={site_cfg.site_id}  model={plan.config.model}  leads={list(plan.config.lead_days)}"
    )
    typer.echo(
        f"dates={plan.start_date}..{plan.end_date}  requests={len(plan.requests)}  "
        f"variables={list(plan.config.variables)}"
    )
    typer.echo(f"output dir: {plan.raw_dir}")
    if dry_run:
        typer.echo("dry run: no requests made")
        return
    try:
        written = download_nwp(
            site,
            root,
            start_date=start_date,
            end_date=end_date,
            chunk_days=chunk_days,
        )
    except (ConfigError, DownloadError, NwpError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    if written:
        typer.echo(f"wrote {len(written)} file(s)")
    else:
        typer.echo("nothing new: every raw NWP file already exists (raw data is immutable)")


@app.command("clean-nwp")
def clean_nwp_command(
    site: Annotated[str, typer.Option("--site", help="Site id.")],
) -> None:
    """Combine raw Previous Runs NWP chunks into the interim hourly parquet."""
    root = project_root()
    try:
        table, report, path = clean_nwp(site, root)
    except (ConfigError, NwpError, FileNotFoundError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"wrote {path}")
    typer.echo(
        f"{report['rows']} rows, {report['columns']} columns, "
        f"{report['missing_hours']} missing hours, "
        f"{len(report['missing_fields'])} missing fields, "
        f"{report['start_utc']} .. {report['end_utc']}"
    )


@app.command("validate-observations")
def validate_observations_command(
    site: Annotated[str, typer.Option("--site", help="Site id.")],
    run_id: Annotated[
        str, typer.Option("--run", help="Run id under experiments/<site_id>/ to validate.")
    ],
    source: Annotated[
        str | None,
        typer.Option("--source", help="Observation source name (default: default_source)."),
    ] = None,
    target: Annotated[
        str, typer.Option("--target", help="Prediction target column to validate.")
    ] = "cloud_cover",
) -> None:
    """Validate a run's forecasts against station/satellite cloud observations (human-run)."""
    root = project_root()
    try:
        payload = validate_observations(
            site,
            run_id,
            root,
            source=source,
            target=target,
        )
    except (ConfigError, ObservationValidationError, FileNotFoundError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    run_dir = root / "experiments" / site / run_id
    report_source = payload["source"]
    typer.echo(f"wrote {run_dir / f'observation_validation_{report_source}.json'}")
    typer.echo(f"wrote {run_dir / f'observation_validation_{report_source}.md'}")
    for split_name, block in payload["splits"].items():
        model_mae = block["model"]["mae"]
        reanalysis_mae = block["reanalysis"]["mae"]
        model_text = f"{model_mae:.3f}" if model_mae is not None else "n/a"
        reanalysis_text = f"{reanalysis_mae:.3f}" if reanalysis_mae is not None else "n/a"
        typer.echo(
            f"{split_name}: model MAE vs observations {model_text}, "
            f"reanalysis MAE vs observations {reanalysis_text} (n={block['matched_rows']})"
        )


@app.command()
def features(
    site: Annotated[str, typer.Option("--site", help="Site id, e.g. the site config stem.")],
) -> None:
    """Build model-ready features from one site's interim data."""
    root = project_root()
    try:
        frame, report, path = build_site_features(site, root)
    except (ConfigError, ClimateError, FeaturesError, FileNotFoundError, NwpError) as exc:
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
    seed: Annotated[
        int | None,
        typer.Option("--seed", help="Override the run seed (sequence models; multi-seed runs)."),
    ] = None,
    resume: Annotated[
        str | None,
        typer.Option(
            "--resume",
            help="Sequence run id or checkpoint dir to resume from (experiments/<site>/<run>).",
        ),
    ] = None,
) -> None:
    """Train a tabular or sequence model for one site (human-run; AGENTS.md rule 11)."""
    root = project_root()
    try:
        model_name = read_model_name(config, root)
        if model_name in SEQUENCE_MODELS:
            metrics = run_sequence_training(
                site,
                config,
                root,
                device=device,
                resume=resume,
                seed=seed,
            )
        else:
            if seed is not None or resume is not None:
                raise ConfigError(
                    "--seed and --resume are supported for sequence models only; "
                    "set seed in the tabular model config"
                )
            metrics = run_training(site, config, root, device=device)
    except (
        ConfigError,
        ClimateError,
        FeaturesError,
        NwpError,
        FileNotFoundError,
        DeviceError,
        MissingDependencyError,
        SequenceError,
        CheckpointError,
        BundleError,
    ) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"wrote {metrics['run_dir']}")
    for target, block in metrics["target_metrics"].items():
        test_block = block.get("test", {})
        test = test_block.get("overall")
        if test:
            typer.echo(
                f"{target}: test MAE {test['mae']:.3f}, RMSE {test['rmse']:.3f}, "
                f"bias {test['bias']:+.3f} (n={test['n']})"
            )
        probabilistic = test_block.get("probabilistic")
        if probabilistic:
            if "crps" in probabilistic:
                coverage = probabilistic.get("coverage_80")
                coverage_text = f"{coverage:.3f}" if coverage is not None else "n/a"
                crps = probabilistic.get("crps")
                crps_text = f"{crps:.3f}" if crps is not None else "n/a"
                typer.echo(f"{target}: test CRPS {crps_text}, 80% coverage {coverage_text}")
            elif "accuracy" in probabilistic:
                accuracy = probabilistic.get("accuracy")
                accuracy_text = f"{accuracy:.3f}" if accuracy is not None else "n/a"
                brier = probabilistic.get("brier")
                brier_text = f"{brier:.3f}" if brier is not None else "n/a"
                ece = probabilistic.get("ece")
                ece_text = f"{ece:.3f}" if ece is not None else "n/a"
                typer.echo(
                    f"{target}: test accuracy {accuracy_text}, Brier {brier_text}, ECE {ece_text}"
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
    except (
        ConfigError,
        ClimateError,
        FeaturesError,
        NwpError,
        FileNotFoundError,
        MissingDependencyError,
    ) as exc:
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


@app.command("compare-models")
def compare_models_command(
    site: Annotated[str, typer.Option("--site", help="Site id.")],
    run_ids: Annotated[
        list[str] | None,
        typer.Option("--run", help="Run id to include; repeat for several runs."),
    ] = None,
    runs: Annotated[
        str | None,
        typer.Option("--runs", help="Comma-separated run ids to include."),
    ] = None,
    days: Annotated[
        int | None,
        typer.Option(
            "--days",
            help="Compare every run for a 1-day (24 h) or 7-day (168 h) horizon "
            "on the newest data snapshot.",
        ),
    ] = None,
    baseline_run: Annotated[
        str | None,
        typer.Option("--baseline-run", help="Run id to use as the baseline (default: LightGBM)."),
    ] = None,
    out_dir: Annotated[
        Path | None,
        typer.Option("--out-dir", help="Directory for model_comparison.json/md."),
    ] = None,
) -> None:
    """Compare models/seeds under identical splits and metrics (T5.6; human-run)."""
    root = project_root()
    selected: list[str] = list(run_ids or [])
    if runs:
        selected.extend(part.strip() for part in runs.split(",") if part.strip())
    try:
        payload = build_model_comparison_report(
            site,
            run_ids=selected or None,
            days=days,
            baseline_run=baseline_run,
            root=root,
            out_dir=out_dir,
        )
    except (ConfigError, ComparisonError, FileNotFoundError, ValueError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    destination = out_dir if out_dir is not None else root / "experiments" / site
    typer.echo(f"wrote {destination / 'model_comparison.md'}")
    typer.echo(f"wrote {destination / 'model_comparison.json'}")
    for target, block in payload.get("targets", {}).items():
        for label, group in block.get("groups", {}).items():
            test = group.get("splits", {}).get("test")
            if not test:
                continue
            agg = test["aggregates"]["h_ge_3"]["mae"]
            if agg["mean"] is not None:
                typer.echo(
                    f"{target} · {label} ({group['n_seeds']} seed(s)): "
                    f"test MAE h>=3 {agg['mean']:.3f}"
                    + (f" ± {agg['std']:.3f}" if agg["std"] is not None else "")
                )


@app.command("compare-runs")
def compare_runs_command(
    site: Annotated[str, typer.Option("--site", help="Site id.")],
    run_a: Annotated[str, typer.Option("--run-a", help="First run id (A).")],
    run_b: Annotated[str, typer.Option("--run-b", help="Second run id (B).")],
    split: Annotated[str, typer.Option("--split", help="Split to compare.")] = "test",
    target: Annotated[str, typer.Option("--target", help="Target column.")] = "cloud_cover",
    horizon_min: Annotated[
        int, typer.Option("--horizon-min", help="Minimum horizon for the acceptance subset.")
    ] = 3,
    block_days: Annotated[int, typer.Option("--block-days", help="Block length in days.")] = 7,
    resamples: Annotated[int, typer.Option("--resamples", help="Bootstrap resamples.")] = 1000,
    seed: Annotated[int, typer.Option("--seed", help="Bootstrap RNG seed.")] = 0,
    alpha: Annotated[float, typer.Option("--alpha", help="1 - confidence level.")] = 0.05,
    out_dir: Annotated[
        Path | None,
        typer.Option("--out-dir", help="Directory for bootstrap.json/md."),
    ] = None,
) -> None:
    """Paired 7-day block bootstrap of the MAE difference between two runs (human-run)."""
    root = project_root()
    try:
        payload = compare_runs(
            site,
            run_a,
            run_b,
            split=split,
            target=target,
            horizon_min=horizon_min,
            block_days=block_days,
            n_resamples=resamples,
            seed=seed,
            alpha=alpha,
            root=root,
            out_dir=out_dir,
        )
    except (ConfigError, BootstrapError, FileNotFoundError, ValueError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    destination = (
        out_dir
        if out_dir is not None
        else root / "experiments" / site / "bootstrap" / f"{run_a}__vs__{run_b}"
    )
    key = f"h>={horizon_min}"
    block = payload["metrics"]["accepted"]
    if block["mae_a"] is None or block["mae_b"] is None or block["diff"] is None:
        summary = f"{target} · {key}: MAE not available"
    else:
        summary = (
            f"{target} · {key}: MAE {run_a} {block['mae_a']:.3f} vs {run_b} "
            f"{block['mae_b']:.3f}; diff {block['diff']:+.3f}"
        )
        if block["diff_ci_low"] is not None and block["diff_ci_high"] is not None:
            summary += f" ({block['diff_ci_low']:+.3f} .. {block['diff_ci_high']:+.3f})"
        if block["p_two_sided"] is not None:
            summary += f", p={block['p_two_sided']:.3f}"
    typer.echo(summary)
    typer.echo(f"wrote {destination / BOOTSTRAP_JSON}")
    typer.echo(f"wrote {destination / BOOTSTRAP_MD}")


@app.command()
def benchmark(
    site: Annotated[str, typer.Option("--site", help="Site id.")],
    config: Annotated[Path, typer.Option("--config", help="Sequence model config YAML.")],
    device: Annotated[str, typer.Option("--device", help="auto | cpu | gpu.")] = "auto",
    steps: Annotated[int, typer.Option("--steps", help="Timed training steps per device.")] = 5,
    batch_size: Annotated[
        int | None,
        typer.Option("--batch-size", help="Override the config batch size."),
    ] = None,
) -> None:
    """Benchmark synthetic CPU vs GPU step speed for a sequence model (human-run)."""
    root = project_root()
    try:
        payload = run_benchmark(
            site,
            config,
            root,
            device=device,
            steps=steps,
            batch_size=batch_size,
        )
    except (
        ConfigError,
        FileNotFoundError,
        DeviceError,
        MissingDependencyError,
        SequenceError,
        ValueError,
    ) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"wrote {payload['out_dir']}")
    for row in payload["results"]:
        if row.get("status") == "ok":
            typer.echo(
                f"{row['device']}: {row['seconds_per_step']:.4f} s/step, "
                f"{row['samples_per_second']:.1f} samples/s"
            )
        else:
            typer.echo(f"{row['device']}: {row.get('status')} ({row.get('error', '')})")
    speedup = payload.get("gpu_speedup_cpu_over_gpu")
    if speedup is not None:
        typer.echo(f"GPU speedup (CPU/GPU step time): {speedup:.2f}x")


@app.command()
def export(
    site: Annotated[str, typer.Option("--site", help="Site id.")],
    run_id: Annotated[str, typer.Option("--run", help="Run id under experiments/<site_id>/.")],
) -> None:
    """Export a run to models/<site_id>/<version>/ (human-run)."""
    root = project_root()
    try:
        payload = export_run(site, run_id, root)
    except (ConfigError, FileNotFoundError, PackagingError, ValueError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"wrote {payload['path']}")
    typer.echo(f"kind: {payload['manifest'].get('kind')}; files: {len(payload['files'])}")
    if payload.get("sequence_onnx"):
        typer.echo(f"onnx: {payload['sequence_onnx']}")


@app.command()
def promote(
    site: Annotated[str, typer.Option("--site", help="Site id.")],
    version: Annotated[str, typer.Option("--version", help="Version under models/<site_id>/.")],
    force: Annotated[
        bool, typer.Option("--force", help="Promote even if validation MAE does not improve.")
    ] = False,
) -> None:
    """Point models/<site_id>/latest.json at a version (human-run)."""
    root = project_root()
    try:
        payload = promote_version(site, version, root, force=force)
    except (ConfigError, FileNotFoundError, PackagingError, ValueError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    if not payload.get("changed"):
        typer.echo(
            f"{version} is already active for site {site} ({payload.get('reason', 'unchanged')})"
        )
        return
    typer.echo(
        f"promoted {payload['version']} for site {payload['site_id']} "
        f"(validation {payload.get('validation_target')} MAE "
        f"{payload.get('validation_mae')})"
    )
    if payload.get("previous_version"):
        typer.echo(
            f"previous: {payload['previous_version']} "
            f"(MAE {payload.get('previous_validation_mae')})"
        )
    typer.echo(f"wrote {root / 'models' / site / 'latest.json'}")


@app.command("list-models")
def list_models(
    site: Annotated[str, typer.Option("--site", help="Site id.")],
) -> None:
    """List exported versions and their metrics for one site."""
    root = project_root()
    try:
        load_site(site, root)
        rows = list_model_versions(site, root)
    except (ConfigError, FileNotFoundError, PackagingError, ValueError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    if not rows:
        typer.echo(f"no exported models for site {site}; run `train` and `export` first")
        return
    typer.echo("version\tactive\tkind\tmodel\ttarget\tmae\terror")
    for row in rows:
        mae = row.get("validation_mae")
        mae_text = f"{float(mae):.4f}" if mae is not None else "-"
        typer.echo(
            "\t".join(
                [
                    str(row.get("version") or ""),
                    "yes" if row.get("active") else "no",
                    str(row.get("kind") or "-"),
                    str(row.get("model") or "-"),
                    str(row.get("validation_target") or "-"),
                    mae_text,
                    str(row.get("error") or ""),
                ]
            )
        )


@app.command()
def predict(
    site: Annotated[str, typer.Option("--site", help="Site id.")],
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            help="Bundle path or version id; default is the active version in latest.json.",
        ),
    ] = None,
    refresh: Annotated[
        bool,
        typer.Option("--refresh", help="Download missing raw data and rebuild the interim table."),
    ] = False,
    issue_time: Annotated[
        str | None,
        typer.Option(
            "--issue-time",
            help="Forecast issue time (ISO-8601 UTC); default is the latest valid interim row.",
        ),
    ] = None,
    out_dir: Annotated[
        Path | None,
        typer.Option("--out-dir", help="Directory for forecast.csv/json/md."),
    ] = None,
) -> None:
    """Forecast from a saved bundle; never trains (human-run)."""
    root = project_root()
    try:
        payload = run_prediction(
            site,
            model=model,
            root=root,
            refresh=refresh,
            issue_time=issue_time,
            out_dir=out_dir,
        )
    except (
        ConfigError,
        FileNotFoundError,
        PackagingError,
        InferenceError,
        MissingDependencyError,
        ValueError,
    ) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    for warning in payload.get("warnings") or []:
        typer.secho(f"warning: {warning}", fg=typer.colors.YELLOW, err=True)
    typer.echo(
        f"forecast site {payload['site_id']} version {payload['version']} "
        f"at {payload['issue_time']}: {len(payload['frame'])} rows"
    )
    for file_path in (payload.get("files") or {}).values():
        typer.echo(f"wrote {file_path}")


if __name__ == "__main__":  # pragma: no cover
    app(prog_name="cloudcast")
