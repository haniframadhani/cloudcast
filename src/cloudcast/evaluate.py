"""Evaluate baseline and model predictions per horizon and slice (TASKS.md T3.4).

Reads the interim parquet for one site, builds a chronological split with a purge
gap, computes every baseline (EVALUATION.md §2) on the validation and test sets,
and writes ``experiments/<site>/baselines/metrics.json`` + ``metrics.md``.
True model runs (Phase 4) reuse the same :mod:`cloudcast.utils.metrics` helpers.
Human-run; the agent only implements it (AGENTS.md rule 11).
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

from cloudcast.models.baselines import BASELINES, climatology, diurnal_persistence, persistence
from cloudcast.models.split import chronological_split
from cloudcast.utils.config import (
    load_data,
    load_features,
    load_site,
    load_train,
    project_root,
)
from cloudcast.utils.metrics import per_horizon_report, slice_report

TIME_COLUMN = "time_utc"


def _predictions(
    baseline: str, series: pd.Series, horizons: list[int], want: pd.DatetimeIndex, train, timezone
) -> pd.DataFrame:
    if baseline == "persistence":
        return persistence(series, horizons, want)
    if baseline == "diurnal_persistence":
        return diurnal_persistence(series, horizons, want)
    if baseline == "climatology":
        return climatology(series, horizons, want, train, timezone)
    raise ValueError(f"unknown baseline {baseline!r}")


def evaluate_site(
    site_id: str,
    root: Path | None = None,
    *,
    horizons_h: tuple[int, ...] | list[int] | None = None,
    purge_gap_h: int | None = None,
) -> dict:
    """Build split + baselines for one site and return the report dict.

    ``horizons_h`` / ``purge_gap_h`` optionally evaluate with another run's
    horizon policy (e.g. a 1-168 h model whose derived split gap is 336 h).
    ``diurnal_persistence`` is only defined for horizons <= 24 h and is
    therefore reported for that subset only when longer horizons are present.
    """
    base = Path(root) if root is not None else project_root()
    site = load_site(site_id, base)
    data = load_data(base)
    train_cfg = load_train(base)
    features = load_features(base)
    if horizons_h is not None:
        parsed = tuple(int(h) for h in horizons_h)
        if not parsed or min(parsed) < 1:
            raise ValueError("evaluate_site horizons_h must be a non-empty list of positive ints")
        features = replace(features, horizons_h=parsed)

    parquet = base / data.interim_dir.format(site_id=site.site_id) / f"{data.source}_hourly.parquet"
    if not parquet.is_file():
        raise FileNotFoundError(
            f"{parquet} not found; run `python -m cloudcast clean --site {site.site_id}` first"
        )
    table = pd.read_parquet(parquet).set_index(TIME_COLUMN).sort_index()
    timezone = site.timezone if site.timezone != "auto" else None
    targets = [t for t in features.targets if t in table.columns]

    index = table.index
    derived_gap = features.purge_gap_h
    purge_gap_h = int(purge_gap_h) if purge_gap_h is not None else derived_gap
    if purge_gap_h < 0:
        raise ValueError("evaluate_site purge_gap_h must be >= 0")
    split = chronological_split(index, train_cfg.val_years, train_cfg.test_years, purge_gap_h)
    want = {"val": split.val, "test": split.test}
    horizons = list(features.horizons_h)

    report = {
        "site_id": site_id,
        "source": data.source,
        "purge_gap_h": purge_gap_h,
        "horizons_h": horizons,
        "baselines": sorted(BASELINES),
        "splits": split.boundaries(),
    }
    for name in ("val", "test"):
        report[name] = {}
        for target in targets:
            series = table[target]
            block: dict = {"per_horizon": {}, "slices": {}}
            overall: dict = {}
            for baseline in BASELINES:
                base_horizons = (
                    [h for h in horizons if h <= 24]
                    if baseline == "diurnal_persistence"
                    else horizons
                )
                if not base_horizons:
                    continue
                pred = _predictions(
                    baseline, series, base_horizons, want[name], split.train, timezone
                )
                actual = series.reindex(want[name])
                overall[baseline] = {
                    "per_horizon": per_horizon_report(pred, actual).to_dict(orient="records")
                }
                overall[baseline]["slices"] = {
                    key: df.to_dict(orient="records")
                    for key, df in slice_report(pred, actual, timezone).items()
                }
            block["baselines"] = overall
            report[name][target] = block
    return report


def write_evaluate_report(report: dict, out_dir: Path) -> tuple[Path, Path]:
    """Write ``metrics.json`` and ``metrics.md`` under ``out_dir``; return paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "metrics.json"
    json_path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    md = _render_markdown(report)
    md_path = out_dir / "metrics.md"
    md_path.write_text(md, encoding="utf-8", newline="\n")
    return json_path, md_path


def _render_markdown(report: dict) -> str:  # pragma: no cover - thin rendering for the human
    lines = [f"# Baselines — {report['site_id']} — {report['source']}", ""]
    lines.append("**Splits** (metrics.json): " + json.dumps(report.get("splits", {})))
    lines.append("")
    for name in ("val", "test"):
        for target, block in report.get(name, {}).items():
            lines.append(f"## {name} — `{target}`")
            for baseline, b in block["baselines"].items():
                mae = {(r["horizon_h"]): round(r["mae"], 3) for r in b["per_horizon"]}
                lines.append(f"- **{baseline}** MAE/h: {mae}")
            lines.append("")
    lines.append("Slices (hour/season/month/year) are in metrics.json.")
    return "\n".join(lines)
