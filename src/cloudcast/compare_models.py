"""Multi-run, multi-seed model comparison report (TASKS.md T5.6).

Reads the ``metrics.json`` files written by ``train`` (tabular or sequence) and
groups runs by their ``experiment_name`` (falling back to ``model``). Every group
reports mean ± sample std over seeds, per horizon and aggregated over all
horizons and the acceptance subset ``h >= 3``. All selected runs must share the
same chronological split, source and horizons; the Phase 4 LightGBM baseline is
used for the delta comparisons unless ``--baseline-run`` overrides it.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from cloudcast.compare import (
    BASELINE_NAMES,
    HORIZON_START,
    ComparisonError,
    baseline_report_matches,
)
from cloudcast.evaluate import evaluate_site
from cloudcast.utils.config import project_root

METRICS = (
    "mae",
    "rmse",
    "bias",
    *(f"skill_vs_{name}" for name in BASELINE_NAMES),
)
AGGREGATE_KEYS = ("all_h", "h_ge_3")
REPORT_JSON = "model_comparison.json"
REPORT_MD = "model_comparison.md"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _site_runs_dir(base: Path, site_id: str) -> Path:
    return base / "experiments" / site_id


def _discover_run_ids(base: Path, site_id: str) -> list[str]:
    site_dir = _site_runs_dir(base, site_id)
    if not site_dir.is_dir():
        return []
    run_ids: list[str] = []
    for child in sorted(site_dir.iterdir()):
        if not child.is_dir() or child.name == "baselines":
            continue
        if (child / "metrics.json").is_file():
            run_ids.append(child.name)
    return run_ids


def _load_runs(
    base: Path, site_id: str, run_ids: list[str] | None
) -> list[tuple[str, dict[str, Any]]]:
    explicit = run_ids is not None
    selected = list(run_ids) if explicit else _discover_run_ids(base, site_id)
    if not selected:
        raise ComparisonError(f"no runs with metrics.json found under experiments/{site_id}/")
    runs: list[tuple[str, dict[str, Any]]] = []
    seen: set[str] = set()
    for run_id in selected:
        if run_id in seen:
            continue
        seen.add(run_id)
        path = _site_runs_dir(base, site_id) / run_id / "metrics.json"
        if not path.is_file():
            if explicit:
                raise ComparisonError(f"metrics.json not found for run {run_id!r}: {path}")
            continue
        metrics = _load_json(path)
        if not metrics.get("target_metrics"):
            if explicit:
                raise ComparisonError(f"run {run_id!r} has no target_metrics")
            continue
        runs.append((run_id, metrics))
    if not runs:
        raise ComparisonError(f"no comparable runs found for site {site_id!r}")
    return runs


def _split_identity(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "splits": metrics.get("splits"),
        "horizons_h": [int(h) for h in metrics.get("horizons_h", [])],
        "source": metrics.get("source"),
        "purge_gap_h": metrics.get("purge_gap_h"),
    }


def _max_horizon(metrics: dict[str, Any]) -> int:
    horizons = metrics.get("horizons_h") or []
    return max((int(h) for h in horizons), default=0)


def _split_end(metrics: dict[str, Any], split_name: str = "test") -> str:
    value = (metrics.get("splits") or {}).get(split_name)
    if not isinstance(value, str) or ".." not in value:
        return ""
    return value.rsplit("..", 1)[-1].strip()


def _select_days_runs(
    runs: list[tuple[str, dict[str, Any]]],
    days: int,
) -> list[tuple[str, dict[str, Any]]]:
    """Pick every run with the requested horizon on the newest data snapshot."""
    expected = int(days) * 24
    matching = [(run_id, metrics) for run_id, metrics in runs if _max_horizon(metrics) == expected]
    if not matching:
        available = sorted({_max_horizon(metrics) for _, metrics in runs})
        raise ComparisonError(
            f"no runs with a {days}-day horizon ({expected} h) found; "
            f"available maximum horizons: {available}"
        )
    groups: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for run_id, metrics in matching:
        key = json.dumps(_split_identity(metrics), sort_keys=True, default=str)
        groups[key].append((run_id, metrics))

    def recency(group: list[tuple[str, dict[str, Any]]]) -> tuple[str, int, str]:
        test_end = _split_end(group[0][1])
        latest_run = max(run_id for run_id, _ in group)
        return (test_end, len(group), latest_run)

    chosen = max(groups.values(), key=recency)
    return sorted(chosen, key=lambda item: item[0])


def _validate_compatible(runs: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    first_id, first = runs[0]
    identity = _split_identity(first)
    for run_id, metrics in runs[1:]:
        other = _split_identity(metrics)
        for key in ("splits", "horizons_h", "source", "purge_gap_h"):
            if other[key] != identity[key]:
                raise ComparisonError(
                    f"runs are not comparable: {run_id!r} has a different {key} "
                    f"({other[key]!r}) than {first_id!r} ({identity[key]!r}). "
                    "Select runs with the same data snapshot, split and horizon policy "
                    "using --run/--runs."
                )
    return identity


def _baseline_per_horizon(
    baseline_report: dict[str, Any],
    target: str,
    split_name: str,
) -> dict[str, dict[int, float]]:
    block = baseline_report.get(split_name, {}).get(target, {}).get("baselines", {})
    result: dict[str, dict[int, float]] = {}
    for name in BASELINE_NAMES:
        rows = block.get(name, {}).get("per_horizon", [])
        result[name] = {int(row["horizon_h"]): float(row["mae"]) for row in rows}
    return result


def _extract_seed_horizons(
    metrics: dict[str, Any],
    target: str,
    split_name: str,
    baseline_report: dict[str, Any],
) -> dict[int, dict[str, float]] | None:
    block = metrics.get("target_metrics", {}).get(target, {}).get(split_name)
    if not block:
        return None
    baseline_maps = _baseline_per_horizon(baseline_report, target, split_name)
    result: dict[int, dict[str, float]] = {}
    for row in block.get("per_horizon", []):
        horizon = int(row["horizon_h"])
        entry = {
            "mae": float(row["mae"]),
            "rmse": float(row["rmse"]) if row.get("rmse") is not None else math.nan,
            "bias": float(row["bias"]) if row.get("bias") is not None else math.nan,
        }
        for name in BASELINE_NAMES:
            base = baseline_maps.get(name, {}).get(horizon)
            entry[f"skill_vs_{name}"] = (
                1.0 - entry["mae"] / base
                if base is not None and math.isfinite(base) and base > 0
                else math.nan
            )
        result[horizon] = entry
    return result or None


def _mean_std(values: list[float]) -> dict[str, float | None]:
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return {"mean": None, "std": None}
    mean = sum(finite) / len(finite)
    if len(finite) >= 2:
        variance = sum((value - mean) ** 2 for value in finite) / (len(finite) - 1)
        std: float | None = math.sqrt(variance)
    else:
        std = None
    return {"mean": mean, "std": std}


def _aggregate_seed_value(
    seed_horizons: dict[int, dict[str, float]],
    metric: str,
    selected_horizons: list[int],
) -> float:
    values = [
        seed_horizons[h][metric]
        for h in selected_horizons
        if h in seed_horizons and math.isfinite(seed_horizons[h].get(metric, math.nan))
    ]
    return sum(values) / len(values) if values else math.nan


def _summarize_group(
    entries: list[dict[str, Any]],
    horizons: list[int],
    baseline_horizons: dict[int, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Aggregate aligned seed entries for one model/target/split."""
    selected = {
        "all_h": sorted(horizons),
        "h_ge_3": sorted(h for h in horizons if h >= HORIZON_START),
    }
    aggregates: dict[str, dict[str, Any]] = {key: {} for key in AGGREGATE_KEYS}
    for key, chosen in selected.items():
        for metric in METRICS:
            per_seed = [
                _aggregate_seed_value(entry["horizons"], metric, chosen) for entry in entries
            ]
            aggregates[key][metric] = _mean_std(per_seed)
        if baseline_horizons is not None:
            baseline_mae = _aggregate_seed_value(baseline_horizons, "mae", chosen)
            model_mae = aggregates[key]["mae"]["mean"]
            aggregates[key]["delta_vs_baseline_mae"] = (
                model_mae - baseline_mae
                if model_mae is not None and math.isfinite(baseline_mae)
                else None
            )

    per_horizon_rows: list[dict[str, Any]] = []
    for horizon in sorted(horizons):
        row: dict[str, Any] = {"horizon_h": horizon}
        for metric in METRICS:
            values = [
                entry["horizons"][horizon][metric]
                for entry in entries
                if horizon in entry["horizons"]
                and math.isfinite(entry["horizons"][horizon].get(metric, math.nan))
            ]
            stats = _mean_std(values)
            row[f"{metric}_mean"] = stats["mean"]
            row[f"{metric}_std"] = stats["std"]
        if baseline_horizons is not None:
            baseline_entry = baseline_horizons.get(horizon)
            baseline_mae = baseline_entry.get("mae") if baseline_entry is not None else None
            row["delta_vs_baseline_mae"] = (
                row["mae_mean"] - baseline_mae
                if row.get("mae_mean") is not None
                and baseline_mae is not None
                and math.isfinite(baseline_mae)
                else None
            )
        per_horizon_rows.append(row)
    return {"aggregates": aggregates, "per_horizon": per_horizon_rows}


def build_model_comparison(
    site_id: str,
    runs: list[tuple[str, dict[str, Any]]],
    baseline_report: dict[str, Any],
    *,
    baseline_run: tuple[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the multi-seed comparison payload from loaded run metrics."""
    if not runs:
        raise ComparisonError("no runs selected for comparison")
    identity = _validate_compatible(runs)
    horizons = identity["horizons_h"]
    if not horizons:
        raise ComparisonError("selected runs have no horizons_h metadata")

    grouped: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for run_id, metrics in runs:
        label = str(metrics.get("experiment_name") or metrics.get("model") or "model")
        grouped[label].append((run_id, metrics))

    if baseline_run is None:
        selected_lightgbm = [
            (run_id, metrics) for run_id, metrics in runs if metrics.get("model") == "lightgbm"
        ]
        if selected_lightgbm:
            baseline_run = sorted(selected_lightgbm, key=lambda item: item[0])[0]

    targets: list[str] = []
    for _, metrics in runs:
        for target in metrics.get("target_metrics", {}):
            if target not in targets:
                targets.append(target)
    if not targets:
        raise ComparisonError("selected runs contain no target_metrics")

    report: dict[str, Any] = {
        "site_id": site_id,
        "compatibility": identity,
        "required_seeds": 3,
        "baseline_run": None,
        "targets": {},
    }

    if baseline_run is not None:
        baseline_id, baseline_metrics = baseline_run
        if _split_identity(baseline_metrics) != identity:
            raise ComparisonError(
                f"baseline run {baseline_id!r} does not share the same split/horizons/source"
            )
        baseline_label = str(
            baseline_metrics.get("experiment_name") or baseline_metrics.get("model") or "baseline"
        )
        report["baseline_run"] = {
            "run_id": baseline_id,
            "label": baseline_label,
            "model": baseline_metrics.get("model"),
            "seed": baseline_metrics.get("seed"),
        }

    for target in targets:
        baseline_splits: dict[str, Any] = {}
        baseline_extracted: dict[str, dict[int, dict[str, float]]] = {}
        if baseline_run is not None:
            baseline_id, baseline_metrics = baseline_run
            for split_name in ("val", "test"):
                raw = _extract_seed_horizons(baseline_metrics, target, split_name, baseline_report)
                if raw is None:
                    continue
                baseline_extracted[split_name] = raw
                baseline_splits[split_name] = _summarize_group(
                    [{"run_id": baseline_id, "horizons": raw}], horizons
                )

        groups_payload: dict[str, Any] = {}
        for label in sorted(grouped):
            entries_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
            run_ids: list[str] = []
            seeds: list[Any] = []
            model_name = None
            for run_id, metrics in grouped[label]:
                if target not in metrics.get("target_metrics", {}):
                    continue
                run_ids.append(run_id)
                seeds.append(metrics.get("seed"))
                model_name = metrics.get("model")
                for split_name in ("val", "test"):
                    raw = _extract_seed_horizons(metrics, target, split_name, baseline_report)
                    if raw is not None:
                        entries_by_split[split_name].append({"run_id": run_id, "horizons": raw})
            if not run_ids:
                continue
            n_seeds = len(set(run_ids))
            warnings: list[str] = []
            if n_seeds < int(report["required_seeds"]):
                warnings.append(f"only {n_seeds} run(s)/seed(s); EVALUATION.md §7 requires >= 3")
            splits_payload: dict[str, Any] = {}
            for split_name in ("val", "test"):
                entries = entries_by_split.get(split_name)
                if not entries:
                    continue
                splits_payload[split_name] = _summarize_group(
                    entries, horizons, baseline_extracted.get(split_name)
                )
            groups_payload[label] = {
                "model": model_name,
                "n_seeds": n_seeds,
                "seeds": seeds,
                "run_ids": run_ids,
                "warnings": warnings,
                "splits": splits_payload,
            }

        target_block: dict[str, Any] = {"groups": groups_payload}
        if baseline_splits:
            baseline_id, _ = baseline_run  # type: ignore[misc]
            target_block["baseline"] = {
                "run_id": baseline_id,
                "label": report["baseline_run"]["label"],
                "splits": baseline_splits,
            }
        report["targets"][target] = target_block
    return report


def _fmt(mean: float | None, std: float | None, digits: int = 3) -> str:
    if mean is None:
        return "—"
    if std is None:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def render_markdown(payload: dict[str, Any]) -> str:
    """Render the comparison payload as a compact Markdown report."""
    identity = payload["compatibility"]
    lines = [
        f"# Multi-model comparison — {payload['site_id']}",
        "",
        f"Source: `{identity.get('source')}` · horizons: {identity.get('horizons_h')} · "
        f"splits: `{json.dumps(identity.get('splits'), sort_keys=True)}`",
        "",
        "Groups pool runs with the same `experiment_name`/`model` across seeds. "
        "Values are mean ± sample std across seeds; skill = 1 − MAE_model/MAE_baseline "
        f"(positive is better); acceptance subset is h >= {HORIZON_START} h on **test**.",
        "",
    ]
    baseline = payload.get("baseline_run")
    if baseline:
        lines.append(
            f"Baseline: `{baseline['label']}` run `{baseline['run_id']}` "
            f"(model `{baseline['model']}`, seed {baseline['seed']})."
        )
    else:
        lines.append("Baseline: none found (no LightGBM run available).")
    lines.append("")
    for target, target_block in payload["targets"].items():
        lines.append(f"## `{target}`")
        groups = target_block["groups"]
        warnings = sorted(
            {
                f"{label}: {warning}"
                for label, group in groups.items()
                for warning in group.get("warnings", [])
            }
        )
        for warning in warnings:
            lines.append(f"- warning: {warning}")
        for split_name in ("val", "test"):
            if not any(split_name in group["splits"] for group in groups.values()):
                continue
            lines.extend(
                [
                    "",
                    f"### {split_name}",
                    "",
                    "| model | seeds | MAE all h | MAE h≥3 | RMSE all h | bias all h | "
                    "skill vs persistence h≥3 | Δ MAE vs baseline h≥3 |",
                    "|---|---|---|---|---|---|---|---|",
                ]
            )
            for label in sorted(groups):
                group = groups[label]
                split_block = group["splits"].get(split_name)
                if not split_block:
                    continue
                agg_all = split_block["aggregates"]["all_h"]
                agg3 = split_block["aggregates"]["h_ge_3"]
                delta = agg3.get("delta_vs_baseline_mae")
                delta_text = "—" if delta is None else f"{delta:+.3f}"
                skill = agg3["skill_vs_persistence"]
                lines.append(
                    f"| {label} | {group['n_seeds']} | "
                    f"{_fmt(agg_all['mae']['mean'], agg_all['mae']['std'])} | "
                    f"{_fmt(agg3['mae']['mean'], agg3['mae']['std'])} | "
                    f"{_fmt(agg_all['rmse']['mean'], agg_all['rmse']['std'])} | "
                    f"{_fmt(agg_all['bias']['mean'], agg_all['bias']['std'])} | "
                    f"{_fmt(skill['mean'], skill['std'])} | "
                    f"{delta_text} |"
                )
            if split_name == "test":
                labels = [label for label in sorted(groups) if groups[label]["splits"].get("test")]
                if labels:
                    lines.extend(["", "Per-horizon MAE (test):", ""])
                    lines.append("| h | " + " | ".join(labels) + " |")
                    lines.append("|---|" + "---|" * len(labels))
                    horizon_rows = groups[labels[0]]["splits"]["test"]["per_horizon"]
                    for index, horizon_row in enumerate(horizon_rows):
                        cells = [str(horizon_row["horizon_h"])]
                        for label in labels:
                            row = groups[label]["splits"]["test"]["per_horizon"][index]
                            cells.append(_fmt(row.get("mae_mean"), row.get("mae_std"), 2))
                        lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    lines.append("Full per-horizon metrics are in `model_comparison.json`.")
    return "\n".join(lines)


def _find_baseline_run_from_disk(
    base: Path,
    site_id: str,
    identity: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]] | None:
    """Earliest LightGBM run on disk matching the selected split policy."""
    candidates: list[tuple[str, dict[str, Any]]] = []
    for run_id in _discover_run_ids(base, site_id):
        metrics = _load_json(_site_runs_dir(base, site_id) / run_id / "metrics.json")
        if metrics.get("model") != "lightgbm":
            continue
        if identity is not None and _split_identity(metrics) != identity:
            continue
        candidates.append((run_id, metrics))
    if not candidates:
        return None
    return sorted(candidates, key=lambda item: item[0])[0]


def compare_models(
    site_id: str,
    *,
    run_ids: list[str] | None = None,
    days: int | None = None,
    baseline_run: str | None = None,
    root: Path | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Read runs, build the multi-seed comparison and write JSON + Markdown.

    ``days`` selects every run whose maximum horizon is ``days * 24`` hours on
    the newest data snapshot, so mixed 1-24 h/1-168 h sites and runs trained
    before a data refresh do not need manual run-id selection.
    """
    if days is not None:
        if run_ids is not None:
            raise ComparisonError("--days cannot be combined with --run/--runs")
        if int(days) < 1:
            raise ComparisonError(f"--days must be >= 1, got {days}")
    base = Path(root) if root is not None else project_root()
    runs = _load_runs(base, site_id, run_ids)
    if days is not None:
        runs = _select_days_runs(runs, int(days))
    baseline_path = _site_runs_dir(base, site_id) / "baselines" / "metrics.json"
    if not baseline_path.is_file():
        raise ComparisonError(
            f"{baseline_path} not found; run `python -m cloudcast evaluate --site {site_id}` first"
        )
    baseline_report = _load_json(baseline_path)
    identity = _validate_compatible(runs)
    if not baseline_report_matches(
        baseline_report, identity.get("horizons_h"), identity.get("purge_gap_h")
    ):
        # The shared baseline report was built for another horizon policy
        # (e.g. 1-24 h); compute matching baselines in memory for this report.
        baseline_report = evaluate_site(
            site_id,
            base,
            horizons_h=identity.get("horizons_h"),
            purge_gap_h=identity.get("purge_gap_h"),
        )

    baseline_tuple: tuple[str, dict[str, Any]] | None = None
    if baseline_run is not None:
        path = _site_runs_dir(base, site_id) / baseline_run / "metrics.json"
        if not path.is_file():
            raise ComparisonError(f"baseline run {baseline_run!r} not found: {path}")
        baseline_tuple = (baseline_run, _load_json(path))
    else:
        selected = [
            (rid, m)
            for rid, m in runs
            if m.get("model") == "lightgbm" and _split_identity(m) == identity
        ]
        if selected:
            baseline_tuple = sorted(selected, key=lambda item: item[0])[0]
        else:
            baseline_tuple = _find_baseline_run_from_disk(base, site_id, identity=identity)
    payload = build_model_comparison(
        site_id,
        runs,
        baseline_report,
        baseline_run=baseline_tuple,
    )
    destination = Path(out_dir) if out_dir is not None else _site_runs_dir(base, site_id)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / REPORT_JSON).write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (destination / REPORT_MD).write_text(
        render_markdown(payload) + "\n", encoding="utf-8", newline="\n"
    )
    return payload
