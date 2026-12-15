"""Compare a trained run against the baselines (TASKS.md T4.7).

Reads ``experiments/<site_id>/<run_id>/metrics.json`` and the baseline report,
joins them by target and horizon and writes ``comparison.json`` + a Markdown
table with skill scores vs persistence and climatology. The test split is the
honest hold-out; validation is included for inspection only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cloudcast.evaluate import evaluate_site, write_evaluate_report
from cloudcast.utils.config import project_root

BASELINE_NAMES = ("persistence", "climatology", "diurnal_persistence")
HORIZON_START = 3  # EVALUATION.md §9: beat baselines at every horizon >= 3 h


class ComparisonError(ValueError):
    """The run or baseline report is missing or malformed."""


def _per_horizon_map(rows: list[dict[str, Any]]) -> dict[int, float]:
    return {int(row["horizon_h"]): float(row["mae"]) for row in rows}


def build_comparison(
    model_metrics: dict[str, Any],
    baseline_report: dict[str, Any],
) -> dict[str, Any]:
    """Join model and baseline per-horizon MAE into one comparison payload."""
    horizons = [int(h) for h in model_metrics.get("horizons_h", ())]
    rows: list[dict[str, Any]] = []
    for target, block in model_metrics.get("target_metrics", {}).items():
        for split_name in ("val", "test"):
            if split_name not in block:
                continue
            model = _per_horizon_map(block[split_name]["per_horizon"])
            baselines = baseline_report.get(split_name, {}).get(target, {}).get("baselines", {})
            maps = {
                name: _per_horizon_map(baselines.get(name, {}).get("per_horizon", []))
                for name in BASELINE_NAMES
            }
            for horizon in horizons:
                if horizon not in model:
                    continue
                row: dict[str, Any] = {
                    "split": split_name,
                    "target": target,
                    "horizon_h": horizon,
                    "model_mae": model[horizon],
                }
                for name in BASELINE_NAMES:
                    value = maps[name].get(horizon, float("nan"))
                    row[f"{name}_mae"] = value
                    row[f"skill_vs_{name}"] = (
                        1.0 - model[horizon] / value if value and value == value else float("nan")
                    )
                rows.append(row)

    summary: dict[str, Any] = {}
    for target in model_metrics.get("target_metrics", {}):
        summary[target] = {}
        for split_name in ("val", "test"):
            subset = [
                row
                for row in rows
                if row["target"] == target
                and row["split"] == split_name
                and row["horizon_h"] >= HORIZON_START
            ]
            if not subset:
                continue
            mean_model = sum(row["model_mae"] for row in subset) / len(subset)
            block: dict[str, Any] = {"n_horizons": len(subset), "mean_model_mae": mean_model}
            for name in BASELINE_NAMES:
                values = [
                    row[f"{name}_mae"] for row in subset if row[f"{name}_mae"] == row[f"{name}_mae"]
                ]
                skills = [
                    row[f"skill_vs_{name}"]
                    for row in subset
                    if row[f"skill_vs_{name}"] == row[f"skill_vs_{name}"]
                ]
                block[f"mean_{name}_mae"] = sum(values) / len(values) if values else float("nan")
                block[f"mean_skill_vs_{name}"] = (
                    sum(skills) / len(skills) if skills else float("nan")
                )
                block[f"horizons_beating_{name}"] = sum(1 for value in skills if value > 0)
            summary[target][split_name] = block

    return {
        "site_id": model_metrics.get("site_id"),
        "run_id": model_metrics.get("run_id"),
        "model": model_metrics.get("model"),
        "horizon_start_for_acceptance": HORIZON_START,
        "rows": rows,
        "summary": summary,
    }


def _render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        f"# Comparison vs baselines — {payload['site_id']} — {payload['run_id']}",
        "",
        f"Model: `{payload['model']}`. Skill = 1 - MAE_model / MAE_baseline "
        "(positive is better). Acceptance: beat persistence and climatology at "
        f"every horizon >= {payload['horizon_start_for_acceptance']} h on **test**.",
        "",
    ]
    for target, splits in payload["summary"].items():
        lines.append(f"## `{target}`")
        for split_name, block in splits.items():
            lines.append(
                f"- **{split_name}** (h >= {HORIZON_START}): model MAE "
                f"{block['mean_model_mae']:.3f}; "
                + ", ".join(
                    f"{name} skill {block[f'mean_skill_vs_{name}']:+.3f} "
                    f"({block[f'horizons_beating_{name}']}/{block['n_horizons']} h)"
                    for name in BASELINE_NAMES
                )
            )
        lines.append("")
    lines.append("Per-horizon rows are in `comparison.json`.")
    return "\n".join(lines)


def compare_run(site_id: str, run_id: str, root: Path | None = None) -> dict[str, Any]:
    """Write ``comparison.json``/``comparison.md`` inside the run directory."""
    base = Path(root) if root is not None else project_root()
    run_dir = base / "experiments" / site_id / run_id
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.is_file():
        raise ComparisonError(f"{metrics_path} not found; run `python -m cloudcast train` first")
    model_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    baseline_path = base / "experiments" / site_id / "baselines" / "metrics.json"
    if not baseline_path.is_file():
        report = evaluate_site(site_id, base)
        write_evaluate_report(report, baseline_path.parent)
    baseline_report = json.loads(baseline_path.read_text(encoding="utf-8"))

    payload = build_comparison(model_metrics, baseline_report)
    (run_dir / "comparison.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (run_dir / "comparison.md").write_text(
        _render_markdown(payload), encoding="utf-8", newline="\n"
    )
    return payload
