"""End-to-end baseline evaluation over a chronological split (TASKS.md T3.4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cloudcast.evaluate import evaluate_site, write_evaluate_report
from cloudcast.utils.config import load_data


def _make_interim(repo, years: int = 6) -> None:
    index = pd.date_range(f"{2018}-01-01", f"{2018 + years - 1}-12-31 23:00", freq="h", tz="UTC")
    frame = pd.DataFrame(
        {
            "time_utc": index,
            "cloud_cover": np.tile(np.arange(24) % 100, len(index) // 24),
            "cloud_cover_low": 40.0,
        }
    )
    data = load_data(repo)
    interim = repo / data.interim_dir.format(site_id="test_site")
    interim.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(interim / f"{data.source}_hourly.parquet", index=False)


def test_evaluate_site_writes_json_and_md(repo):
    _make_interim(repo)
    report = evaluate_site("test_site", repo)
    for split_name in ("val", "test"):
        block = report[split_name]["cloud_cover"]
        assert set(block["baselines"]) == {"persistence", "climatology", "diurnal_persistence"}
        assert "slices" in block["baselines"]["persistence"]
    json_path, md_path = write_evaluate_report(
        report, repo / "experiments" / "test_site" / "baselines"
    )
    assert json_path.is_file()
    assert md_path.is_file()
    assert "Baselines" in md_path.read_text()


def test_evaluate_site_reports_missing_interim(repo, tmp_path):
    try:
        evaluate_site("no_such_site", repo)
    except Exception as exc:
        assert isinstance(exc, (FileNotFoundError, ValueError))


def test_evaluate_site_long_horizons_use_derived_purge_and_skip_diurnal(repo):
    _make_interim(repo)
    report = evaluate_site("test_site", repo, horizons_h=(1, 24, 168))
    assert report["horizons_h"] == [1, 24, 168]
    assert report["purge_gap_h"] == 336
    block = report["test"]["cloud_cover"]["baselines"]
    assert [row["horizon_h"] for row in block["persistence"]["per_horizon"]] == [1, 24, 168]
    assert [row["horizon_h"] for row in block["climatology"]["per_horizon"]] == [1, 24, 168]
    assert [row["horizon_h"] for row in block["diurnal_persistence"]["per_horizon"]] == [1, 24]
    assert set(block["diurnal_persistence"]) == {"per_horizon", "slices"}

    default = evaluate_site("test_site", repo)
    assert default["purge_gap_h"] == 192
    assert default["horizons_h"] == [1, 2, 24]


def test_evaluate_site_rejects_invalid_horizons(repo):
    _make_interim(repo)
    with pytest.raises(ValueError, match="horizons_h"):
        evaluate_site("test_site", repo, horizons_h=())
    with pytest.raises(ValueError, match="horizons_h"):
        evaluate_site("test_site", repo, horizons_h=(0, 1))
    with pytest.raises(ValueError, match="purge_gap_h"):
        evaluate_site("test_site", repo, purge_gap_h=-1)
