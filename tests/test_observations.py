"""Observation validation against station/satellite cloud observations (T7.3)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cloudcast.probabilistic import TASK_CLASSIFICATION, TASK_QUANTILE
from cloudcast.utils.config import ConfigError, load_observations
from cloudcast.utils.metrics import CLASS_LABELS
from cloudcast.validate_observations import (
    ObservationValidationError,
    build_observation_validation_report,
    haversine_distance_km,
    join_observations,
    load_observation_table,
    render_observation_markdown,
    validate_observations,
)
from tests.helpers import write_yaml


def _write_observations_config(repo: Path, **source_overrides) -> None:
    station = {
        "path": "data/{site_id}/raw/observations/station_cloud.csv",
        "time_column": "time_utc",
        "cloud_column": "cloud_cover",
        "cloud_unit": "percent",
        "latitude_column": None,
        "longitude_column": None,
        "max_distance_km": None,
        "time_tolerance_minutes": 0,
    }
    station.update(source_overrides)
    write_yaml(
        repo / "configs" / "observations.yaml",
        {
            "default_source": "station",
            "sources": {
                "station": station,
                "satellite": {
                    "path": "data/{site_id}/raw/observations/satellite_cloud.parquet",
                    "time_column": "time_utc",
                    "cloud_column": "cloud_cover",
                    "cloud_unit": "percent",
                    "time_tolerance_minutes": 0,
                },
            },
        },
    )


def _write_station_csv(repo: Path, frame: pd.DataFrame) -> Path:
    path = repo / "data" / "test_site" / "raw" / "observations" / "station_cloud.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def test_observation_loader_percent_clipping_duplicates_and_fraction(repo: Path) -> None:
    _write_observations_config(repo)
    csv = _write_station_csv(
        repo,
        pd.DataFrame(
            {
                "time_utc": [
                    "2024-01-01T00:00:00Z",
                    "2024-01-01T00:00:00Z",
                    "2024-01-01T01:00:00Z",
                    "2024-01-01T02:00:00Z",
                    "not-a-time",
                    "2024-01-01T03:00:00Z",
                ],
                "cloud_cover": [50.0, 60.0, 120.0, -10.0, 40.0, np.nan],
            }
        ),
    )
    frame, report = load_observation_table("test_site", "station", repo)
    assert csv.is_file()
    assert list(frame.columns) == ["time_utc", "cloud_cover"]
    assert frame["time_utc"].is_monotonic_increasing
    assert frame["time_utc"].is_unique
    assert report["rows_raw"] == 6
    assert report["rows_valid"] == 4
    assert report["clipped_count"] == 2
    assert report["duplicate_timestamp_rows_averaged"] == 1
    assert report["rows"] == 3
    assert frame["cloud_cover"].tolist() == pytest.approx([55.0, 100.0, 0.0])
    assert report["distance_filter"] == {"enabled": False, "max_distance_km": None}
    assert report["start_utc"].startswith("2024-01-01T00:00:00")
    assert report["end_utc"].startswith("2024-01-01T02:00:00")

    _write_observations_config(
        repo, cloud_unit="fraction", path="data/{site_id}/raw/obs_fraction.csv"
    )
    fraction_path = repo / "data" / "test_site" / "raw" / "obs_fraction.csv"
    fraction_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"time_utc": ["2024-01-01T00:00:00Z"], "cloud_cover": [0.25]}).to_csv(
        fraction_path, index=False
    )
    fraction, fraction_report = load_observation_table("test_site", "station", repo)
    assert fraction_report["fraction_converted"] is True
    assert fraction["cloud_cover"].iloc[0] == pytest.approx(25.0)


def test_haversine_and_distance_filter(repo: Path) -> None:
    assert haversine_distance_km(12.34, 56.78, 12.34, 56.78) == pytest.approx(0.0)
    one_degree = haversine_distance_km(0.0, 0.0, 1.0, 0.0)
    assert 110.0 < one_degree < 112.0
    many = haversine_distance_km(np.array([0.0, 0.0]), np.array([0.0, 0.0]), [0.0, 1.0], [0.0, 0.0])
    assert isinstance(many, np.ndarray)
    assert many.tolist() == pytest.approx([0.0, one_degree])

    _write_observations_config(
        repo,
        latitude_column="latitude",
        longitude_column="longitude",
        max_distance_km=50.0,
    )
    _write_station_csv(
        repo,
        pd.DataFrame(
            {
                "time_utc": [
                    "2024-01-01T00:00:00Z",
                    "2024-01-01T01:00:00Z",
                    "2024-01-01T02:00:00Z",
                    "2024-01-01T03:00:00Z",
                ],
                "cloud_cover": [10.0, 20.0, 30.0, 40.0],
                # Site is at (12.34, 56.78). First two rows are ~11 km and ~22 km
                # away, third is ~550 km away, fourth has missing coordinates.
                "latitude": [12.44, 12.54, 17.34, None],
                "longitude": [56.78, 56.78, 56.78, 56.78],
            }
        ),
    )
    frame, report = load_observation_table("test_site", "station", repo)
    assert frame["cloud_cover"].tolist() == pytest.approx([10.0, 20.0])
    assert report["rows_missing_coordinates"] == 1
    distance = report["distance_filter"]
    assert distance["enabled"] is True
    assert distance["max_distance_km"] == pytest.approx(50.0)
    assert distance["rows_before"] == 3
    assert distance["rows_after"] == 2
    assert distance["max_distance_km_observed"] > 500.0

    _write_observations_config(repo, max_distance_km=50.0)
    with pytest.raises(ObservationValidationError, match="latitude_column"):
        load_observation_table("test_site", "station", repo)


def test_join_observations_exact_and_tolerance() -> None:
    times = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")
    predictions = pd.DataFrame(
        {
            "target_time": times,
            "horizon_h": [1, 1, 1],
            "y_true": [40.0, 50.0, 60.0],
            "y_pred": [45.0, 55.0, 65.0],
            "split": ["test"] * 3,
            "target": ["cloud_cover"] * 3,
        }
    )
    observations = pd.DataFrame(
        {
            "time_utc": [
                times[0],
                times[1] + pd.Timedelta(minutes=20),
                times[2],
            ],
            "cloud_cover": [50.0, 60.0, 70.0],
        }
    )
    exact = join_observations(predictions, observations)
    assert len(exact) == 2
    assert exact["y_obs"].tolist() == [50.0, 70.0]
    assert exact["time_diff_minutes"].tolist() == [0.0, 0.0]

    tolerant = join_observations(predictions, observations, tolerance_minutes=30)
    assert len(tolerant) == 3
    assert tolerant["y_obs"].tolist() == [50.0, 60.0, 70.0]
    assert tolerant["time_diff_minutes"].tolist() == [0.0, 20.0, 0.0]
    assert tolerant["observation_time"].is_monotonic_increasing

    tight = join_observations(predictions, observations, tolerance_minutes=10)
    assert len(tight) == 2
    with pytest.raises(ObservationValidationError, match="time_tolerance_minutes"):
        join_observations(predictions, observations, tolerance_minutes=-1)
    duplicate_obs = pd.concat([observations, observations.iloc[:1]], ignore_index=True)
    with pytest.raises(ObservationValidationError, match="unique timestamps"):
        join_observations(predictions, duplicate_obs)


def _validation_predictions() -> pd.DataFrame:
    base = pd.Timestamp("2024-01-01T00:00:00Z")
    return pd.DataFrame(
        {
            "issue_time": [base, base + pd.Timedelta(hours=1), base + pd.Timedelta(hours=2)],
            "target_time": [
                base + pd.Timedelta(hours=1),
                base + pd.Timedelta(hours=2),
                base + pd.Timedelta(hours=2),
            ],
            "horizon_h": [1, 1, 2],
            "y_true": [50.0, 80.0, 70.0],
            "y_pred": [55.0, 65.0, 68.0],
            "split": ["val", "val", "test"],
            "target": ["cloud_cover"] * 3,
        }
    )


def _validation_observations() -> pd.DataFrame:
    base = pd.Timestamp("2024-01-01T00:00:00Z")
    return pd.DataFrame(
        {
            "time_utc": [base + pd.Timedelta(hours=1), base + pd.Timedelta(hours=2)],
            "cloud_cover": [60.0, 60.0],
        }
    )


def test_build_observation_report_compares_model_and_reanalysis() -> None:
    report = build_observation_validation_report(
        "test_site",
        "run_1",
        _validation_predictions(),
        _validation_observations(),
        source_name="station",
        observation_report={"path": "station_cloud.csv", "rows_raw": 2, "rows": 2},
    )
    assert report["site_id"] == "test_site"
    assert report["run_id"] == "run_1"
    assert report["source"] == "station"
    assert report["task"] == "regression"
    assert report["matched_rows"] == 3
    val = report["splits"]["val"]
    assert val["matched_rows"] == 2
    assert val["model"]["mae"] == pytest.approx(5.0)
    assert val["reanalysis"]["mae"] == pytest.approx(15.0)
    assert val["skill_vs_reanalysis"] == pytest.approx(1.0 - 5.0 / 15.0)
    assert val["model"]["n"] == 2
    horizon_block = val["per_horizon"][0]
    assert horizon_block["horizon_h"] == 1
    assert horizon_block["model"]["mae"] == pytest.approx(5.0)
    assert horizon_block["model"]["rmse"] == pytest.approx(5.0)
    assert horizon_block["model"]["bias"] == pytest.approx(0.0)
    assert horizon_block["model"]["n"] == 2
    assert horizon_block["reanalysis"]["mae"] == pytest.approx(15.0)
    assert horizon_block["reanalysis"]["rmse"] == pytest.approx(np.sqrt(250.0))
    assert horizon_block["reanalysis"]["bias"] == pytest.approx(5.0)
    assert horizon_block["reanalysis"]["n"] == 2
    assert horizon_block["skill_vs_reanalysis"] == pytest.approx(1.0 - 5.0 / 15.0)
    assert report["splits"]["test"]["matched_rows"] == 1
    assert "probabilistic" not in val

    markdown = render_observation_markdown(report)
    assert "Observation validation" in markdown
    assert "Model vs observations" in markdown
    assert "Reanalysis vs observations" in markdown
    assert "| 1 |" in markdown
    with pytest.raises(ObservationValidationError, match="share no target timestamps"):
        build_observation_validation_report(
            "test_site",
            "run_1",
            _validation_predictions(),
            pd.DataFrame(
                {
                    "time_utc": [pd.Timestamp("2025-01-01", tz="UTC")],
                    "cloud_cover": [50.0],
                }
            ),
            source_name="station",
            observation_report={"path": "x", "rows_raw": 1, "rows": 1},
        )


def test_probabilistic_observation_validation_quantile_and_classification() -> None:
    predictions = _validation_predictions()
    frame = predictions.copy()
    frame["y_q10"] = [45.0, 55.0, 60.0]
    frame["y_q50"] = frame["y_pred"]
    frame["y_q90"] = [65.0, 75.0, 76.0]
    report = build_observation_validation_report(
        "test_site",
        "run_quantile",
        frame,
        _validation_observations(),
        source_name="station",
        observation_report={"path": "x", "rows_raw": 2, "rows": 2},
        task=TASK_QUANTILE,
        quantiles=(0.1, 0.5, 0.9),
    )
    block = report["splits"]["val"]["probabilistic"]
    assert block["levels"] == [0.1, 0.5, 0.9]
    assert block["n"] == 2
    assert block["crps"] is not None
    markdown = render_observation_markdown(report)
    assert "Probabilistic `cloud_cover` (val)" in markdown
    assert "CRPS" in markdown

    class_frame = predictions.copy()
    probabilities = {
        "clear": [0.1, 0.1, 0.1],
        "partly": [0.2, 0.2, 0.2],
        "mostly": [0.3, 0.3, 0.3],
        "overcast": [0.4, 0.4, 0.4],
    }
    for label in CLASS_LABELS:
        class_frame[f"y_prob_{label}"] = probabilities[label]
    class_frame["y_class_pred"] = "overcast"
    class_report = build_observation_validation_report(
        "test_site",
        "run_class",
        class_frame,
        _validation_observations(),
        source_name="station",
        observation_report={"path": "x", "rows_raw": 2, "rows": 2},
        task=TASK_CLASSIFICATION,
    )
    class_block = class_report["splits"]["val"]["probabilistic"]
    assert class_block["accuracy"] == pytest.approx(0.0)
    assert "Classification `cloud_cover` (val)" in render_observation_markdown(class_report)


def _write_run(
    repo: Path,
    run_id: str,
    predictions: pd.DataFrame,
    *,
    metrics: dict | None = None,
) -> Path:
    run_dir = repo / "experiments" / "test_site" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(run_dir / "predictions.parquet", index=False)
    if metrics is not None:
        (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return run_dir


def test_validate_observations_writes_json_and_markdown(repo: Path) -> None:
    _write_observations_config(repo)
    observations = pd.DataFrame(
        {
            "time_utc": [
                "2024-01-01T01:00:00Z",
                "2024-01-01T02:00:00Z",
            ],
            "cloud_cover": [60.0, 60.0],
            "latitude": [12.35, 12.35],
            "longitude": [56.79, 56.79],
        }
    )
    _write_station_csv(repo, observations)
    _write_observations_config(
        repo,
        latitude_column="latitude",
        longitude_column="longitude",
        max_distance_km=50.0,
    )
    run_dir = _write_run(
        repo,
        "run_1",
        _validation_predictions(),
        metrics={"task": "regression"},
    )
    report = validate_observations("test_site", "run_1", repo)
    json_path = run_dir / "observation_validation_station.json"
    md_path = run_dir / "observation_validation_station.md"
    assert json_path.is_file() and md_path.is_file()
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["matched_rows"] == 3
    assert loaded["source"] == "station"
    assert loaded["splits"]["val"]["model"]["mae"] == pytest.approx(5.0)
    assert loaded["observations"]["distance_filter"]["enabled"] is True
    assert report["matched_rows"] == 3
    text = md_path.read_text(encoding="utf-8")
    assert "Distance filter: <= 50.0 km" in text
    assert "Observation validation" in text

    # Quantile metadata can come from prediction columns when metrics do not
    # declare it, and an explicit --source override selects another source.
    quantile_predictions = _validation_predictions()
    quantile_predictions["y_q10"] = [45.0, 55.0, 60.0]
    quantile_predictions["y_q50"] = quantile_predictions["y_pred"]
    quantile_predictions["y_q90"] = [65.0, 75.0, 76.0]
    _write_run(repo, "run_q", quantile_predictions)
    satellite_path = (
        repo / "data" / "test_site" / "raw" / "observations" / "satellite_cloud.parquet"
    )
    pd.DataFrame(
        {
            "time_utc": observations["time_utc"],
            "cloud_cover": [60.0, 60.0],
        }
    ).to_parquet(satellite_path, index=False)
    quantile_report = validate_observations("test_site", "run_q", repo, source="satellite")
    assert quantile_report["task"] == TASK_QUANTILE
    assert quantile_report["quantiles"] == [0.1, 0.5, 0.9]
    assert quantile_report["splits"]["val"]["probabilistic"]["levels"] == [0.1, 0.5, 0.9]
    assert (run_dir.parent / "run_q" / "observation_validation_satellite.json").is_file()


def test_validate_observations_errors(repo: Path) -> None:
    _write_observations_config(repo)
    with pytest.raises(ObservationValidationError, match="run directory not found"):
        validate_observations("test_site", "missing", repo)
    run_dir = repo / "experiments" / "test_site" / "run_1"
    run_dir.mkdir(parents=True)
    with pytest.raises(ObservationValidationError, match="predictions.parquet not found"):
        validate_observations("test_site", "run_1", repo)
    predictions = _validation_predictions()
    predictions.to_parquet(run_dir / "predictions.parquet", index=False)
    with pytest.raises(ObservationValidationError, match="observation file not found"):
        validate_observations("test_site", "run_1", repo)
    _write_station_csv(repo, pd.DataFrame({"time_utc": ["2024-01-01"], "cloud_cover": [50.0]}))
    with pytest.raises(ObservationValidationError, match="no prediction rows for target"):
        validate_observations("test_site", "run_1", repo, target="cloud_cover_low")
    with pytest.raises(ObservationValidationError, match="unknown observation source"):
        validate_observations("test_site", "run_1", repo, source="bogus")

    bad_csv = repo / "data" / "test_site" / "raw" / "observations" / "station_cloud.csv"
    bad_csv.write_text("when,cloud\n2024-01-01,50\n", encoding="utf-8")
    with pytest.raises(ObservationValidationError, match="missing required column"):
        validate_observations("test_site", "run_1", repo)

    bad_csv.write_text("time_utc,cloud_cover\n,50\n", encoding="utf-8")
    with pytest.raises(ObservationValidationError, match="no finite observation rows"):
        validate_observations("test_site", "run_1", repo)

    bad_csv.write_text("time_utc,cloud_cover\n2025-01-01T00:00:00Z,50\n", encoding="utf-8")
    with pytest.raises(ObservationValidationError, match="share no target timestamps"):
        validate_observations("test_site", "run_1", repo)

    unsupported = bad_csv.with_suffix(".xyz")
    unsupported.write_text("x", encoding="utf-8")
    _write_observations_config(repo, path="data/{site_id}/raw/observations/station_cloud.xyz")
    with pytest.raises(ObservationValidationError, match="unsupported observation file type"):
        load_observation_table("test_site", "station", repo)

    _write_observations_config(repo, cloud_unit="ratio")
    with pytest.raises(ConfigError, match="cloud_unit"):
        load_observations(repo)

    write_yaml(
        repo / "configs" / "observations.yaml",
        {
            "default_source": None,
            "sources": {
                "station": {
                    "path": "data/{site_id}/raw/observations/station_cloud.csv",
                    "time_column": "time_utc",
                    "cloud_column": "cloud_cover",
                }
            },
        },
    )
    with pytest.raises(ObservationValidationError, match="default_source is not set"):
        validate_observations("test_site", "run_1", repo)
