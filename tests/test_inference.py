"""Package-driven inference helpers, tabular forecasts and sequence stubs (Phase 8)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import cloudcast.inference as inference
from cloudcast.features.dataset import build_direct_dataset
from cloudcast.features.lags import build_issue_features
from cloudcast.features.windows import build_sequence_channels, build_target_features
from cloudcast.models.bundle_guard import sha256_file
from cloudcast.models.dependencies import MissingDependencyError
from cloudcast.models.linear import RidgeModel
from cloudcast.models.sequence_bundle import SequenceModelBundle
from cloudcast.models.tabular_bundle import TabularModelBundle
from cloudcast.packaging import (
    BUNDLE_FILE,
    CONFIG_FILE,
    METRICS_FILE,
    MODEL_CARD_FILE,
    export_run,
    promote_version,
    verify_package,
)
from cloudcast.utils.config import FEATURE_GROUPS, FeaturesConfig, load_site
from tests.helpers import VALID_SITE, synthetic_hourly_table, write_yaml

SITE_METADATA = {
    "site_id": VALID_SITE["site_id"],
    "latitude": VALID_SITE["latitude"],
    "longitude": VALID_SITE["longitude"],
    "timezone": VALID_SITE["timezone"],
}
ENABLED_GROUPS = {name: name in {"cloud_history", "calendar", "solar"} for name in FEATURE_GROUPS}


def _features(
    targets: tuple[str, ...] = ("cloud_cover",),
    horizons: tuple[int, ...] = (1, 3),
) -> FeaturesConfig:
    return FeaturesConfig(
        targets=targets,
        horizons_h=horizons,
        lags_h=(1, 2),
        rolling_windows_h=(2,),
        rolling_stats=("mean",),
        exogenous_lags_h=(),
        feature_groups=dict(ENABLED_GROUPS),
    )


def _config(
    targets: list[str] | None = None,
    horizons: list[int] | None = None,
    *,
    source: str = "era5",
) -> dict[str, Any]:
    chosen_targets = targets or ["cloud_cover"]
    chosen_horizons = horizons or [1, 3]
    return {
        "site": dict(VALID_SITE),
        "data": {"source": source, "interim_dir": "data/{site_id}/interim"},
        "features": {
            "targets": chosen_targets,
            "horizons_h": chosen_horizons,
            "lags_h": [1, 2],
            "rolling_windows_h": [2],
            "rolling_stats": ["mean"],
            "exogenous_lags_h": [],
            "feature_groups": dict(ENABLED_GROUPS),
        },
        "model": {"name": "ridge"},
        "targets": chosen_targets,
        "primary_targets": [chosen_targets[0]],
        "horizons_h": chosen_horizons,
        "feature_groups": dict(ENABLED_GROUPS),
    }


def _metrics(
    *,
    source: str = "era5",
    targets: tuple[str, ...] = ("cloud_cover",),
    horizons: tuple[int, ...] = (1, 3),
) -> dict[str, Any]:
    return {
        "model": "ridge",
        "run_id": "run_1",
        "source": source,
        "site_id": VALID_SITE["site_id"],
        "targets": list(targets),
        "primary_targets": [targets[0]],
        "horizons_h": list(horizons),
        "splits": {
            "train": "2020-01-01 00:00 .. 2020-12-20 23:00",
            "val": "2020-12-21 00:00 .. 2020-12-25 23:00",
            "test": "2020-12-26 00:00 .. 2020-12-31 23:00",
        },
        "target_metrics": {
            targets[0]: {
                "val": {"overall": {"mae": 9.0, "rmse": 11.0, "bias": 0.0, "n": 20}},
                "test": {"overall": {"mae": 10.0, "rmse": 12.0, "bias": 0.0, "n": 20}},
            }
        },
    }


def _write_interim(repo: Path, table: pd.DataFrame) -> None:
    path = repo / "data" / VALID_SITE["site_id"] / "interim" / "era5_hourly.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.reset_index().to_parquet(path, index=False)


def _write_package(
    repo: Path,
    version: str,
    *,
    kind: str,
    config: dict[str, Any],
    metrics: dict[str, Any],
    components: dict[str, Any] | None = None,
    library_versions: dict[str, str] | None = None,
    model: str | None = None,
) -> Path:
    directory = repo / "models" / VALID_SITE["site_id"] / version
    directory.mkdir(parents=True, exist_ok=True)
    write_yaml(directory / CONFIG_FILE, config)
    (directory / METRICS_FILE).write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (directory / MODEL_CARD_FILE).write_text("# model card\n", encoding="utf-8")
    hashes = {
        name: sha256_file(directory / name) for name in (CONFIG_FILE, METRICS_FILE, MODEL_CARD_FILE)
    }
    manifest = {
        "bundle_version": 1,
        "package_version": 1,
        "kind": kind,
        "version": version,
        "run_id": version,
        "site_id": VALID_SITE["site_id"],
        "site": dict(SITE_METADATA),
        "model": model or ("gru" if kind == "sequence" else "ridge"),
        "targets": metrics.get("targets"),
        "primary_targets": metrics.get("primary_targets"),
        "horizons_h": metrics.get("horizons_h"),
        "components": components or {},
        "library_versions": library_versions or {},
        "sha256": hashes,
    }
    (directory / BUNDLE_FILE).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return directory


def _tabular_run(
    repo: Path,
    run_id: str = "run_1",
    *,
    source: str = "era5",
    all_nan_tail: bool = True,
) -> tuple[pd.DataFrame, pd.Timestamp, dict[tuple[str, int], np.ndarray]]:
    table = synthetic_hourly_table(hours=24 * 12)
    issue_time = table.index[-1]
    full = table
    if all_nan_tail:
        trailing = pd.DataFrame(
            {column: [np.nan] for column in table.columns},
            index=pd.DatetimeIndex([issue_time + pd.Timedelta(hours=1)], name=table.index.name),
        )
        full = pd.concat([table, trailing])
    _write_interim(repo, full)

    site = load_site(VALID_SITE["site_id"], repo)
    targets = ("cloud_cover", "cloud_cover_low")
    features = _features(targets=targets)
    issue_features, _ = build_issue_features(full, features, site)
    dataset = build_direct_dataset(
        issue_features,
        full,
        features,
        site,
        (1, 3),
        issue_index=pd.DatetimeIndex([issue_time]),
        targets=list(targets),
        feature_groups=dict(ENABLED_GROUPS),
        drop_missing_labels=False,
    )
    feature_names = tuple(str(name) for name in dataset.feature_names)
    expected: dict[tuple[str, int], np.ndarray] = {}
    rng = np.random.default_rng(7)
    coef = tuple(float(value) for value in rng.uniform(-0.05, 0.05, len(feature_names)))
    model = RidgeModel(
        feature_names=feature_names,
        impute=(0.0,) * len(feature_names),
        mean=(0.0,) * len(feature_names),
        scale=(1.0,) * len(feature_names),
        coef=coef,
        intercept=45.0,
        alpha=1.0,
    )
    for target in targets:
        for horizon in (1, 3):
            bundle = TabularModelBundle(
                kind="ridge",
                target=target,
                feature_names=feature_names,
                horizons=(horizon,),
                site=dict(SITE_METADATA),
                metadata={"horizon_h": horizon, "source": source},
                model=model,
            )
            bundle.save(
                repo / "models" / VALID_SITE["site_id"] / run_id / target / f"h_{horizon:02d}"
            )
            subset = dataset.frame[dataset.frame["horizon_h"].astype(int) == horizon]
            assert len(subset) == 1
            X = subset[list(feature_names)].to_numpy(dtype=np.float32)
            expected[(target, horizon)] = np.asarray(model.predict(X), dtype=float)

    experiment = repo / "experiments" / VALID_SITE["site_id"] / run_id
    write_yaml(experiment / CONFIG_FILE, _config(list(targets), source=source))
    (experiment / METRICS_FILE).write_text(
        json.dumps(
            _metrics(source=source, targets=targets),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    export_run(VALID_SITE["site_id"], run_id, repo)
    return table, issue_time, expected


def test_select_issue_time_skips_trailing_all_nan_and_validates_explicit() -> None:
    index = pd.date_range("2020-01-01", periods=4, freq="h", tz="UTC")
    table = pd.DataFrame(
        {"a": [1.0, 2.0, np.nan, np.nan], "b": [np.nan, np.nan, np.nan, np.nan]},
        index=index,
    )
    assert inference.select_issue_time(table) == index[1]
    assert inference.select_issue_time(table, "2020-01-01T02:00:00Z") == index[2]
    assert inference.select_issue_time(table, "2020-01-01T03:00:00+01:00") == index[2]
    assert inference.select_issue_time(table, "2020-01-01T00:00:00") == index[0]

    with pytest.raises(inference.InferenceError, match="not found in interim table"):
        inference.select_issue_time(table, "2020-01-02T00:00:00Z")
    with pytest.raises(inference.InferenceError, match="invalid issue time"):
        inference.select_issue_time(table, "not-a-time")

    all_nan = pd.DataFrame({"a": [np.nan, np.nan]}, index=index[:2])
    with pytest.raises(inference.InferenceError, match="no valid"):
        inference.select_issue_time(all_nan)
    with pytest.raises(inference.InferenceError, match="interim table is empty"):
        inference.select_issue_time(table.iloc[:0])
    with pytest.raises(inference.InferenceError, match="no value columns"):
        inference.select_issue_time(pd.DataFrame(index=index[:2]))


def test_parse_issue_time_normalises_utc_and_rejects_invalid() -> None:
    assert inference.parse_issue_time("2020-01-01T00:00:00").isoformat() == (
        "2020-01-01T00:00:00+00:00"
    )
    assert (
        inference.parse_issue_time("2020-01-01T02:00:00+02:00").isoformat()
        == "2020-01-01T00:00:00+00:00"
    )
    with pytest.raises(inference.InferenceError, match="invalid issue time"):
        inference.parse_issue_time(pd.NaT)  # type: ignore[arg-type]


def test_feature_config_from_snapshot_merges_overrides_and_rejects_bad_config() -> None:
    features, groups = inference._feature_config_from_snapshot(
        _config(["cloud_cover", "cloud_cover_low"], [1, 3])
    )
    assert features.targets == ("cloud_cover", "cloud_cover_low")
    assert features.horizons_h == (1, 3)
    assert features.lags_h == (1, 2)
    assert features.rolling_stats == ("mean",)
    assert groups["calendar"] is True
    assert groups["climate"] is False

    overridden = _config()
    overridden["feature_groups"] = {"cloud_history": True, "calendar": False}
    overridden["model"] = {"feature_groups": {"solar": False, "cloud_history": False}}
    _, merged = inference._feature_config_from_snapshot(overridden)
    assert merged["cloud_history"] is False
    assert merged["solar"] is False
    assert merged["calendar"] is False

    older = _config()
    del older["features"]["feature_groups"]["climate"]
    _, older_groups = inference._feature_config_from_snapshot(older)
    assert older_groups["climate"] is False

    for mutate, message in (
        (lambda c: c.pop("features"), "missing the 'features' mapping"),
        (lambda c: c["features"].update(targets=[]), "missing target names"),
        (lambda c: c["features"].update(horizons_h=[]), "missing positive horizons_h"),
        (lambda c: c["features"].update(lags_h=[0]), "missing positive lags_h"),
        (lambda c: c["features"].update(rolling_windows_h=[0]), "rolling_windows_h"),
        (lambda c: c["features"].update(exogenous_lags_h=[0]), "exogenous_lags_h"),
        (lambda c: c["features"].update(rolling_stats="mean"), None),
        (lambda c: c["features"].update(rolling_stats={"mean": 1}), "rolling_stats"),
        (lambda c: c["features"].update(feature_groups={"bogus": True}), "unknown feature"),
        (lambda c: c.update(feature_groups={"bogus": True}), "unknown feature"),
        (lambda c: c["features"].update(lags_h="nope"), "must be a list of integers"),
    ):
        payload = _config()
        mutate(payload)
        if message is None:
            features, _ = inference._feature_config_from_snapshot(payload)
            assert features.rolling_stats == ("mean",)
        else:
            with pytest.raises(inference.InferenceError, match=message):
                inference._feature_config_from_snapshot(payload)


def test_run_prediction_tabular_reconstructs_features_and_writes_outputs(repo: Path) -> None:
    table, issue_time, expected = _tabular_run(repo)
    promote_version(VALID_SITE["site_id"], "run_1", repo)

    payload = inference.run_prediction(VALID_SITE["site_id"], root=repo)

    assert payload["version"] == "run_1"
    assert payload["issue_time"] == issue_time.isoformat()
    frame = payload["frame"]
    assert len(frame) == 4
    assert list(frame["target"]) == [
        "cloud_cover",
        "cloud_cover",
        "cloud_cover_low",
        "cloud_cover_low",
    ]
    assert list(frame["horizon_h"].astype(int)) == [1, 3, 1, 3]
    assert list(frame["target_role"]) == ["primary", "primary", "auxiliary", "auxiliary"]
    assert list(frame["is_primary"]) == [True, True, False, False]
    for _, row in frame.iterrows():
        target = str(row["target"])
        horizon = int(row["horizon_h"])
        assert row["y_pred"] == pytest.approx(float(expected[(target, horizon)][0]))
        target_time = pd.Timestamp(row["issue_time"]) + pd.Timedelta(hours=horizon)
        assert pd.Timestamp(row["target_time"]) == target_time
    assert list(frame.columns[: len(inference.BASE_COLUMNS)]) == list(inference.BASE_COLUMNS)
    metadata = payload["metadata"]
    assert metadata["backend"] == "native"
    assert metadata["bundles"] == 4
    assert metadata["kinds"] == ["ridge"]
    assert metadata["source"] == "era5"
    assert metadata["warnings"] == []

    out_dir = Path(payload["out_dir"])
    assert out_dir == repo / "forecasts" / VALID_SITE["site_id"] / "run_1"
    assert set(payload["files"]) == {"csv", "json", "markdown"}
    assert all(path.is_file() for path in payload["files"].values())
    csv_text = (out_dir / inference.FORECAST_CSV).read_text(encoding="utf-8")
    assert len(csv_text.strip().splitlines()) == 5
    assert "cloud_cover_low" in csv_text
    document = json.loads((out_dir / inference.FORECAST_JSON).read_text(encoding="utf-8"))
    assert document["forecast_version"] == inference.FORECAST_VERSION
    assert document["site_id"] == VALID_SITE["site_id"]
    assert document["version"] == "run_1"
    assert document["kind"] == "tabular"
    assert document["issue_time"] == issue_time.isoformat()
    assert document["n_rows"] == 4
    assert document["columns"] == list(frame.columns)
    assert len(document["rows"]) == 4
    assert document["rows"][0]["target_role"] == "primary"
    markdown = (out_dir / inference.FORECAST_MD).read_text(encoding="utf-8")
    assert "# Forecast" in markdown
    assert "cloud_cover_low" in markdown
    assert "| yes |" in markdown
    assert "| no |" in markdown


def test_run_prediction_supports_model_version_issue_time_and_out_dir(repo: Path, tmp_path) -> None:
    table, issue_time, _ = _tabular_run(repo, "run_1")
    earlier = issue_time - pd.Timedelta(hours=24)
    out_dir = tmp_path / "custom-out"
    payload = inference.run_prediction(
        VALID_SITE["site_id"],
        model="run_1",
        root=repo,
        issue_time=earlier.isoformat(),
        out_dir=out_dir,
    )
    assert payload["version"] == "run_1"
    assert payload["issue_time"] == earlier.isoformat()
    assert Path(payload["out_dir"]) == out_dir
    assert (out_dir / inference.FORECAST_CSV).is_file()
    assert len(payload["frame"]) == 4

    # Passing the bundle directory directly also resolves.
    bundle_path = repo / "models" / VALID_SITE["site_id"] / "run_1"
    by_path = inference.run_prediction(
        VALID_SITE["site_id"], model=str(bundle_path), root=repo, out_dir=tmp_path / "b2"
    )
    assert by_path["version"] == "run_1"
    with pytest.raises(inference.InferenceError, match="not found in interim table"):
        inference.run_prediction(
            VALID_SITE["site_id"],
            model="run_1",
            root=repo,
            issue_time="2030-01-01T00:00:00Z",
            out_dir=tmp_path / "bad",
        )


def test_run_prediction_rejects_missing_model_and_source_mismatch(repo: Path) -> None:
    with pytest.raises(Exception, match="run `train` first"):
        inference.run_prediction(VALID_SITE["site_id"], root=repo)

    _tabular_run(repo, "run_wrong_source", source="ifs")
    with pytest.raises(inference.InferenceError, match="trained on source 'ifs'"):
        inference.run_prediction(VALID_SITE["site_id"], model="run_wrong_source", root=repo)


def test_run_prediction_refresh_invokes_refresh_and_wraps_errors(repo: Path, monkeypatch) -> None:
    _tabular_run(repo)
    promote_version(VALID_SITE["site_id"], "run_1", repo)
    called: dict[str, Any] = {}

    def fake_refresh(site_id: str, root: Path | None = None) -> Path:
        called["refresh"] = (site_id, root)
        return repo / "data" / VALID_SITE["site_id"] / "interim" / "era5_hourly.parquet"

    monkeypatch.setattr(inference, "refresh_site_data", fake_refresh)
    payload = inference.run_prediction(
        VALID_SITE["site_id"], root=repo, refresh=True, out_dir=repo / "out_refresh"
    )
    assert called["refresh"] == (VALID_SITE["site_id"], repo)
    assert len(payload["frame"]) == 4

    def broken_refresh(site_id: str, root: Path | None = None) -> Path:
        raise RuntimeError("download unavailable")

    monkeypatch.setattr(inference, "refresh_site_data", broken_refresh)
    with pytest.raises(inference.InferenceError, match="data refresh failed.*download unavailable"):
        inference.run_prediction(
            VALID_SITE["site_id"], root=repo, refresh=True, out_dir=repo / "out_bad"
        )


def _patch_refresh(monkeypatch, table: pd.DataFrame) -> dict[str, Any]:
    calls: dict[str, Any] = {}
    plan = object()

    def fake_plan(site_id: str, root: Path, *, start_date=None, end_date=None):
        calls["plan"] = (site_id, root, start_date, end_date, plan)
        return plan

    def fake_download(download_plan):
        calls["download"] = download_plan

    def fake_build(raw_dir: Path, source: str):
        calls["build"] = (raw_dir, source)
        return table, {"source": source}

    def fake_write(frame: pd.DataFrame, report: dict[str, Any], interim_dir: Path) -> Path:
        calls["write"] = (len(frame), report, interim_dir)
        return interim_dir / "era5_hourly.parquet"

    monkeypatch.setattr(inference, "plan_download", fake_plan)
    monkeypatch.setattr(inference, "download_run", fake_download)
    monkeypatch.setattr(inference, "build_table", fake_build)
    monkeypatch.setattr(inference, "write_interim", fake_write)
    return calls


def test_refresh_site_data_rebuilds_interim_without_network(repo: Path, monkeypatch) -> None:
    table = synthetic_hourly_table(hours=24)
    calls = _patch_refresh(monkeypatch, table)
    result = inference.refresh_site_data(VALID_SITE["site_id"], repo, end_date=date(2026, 12, 1))
    assert calls["plan"] == (
        VALID_SITE["site_id"],
        repo,
        date(2026, 11, 18),
        date(2026, 12, 1),
        calls["plan"][4],
    )
    assert calls["download"] is calls["plan"][4]
    assert calls["build"] == (
        repo / "data" / VALID_SITE["site_id"] / "raw" / "api",
        "era5",
    )
    assert calls["write"][0] == len(table)
    assert calls["write"][2] == repo / "data" / VALID_SITE["site_id"] / "interim"
    assert result == repo / "data" / VALID_SITE["site_id"] / "interim" / "era5_hourly.parquet"


def test_refresh_site_data_fetches_tail_with_overlap_only(repo: Path, monkeypatch) -> None:
    table = synthetic_hourly_table(hours=24)
    raw_dir = repo / "data" / VALID_SITE["site_id"] / "raw" / "api"
    raw_dir.mkdir(parents=True)
    raw = pd.DataFrame(
        {
            "time_utc": ["2026-12-05T22:00:00Z", "2026-12-05T23:00:00Z"],
            "cloud_cover": [10.0, 20.0],
        }
    )
    raw.to_csv(raw_dir / "old_range_hourly_era5.csv", index=False)
    calls = _patch_refresh(monkeypatch, table)

    inference.refresh_site_data(VALID_SITE["site_id"], repo, end_date=date(2026, 12, 10))
    assert calls["plan"][2] == date(2026, 11, 28)
    assert calls["plan"][3] == date(2026, 12, 10)

    calls.clear()
    # No new tail: plan/download are skipped, interim is still rebuilt.
    inference.refresh_site_data(VALID_SITE["site_id"], repo, end_date=date(2026, 12, 5))
    assert "plan" not in calls
    assert "download" not in calls
    assert "write" in calls


def test_refresh_site_data_refreshes_climate_when_requested(repo: Path, monkeypatch) -> None:
    table = synthetic_hourly_table(hours=24)
    _patch_refresh(monkeypatch, table)
    (repo / "configs" / "climate.yaml").write_text("enabled: true\n", encoding="utf-8")
    calls: list[str] = []
    monkeypatch.setattr(
        inference,
        "download_climate",
        lambda site_id, root=None, **kwargs: calls.append(("download", site_id, kwargs)),
    )
    monkeypatch.setattr(
        inference,
        "clean_climate",
        lambda site_id, root=None: calls.append(("clean", site_id)),
    )

    inference.refresh_site_data(
        VALID_SITE["site_id"], repo, end_date=date(2026, 12, 1), refresh_climate=False
    )
    assert calls == []

    inference.refresh_site_data(
        VALID_SITE["site_id"], repo, end_date=date(2026, 12, 1), refresh_climate=True
    )
    assert calls == [
        ("download", VALID_SITE["site_id"], {"refresh": True}),
        ("clean", VALID_SITE["site_id"]),
    ]


def test_bundle_uses_climate_detection() -> None:
    assert inference._bundle_uses_climate({"climate_features": ["enso_oni"]})
    assert inference._bundle_uses_climate({"feature_groups": {"climate": True}})
    assert inference._bundle_uses_climate({"features": {"feature_groups": {"climate": True}}})
    assert inference._bundle_uses_climate({"model": {"feature_groups": {"climate": True}}})
    assert not inference._bundle_uses_climate({})
    assert not inference._bundle_uses_climate({"feature_groups": {"climate": False}})


def test_run_prediction_sequence_quantiles_multitask_stub(repo: Path, monkeypatch) -> None:
    table = synthetic_hourly_table(hours=24)
    _write_interim(repo, table)
    issue_time = table.index[-1]
    site = load_site(VALID_SITE["site_id"], repo)
    features = _features()
    window_h = 3
    window_index = pd.date_range(end=issue_time, periods=window_h, freq="h", tz="UTC")
    window_table = table.loc[window_index]
    channel_frame, _ = build_sequence_channels(
        window_table, features, site, feature_groups=dict(ENABLED_GROUPS)
    )
    target_index = pd.DatetimeIndex(
        [issue_time + pd.Timedelta(hours=horizon) for horizon in (1, 3)]
    )
    target_frame = build_target_features(
        target_index, features, site, feature_groups=dict(ENABLED_GROUPS)
    )
    expected_channels = tuple(str(name) for name in channel_frame.columns)
    expected_tf_features = tuple(str(name) for name in target_frame.columns)

    class _StubSequence:
        backend = "onnx"
        window_h = 3
        channel_names = expected_channels
        target_feature_names = expected_tf_features
        target_names = ("cloud_cover", "precipitation")
        horizons = (1, 3)
        quantile_levels = (0.1, 0.5, 0.9)
        target_ranges = {"cloud_cover": (0.0, 100.0), "precipitation": (0.0, 50.0)}

        def __init__(self) -> None:
            self.calls: list[tuple[np.ndarray, np.ndarray]] = []

        def predict(self, windows: Any, target_features: Any) -> np.ndarray:
            self.calls.append((np.asarray(windows), np.asarray(target_features)))
            output = np.zeros((1, 2, 2, 3), dtype=float)
            for target_pos in range(2):
                for horizon_pos in range(2):
                    offset = 5.0 * target_pos + horizon_pos
                    output[0, target_pos, horizon_pos] = [
                        20.0 + offset,
                        50.0 + offset,
                        80.0 + offset,
                    ]
            return output

    stub = _StubSequence()
    load_calls: dict[str, Any] = {}

    def fake_load(cls, path: Path, **kwargs: Any):
        load_calls["path"] = path
        load_calls["kwargs"] = kwargs
        return stub

    monkeypatch.setattr(SequenceModelBundle, "load", classmethod(fake_load))
    package = _write_package(
        repo,
        "seq_ver",
        kind="sequence",
        config=_config(["cloud_cover"]),
        metrics=_metrics(targets=("cloud_cover",)),
        components={
            "sequence": {
                "path": "sequence",
                "onnx_file": "sequence/model.onnx",
            }
        },
        library_versions={"numpy": "0.0-test"},
    )
    metadata = json.loads((package / BUNDLE_FILE).read_text(encoding="utf-8"))
    metadata["targets"] = ["cloud_cover", "precipitation"]
    metadata["primary_targets"] = ["cloud_cover"]
    (package / BUNDLE_FILE).write_text(json.dumps(metadata), encoding="utf-8")

    payload = inference.run_prediction(
        VALID_SITE["site_id"],
        model="seq_ver",
        root=repo,
        out_dir=repo / "seq_out",
    )
    assert load_calls["path"] == package / "sequence"
    assert load_calls["kwargs"] == {
        "expected_site_id": VALID_SITE["site_id"],
        "expected_latitude": VALID_SITE["latitude"],
        "expected_longitude": VALID_SITE["longitude"],
        "backend": "auto",
    }
    assert len(stub.calls) == 1
    windows, tf = stub.calls[0]
    assert windows.shape == (1, window_h, len(expected_channels))
    assert tf.shape == (1, 2, len(expected_tf_features))
    frame = payload["frame"]
    assert len(frame) == 4
    assert list(frame["target"]) == ["cloud_cover", "cloud_cover", "precipitation", "precipitation"]
    assert list(frame["target_role"]) == ["primary", "primary", "auxiliary", "auxiliary"]
    assert list(frame["is_primary"]) == [True, True, False, False]
    assert list(frame["horizon_h"].astype(int)) == [1, 3, 1, 3]
    assert list(frame["y_pred"]) == [
        pytest.approx(50.0),
        pytest.approx(51.0),
        pytest.approx(55.0),
        pytest.approx(56.0),
    ]
    for name, offset in (("y_q10", 20.0), ("y_q50", 50.0), ("y_q90", 80.0)):
        column = list(frame[name])
        assert column == [
            pytest.approx(offset),
            pytest.approx(offset + 1.0),
            pytest.approx(offset + 5.0),
            pytest.approx(offset + 6.0),
        ]
    assert list(frame.columns)[: len(inference.BASE_COLUMNS)] == list(inference.BASE_COLUMNS)
    assert payload["metadata"]["backend"] == "onnx"
    assert payload["metadata"]["window_h"] == 3
    assert payload["metadata"]["channels"] == len(expected_channels)
    assert payload["metadata"]["target_features"] == len(expected_tf_features)
    warnings = payload["warnings"]
    assert any("numpy 0.0-test" in warning for warning in warnings)
    markdown_text = (repo / "seq_out" / inference.FORECAST_MD).read_text(encoding="utf-8")
    assert any("numpy 0.0-test" in line for line in markdown_text.splitlines())


def test_sequence_inference_stub_errors(repo: Path, monkeypatch) -> None:
    table = synthetic_hourly_table(hours=10)
    _write_interim(repo, table)
    site = load_site(VALID_SITE["site_id"], repo)
    features = _features()
    issue_time = table.index[-1]
    window_h = 3
    window_index = pd.date_range(end=issue_time, periods=window_h, freq="h", tz="UTC")
    channel_frame, _ = build_sequence_channels(
        table.loc[window_index], features, site, feature_groups=dict(ENABLED_GROUPS)
    )
    expected_channels = tuple(str(name) for name in channel_frame.columns)
    target_frame = build_target_features(
        pd.DatetimeIndex([issue_time + pd.Timedelta(hours=h) for h in (1, 3)]),
        features,
        site,
        feature_groups=dict(ENABLED_GROUPS),
    )
    expected_tf_features = tuple(str(name) for name in target_frame.columns)

    class _Stub:
        backend = "onnx"
        target_names = ("cloud_cover",)
        horizons = (1, 3)
        quantile_levels = ()
        target_ranges = {"cloud_cover": (0.0, 100.0)}

        def __init__(self) -> None:
            self.window_h = window_h
            self.channel_names = expected_channels
            self.target_feature_names = expected_tf_features
            self.prediction: Any = np.zeros((1, 1, 2), dtype=float)

        def predict(self, windows: Any, target_features: Any) -> np.ndarray:
            return self.prediction

    stub = _Stub()
    monkeypatch.setattr(
        SequenceModelBundle,
        "load",
        classmethod(lambda cls, path, **kwargs: stub),
    )
    _write_package(
        repo,
        "seq_ver",
        kind="sequence",
        config=_config(["cloud_cover"]),
        metrics=_metrics(targets=("cloud_cover",)),
        components={"sequence": {"path": "sequence"}},
    )

    stub.channel_names = ("unexpected",)
    with pytest.raises(inference.InferenceError, match="sequence channel mismatch"):
        inference.run_prediction(
            VALID_SITE["site_id"], model="seq_ver", root=repo, out_dir=repo / "bad1"
        )
    stub.channel_names = expected_channels

    stub.target_feature_names = ("unexpected",)
    with pytest.raises(inference.InferenceError, match="sequence target-feature mismatch"):
        inference.run_prediction(
            VALID_SITE["site_id"], model="seq_ver", root=repo, out_dir=repo / "bad2"
        )
    stub.target_feature_names = expected_tf_features

    stub.prediction = np.zeros((1, 1, 3), dtype=float)
    with pytest.raises(inference.InferenceError, match="prediction shape"):
        inference.run_prediction(
            VALID_SITE["site_id"], model="seq_ver", root=repo, out_dir=repo / "bad3"
        )

    stub.window_h = 100
    with pytest.raises(inference.InferenceError, match="not enough contiguous hourly history"):
        inference.run_prediction(
            VALID_SITE["site_id"], model="seq_ver", root=repo, out_dir=repo / "bad4"
        )

    def missing_dependency(cls, path, **kwargs):
        raise MissingDependencyError("onnxruntime is required for ONNX inference")

    stub.window_h = window_h
    monkeypatch.setattr(SequenceModelBundle, "load", classmethod(missing_dependency))
    with pytest.raises(MissingDependencyError, match="onnxruntime"):
        inference.run_prediction(
            VALID_SITE["site_id"], model="seq_ver", root=repo, out_dir=repo / "bad5"
        )


def test_run_prediction_quantile_and_classifier_tabular_stubs(repo: Path, monkeypatch) -> None:
    table = synthetic_hourly_table(hours=24)
    _write_interim(repo, table)
    site = load_site(VALID_SITE["site_id"], repo)
    features = _features(targets=("cloud_cover",))
    issue_time = table.index[-1]
    issue_features, _ = build_issue_features(
        table, features, site, feature_groups=dict(ENABLED_GROUPS)
    )
    dataset = build_direct_dataset(
        issue_features,
        table,
        features,
        site,
        (1, 3),
        issue_index=pd.DatetimeIndex([issue_time]),
        targets=["cloud_cover"],
        feature_groups=dict(ENABLED_GROUPS),
        drop_missing_labels=False,
    )
    expected_features = tuple(str(name) for name in dataset.feature_names)

    class _QuantileStub:
        kind = "lightgbm_quantile"
        target = "cloud_cover"
        feature_names = expected_features
        horizons = (1,)
        quantiles = (0.1, 0.5, 0.9)
        class_labels = ()
        bias = 0.0

        def predict(self, X: Any) -> np.ndarray:
            assert isinstance(X, pd.DataFrame)
            assert tuple(X.columns) == expected_features
            return np.array([45.0])

        def predict_quantiles(self, X: Any) -> np.ndarray:
            return np.array([[20.0, 45.0, 80.0]])

    class _ClassifierStub:
        kind = "lightgbm_classifier"
        target = "cloud_cover"
        feature_names = expected_features
        horizons = (3,)
        quantiles = ()
        class_labels = ("clear", "partly", "mostly", "overcast")
        bias = 0.0

        def predict(self, X: Any) -> np.ndarray:
            return np.array([57.5])

        def predict_proba(self, X: Any) -> np.ndarray:
            return np.array([[0.1, 0.2, 0.6, 0.1]])

    def fake_load(path: Path, **kwargs: Any):
        if path.name == "h_01":
            return _QuantileStub()
        return _ClassifierStub()

    monkeypatch.setattr(TabularModelBundle, "load", staticmethod(fake_load))
    package = _write_package(
        repo,
        "prob_ver",
        kind="tabular",
        config=_config(["cloud_cover"], [1, 3]),
        metrics=_metrics(targets=("cloud_cover",)),
        components={
            "tabular": [
                {
                    "target": "cloud_cover",
                    "horizon_h": 1,
                    "path": "cloud_cover/h_01",
                    "kind": "lightgbm_quantile",
                },
                {
                    "target": "cloud_cover",
                    "horizon_h": 3,
                    "path": "cloud_cover/h_03",
                    "kind": "lightgbm_classifier",
                },
            ]
        },
    )
    assert verify_package(package)["kind"] == "tabular"
    payload = inference.run_prediction(
        VALID_SITE["site_id"],
        model="prob_ver",
        root=repo,
        out_dir=repo / "prob_out",
    )
    frame = payload["frame"]
    assert len(frame) == 2
    quantile_row = frame.iloc[0]
    assert quantile_row["y_pred"] == pytest.approx(45.0)
    assert quantile_row["y_q10"] == pytest.approx(20.0)
    assert quantile_row["y_q50"] == pytest.approx(45.0)
    assert quantile_row["y_q90"] == pytest.approx(80.0)
    assert "y_prob_clear" not in frame.columns or pd.isna(quantile_row.get("y_prob_clear"))
    classifier_row = frame.iloc[1]
    assert classifier_row["y_pred"] == pytest.approx(57.5)
    assert classifier_row["y_prob_clear"] == pytest.approx(0.1)
    assert classifier_row["y_prob_partly"] == pytest.approx(0.2)
    assert classifier_row["y_prob_mostly"] == pytest.approx(0.6)
    assert classifier_row["y_prob_overcast"] == pytest.approx(0.1)
    assert classifier_row["y_class_pred"] == "mostly"
    assert payload["metadata"]["backend"] == "native"
    assert payload["metadata"]["kinds"] == ["lightgbm_classifier", "lightgbm_quantile"]

    # Predictor shape/column contract errors are surfaced as InferenceError.
    class _BadProb(_ClassifierStub):
        def predict_proba(self, X: Any) -> np.ndarray:
            return np.array([[0.5, 0.5]])

    def bad_load(path: Path, **kwargs: Any):
        if path.name == "h_01":
            return _QuantileStub()
        return _BadProb()

    monkeypatch.setattr(TabularModelBundle, "load", staticmethod(bad_load))
    with pytest.raises(inference.InferenceError, match="class probability mismatch"):
        inference.run_prediction(
            VALID_SITE["site_id"],
            model="prob_ver",
            root=repo,
            out_dir=repo / "prob_bad",
        )


def test_write_forecast_outputs_handles_mixed_types_and_empty_frame(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        [
            {
                "issue_time": "2020-01-01T00:00:00+00:00",
                "target_time": "2020-01-01T01:00:00+00:00",
                "horizon_h": 1,
                "target": "cloud_cover",
                "target_role": "primary",
                "is_primary": True,
                "y_pred": 42.5,
                "y_prob_clear": np.float32(0.25),
                "note": np.nan,
            }
        ]
    )
    metadata = {
        "site_id": VALID_SITE["site_id"],
        "version": "v1",
        "issue_time": "2020-01-01T00:00:00+00:00",
        "model": "gru",
        "kind": "sequence",
        "source": "era5",
        "backend": "onnx",
        "generated_utc": "2020-01-01T00:01:00+00:00",
        "warnings": ["version warning"],
    }
    files = inference.write_forecast_outputs(frame, metadata, tmp_path / "out")
    document = json.loads(files["json"].read_text(encoding="utf-8"))
    assert document["rows"][0]["is_primary"] is True
    assert document["rows"][0]["y_prob_clear"] == pytest.approx(0.25)
    assert document["rows"][0]["note"] is None
    assert document["n_rows"] == 1
    markdown = files["markdown"].read_text(encoding="utf-8")
    assert "Library-version warnings" in markdown
    assert "version warning" in markdown
    assert "| yes |" in markdown
    assert "0.2500" in markdown
    csv_text = files["csv"].read_text(encoding="utf-8")
    assert "cloud_cover" in csv_text

    empty = frame.iloc[:0]
    empty_files = inference.write_forecast_outputs(empty, metadata, tmp_path / "empty")
    assert "No forecast rows" in empty_files["markdown"].read_text(encoding="utf-8")
    assert json.loads(empty_files["json"].read_text(encoding="utf-8"))["n_rows"] == 0


@pytest.mark.needs_run
def test_tabular_lightgbm_quantile_and_classifier_inference(repo: Path) -> None:
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(0)
    table = synthetic_hourly_table(hours=48)
    _write_interim(repo, table)
    site = load_site(VALID_SITE["site_id"], repo)
    features = _features(targets=("cloud_cover",), horizons=(1,))
    issue_features, _ = build_issue_features(
        table, features, site, feature_groups=dict(ENABLED_GROUPS)
    )
    dataset = build_direct_dataset(
        issue_features,
        table,
        features,
        site,
        (1,),
        targets=["cloud_cover"],
        feature_groups=dict(ENABLED_GROUPS),
        drop_missing_labels=False,
    )
    feature_names = tuple(str(name) for name in dataset.feature_names)
    X = dataset.X().to_numpy(dtype=np.float32)
    y = dataset.y("cloud_cover").fillna(50.0).to_numpy(dtype=float)

    from cloudcast.models.gbm import fit_lightgbm_classifier, fit_quantile_lightgbm
    from cloudcast.utils.metrics import CLASS_BINS, CLASS_LABELS

    quantile_model = fit_quantile_lightgbm(
        X,
        y,
        feature_names,
        quantiles=(0.1, 0.5, 0.9),
        num_boost_round=5,
        seed=0,
    )
    class_model = fit_lightgbm_classifier(
        X,
        np.digitize(y, CLASS_BINS[1:-1]),
        feature_names,
        num_boost_round=5,
        seed=0,
    )
    site_meta = dict(SITE_METADATA)
    qbundle = TabularModelBundle(
        kind="lightgbm_quantile",
        target="cloud_cover",
        feature_names=feature_names,
        horizons=(1,),
        site=site_meta,
        metadata={"horizon_h": 1, "source": "era5"},
        model=quantile_model,
        quantiles=(0.1, 0.5, 0.9),
    )
    cbundle = TabularModelBundle(
        kind="lightgbm_classifier",
        target="cloud_cover",
        feature_names=feature_names,
        horizons=(1,),
        site=site_meta,
        metadata={"horizon_h": 1, "source": "era5"},
        model=class_model,
        class_labels=CLASS_LABELS,
        bins=CLASS_BINS,
        temperature=float(getattr(class_model, "temperature", 1.0)),
    )
    qbundle.save(repo / "models" / VALID_SITE["site_id"] / "run_quant" / "cloud_cover" / "h_01")
    experiment = repo / "experiments" / VALID_SITE["site_id"] / "run_quant"
    write_yaml(experiment / CONFIG_FILE, _config(["cloud_cover"], [1]))
    (experiment / METRICS_FILE).write_text(
        json.dumps(_metrics(targets=("cloud_cover",), horizons=(1,))), encoding="utf-8"
    )
    export_run(VALID_SITE["site_id"], "run_quant", repo)
    q_payload = inference.run_prediction(
        VALID_SITE["site_id"],
        model="run_quant",
        root=repo,
        out_dir=repo / "out_quant",
    )
    qrow = q_payload["frame"].iloc[0]
    assert qrow["y_q10"] <= qrow["y_pred"] <= qrow["y_q90"]

    cbundle.save(repo / "models" / VALID_SITE["site_id"] / "run_class" / "cloud_cover" / "h_01")
    experiment = repo / "experiments" / VALID_SITE["site_id"] / "run_class"
    write_yaml(experiment / CONFIG_FILE, _config(["cloud_cover"], [1]))
    (experiment / METRICS_FILE).write_text(
        json.dumps(_metrics(targets=("cloud_cover",), horizons=(1,))), encoding="utf-8"
    )
    export_run(VALID_SITE["site_id"], "run_class", repo)
    c_payload = inference.run_prediction(
        VALID_SITE["site_id"],
        model="run_class",
        root=repo,
        out_dir=repo / "out_class",
    )
    crow = c_payload["frame"].iloc[0]
    probabilities = [crow[f"y_prob_{label}"] for label in CLASS_LABELS]
    assert sum(probabilities) == pytest.approx(1.0)
    assert crow["y_class_pred"] in CLASS_LABELS
    assert 0.0 <= crow["y_pred"] <= 100.0
    assert rng is not None
