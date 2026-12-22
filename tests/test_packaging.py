"""Packaging, model registry, model card and integrity checks (Phase 8)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cloudcast.models.bundle_guard import sha256_file
from cloudcast.models.linear import RidgeModel
from cloudcast.models.tabular_bundle import TabularModelBundle
from cloudcast.packaging import (
    BUNDLE_FILE,
    CONFIG_FILE,
    LATEST_FILE,
    METRICS_FILE,
    MODEL_CARD_FILE,
    PackagingError,
    collect_library_versions,
    export_run,
    library_version_warnings,
    list_models,
    promote_version,
    render_model_card,
    resolve_active_version,
    resolve_model_path,
    verify_package,
    version_dir,
)
from tests.helpers import VALID_SITE, write_yaml

SITE_METADATA = {
    "site_id": VALID_SITE["site_id"],
    "latitude": VALID_SITE["latitude"],
    "longitude": VALID_SITE["longitude"],
    "timezone": VALID_SITE["timezone"],
}


def _metrics(
    mae: float = 10.0,
    *,
    source: str = "era5",
    target: str = "cloud_cover",
    model: str = "ridge",
) -> dict[str, Any]:
    return {
        "model": model,
        "run_id": "run_1",
        "source": source,
        "site_id": VALID_SITE["site_id"],
        "targets": [target],
        "primary_targets": [target],
        "horizons_h": [1, 3],
        "splits": {
            "train": "2020-01-01 00:00 .. 2023-12-31 23:00",
            "val": "2024-01-01 00:00 .. 2024-12-31 23:00",
            "test": "2025-01-01 00:00 .. 2025-12-31 23:00",
        },
        "target_metrics": {
            target: {
                "val": {
                    "overall": {"mae": mae, "rmse": mae + 2.0, "bias": 0.5, "n": 100},
                    "per_horizon": [
                        {"horizon_h": 1, "mae": mae, "rmse": mae + 2.0, "bias": 0.5, "n": 100}
                    ],
                },
                "test": {
                    "overall": {"mae": mae + 1.0, "rmse": mae + 3.0, "bias": 0.1, "n": 100},
                    "per_horizon": [
                        {
                            "horizon_h": 1,
                            "mae": mae + 1.0,
                            "rmse": mae + 3.0,
                            "bias": 0.1,
                            "n": 100,
                        }
                    ],
                },
            }
        },
    }


def _config() -> dict[str, Any]:
    return {
        "site": dict(VALID_SITE),
        "data": {"source": "era5", "interim_dir": "data/{site_id}/interim"},
        "features": {
            "targets": ["cloud_cover"],
            "horizons_h": [1, 3],
            "lags_h": [1, 2],
            "rolling_windows_h": [2],
            "rolling_stats": ["mean"],
            "exogenous_lags_h": [],
            "feature_groups": {"cloud_history": True},
        },
        "targets": ["cloud_cover"],
        "primary_targets": ["cloud_cover"],
        "horizons_h": [1, 3],
        "feature_groups": {"cloud_history": True},
    }


def _ridge_model(features: tuple[str, ...] = ("issue_hour_sin", "issue_hour_cos")) -> RidgeModel:
    return RidgeModel(
        feature_names=features,
        impute=(0.0,) * len(features),
        mean=(0.0,) * len(features),
        scale=(1.0,) * len(features),
        coef=tuple(0.5 + index for index in range(len(features))),
        intercept=25.0,
        alpha=1.0,
    )


def _write_tabular_model(
    repo: Path,
    run_id: str,
    *,
    target: str = "cloud_cover",
    horizons: tuple[int, ...] = (1, 3),
    bias: float = 0.0,
) -> None:
    model = _ridge_model()
    for horizon in horizons:
        bundle = TabularModelBundle(
            kind="ridge",
            target=target,
            feature_names=model.feature_names,
            horizons=(horizon,),
            site=dict(SITE_METADATA),
            metadata={"horizon_h": horizon, "source": "era5"},
            model=model,
            bias=bias,
        )
        bundle.save(version_dir(VALID_SITE["site_id"], run_id, repo) / target / f"h_{horizon:02d}")


def _write_experiment(
    repo: Path,
    run_id: str,
    *,
    mae: float = 10.0,
    metrics: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    write_metrics: bool = True,
) -> Path:
    directory = repo / "experiments" / VALID_SITE["site_id"] / run_id
    write_yaml(directory / CONFIG_FILE, config or _config())
    if write_metrics:
        payload = metrics if metrics is not None else _metrics(mae)
        (directory / METRICS_FILE).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return directory


def _setup_tabular_run(
    repo: Path,
    run_id: str,
    *,
    mae: float = 10.0,
    write_model: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    _write_experiment(repo, run_id, mae=mae, **kwargs)
    if write_model:
        _write_tabular_model(repo, run_id)
    return export_run(VALID_SITE["site_id"], run_id, repo)


def test_export_tabular_writes_manifest_card_and_checksums(repo: Path) -> None:
    _write_experiment(repo, "run_1", mae=10.0)
    _write_tabular_model(repo, "run_1")

    payload = export_run(VALID_SITE["site_id"], "run_1", repo)

    model_dir = version_dir(VALID_SITE["site_id"], "run_1", repo)
    assert payload["path"] == model_dir
    assert payload["sequence_onnx"] is None
    assert (model_dir / CONFIG_FILE).is_file()
    assert (model_dir / METRICS_FILE).is_file()
    assert (model_dir / MODEL_CARD_FILE).is_file()
    assert not (model_dir.parent / LATEST_FILE).exists()
    assert not list(model_dir.rglob("*.pkl"))
    assert not list(model_dir.rglob("*.pt"))

    manifest = json.loads((model_dir / BUNDLE_FILE).read_text(encoding="utf-8"))
    assert manifest["bundle_version"] == 1
    assert manifest["kind"] == "tabular"
    assert manifest["site_id"] == VALID_SITE["site_id"]
    assert manifest["site"]["latitude"] == VALID_SITE["latitude"]
    assert manifest["primary_targets"] == ["cloud_cover"]
    assert manifest["targets"] == ["cloud_cover"]
    assert manifest["horizons_h"] == [1, 3]
    assert manifest["model"] == "ridge"
    assert manifest["training_range"]["start_utc"] == "2020-01-01 00:00"
    components = manifest["components"]["tabular"]
    assert {(item["target"], item["horizon_h"]) for item in components} == {
        ("cloud_cover", 1),
        ("cloud_cover", 3),
    }
    first = next(item for item in components if item["horizon_h"] == 1)
    assert first["path"] == "cloud_cover/h_01"
    assert first["kind"] == "ridge"
    assert first["feature_names"] == ["issue_hour_sin", "issue_hour_cos"]
    assert first["files"] == [
        "cloud_cover/h_01/bundle.json",
        "cloud_cover/h_01/ridge_model.json",
        "cloud_cover/h_01/scaler.json",
    ]
    assert set(manifest["sha256"]) == {
        CONFIG_FILE,
        METRICS_FILE,
        MODEL_CARD_FILE,
        "cloud_cover/h_01/bundle.json",
        "cloud_cover/h_01/ridge_model.json",
        "cloud_cover/h_01/scaler.json",
        "cloud_cover/h_03/bundle.json",
        "cloud_cover/h_03/ridge_model.json",
        "cloud_cover/h_03/scaler.json",
    }
    for relative, digest in manifest["sha256"].items():
        assert sha256_file(model_dir / relative) == digest

    verified = verify_package(
        model_dir,
        expected_site_id=VALID_SITE["site_id"],
        expected_latitude=VALID_SITE["latitude"],
        expected_longitude=VALID_SITE["longitude"],
    )
    assert verified["kind"] == "tabular"

    card = (model_dir / MODEL_CARD_FILE).read_text(encoding="utf-8")
    assert "## Intended use" in card
    assert "## Limitations" in card
    assert "one model per location" in card.lower()
    assert "MAE 10.000" in card
    assert "Tabular sub-bundles: 2" in card


def test_export_reports_missing_experiment_metrics_and_bundles(repo: Path) -> None:
    with pytest.raises(PackagingError, match="experiment run not found.*run `train` first"):
        export_run(VALID_SITE["site_id"], "missing", repo)

    _write_experiment(repo, "no_metrics", write_metrics=False)
    with pytest.raises(PackagingError, match="experiment metrics not found"):
        export_run(VALID_SITE["site_id"], "no_metrics", repo)

    _write_experiment(repo, "no_dir")
    with pytest.raises(PackagingError, match="model bundle directory not found"):
        export_run(VALID_SITE["site_id"], "no_dir", repo)

    version_dir(VALID_SITE["site_id"], "empty", repo).mkdir(parents=True)
    _write_experiment(repo, "empty")
    with pytest.raises(PackagingError, match="no model bundle found"):
        export_run(VALID_SITE["site_id"], "empty", repo)


def test_export_rejects_corrupt_sub_bundle(repo: Path) -> None:
    _write_experiment(repo, "run_1")
    _write_tabular_model(repo, "run_1")
    model_path = version_dir(VALID_SITE["site_id"], "run_1", repo) / "cloud_cover" / "h_01"
    (model_path / "ridge_model.json").write_text("{}", encoding="utf-8")
    with pytest.raises(PackagingError, match="invalid tabular bundle.*SHA-256 mismatch"):
        export_run(VALID_SITE["site_id"], "run_1", repo)


def test_verify_package_rejects_corruption_tampering_and_bad_metadata(repo: Path) -> None:
    _setup_tabular_run(repo, "run_1")
    model_dir = version_dir(VALID_SITE["site_id"], "run_1", repo)

    with pytest.raises(PackagingError, match="bundle manifest not found"):
        verify_package(repo / "models" / "missing")

    corrupt = version_dir(VALID_SITE["site_id"], "copy", repo)
    shutil.copytree(model_dir, corrupt)
    (corrupt / "cloud_cover" / "h_01" / "ridge_model.json").write_text("{}", encoding="utf-8")
    with pytest.raises(PackagingError, match="SHA-256 mismatch"):
        verify_package(corrupt)

    # verify_files=False still checks structure/site but skips file hashes.
    assert verify_package(corrupt, verify_files=False)["kind"] == "tabular"

    with pytest.raises(PackagingError, match="site mismatch"):
        verify_package(model_dir, expected_site_id="other_site")
    with pytest.raises(PackagingError, match="site mismatch"):
        verify_package(
            model_dir,
            expected_site_id=VALID_SITE["site_id"],
            expected_latitude=VALID_SITE["latitude"] + 1.0,
            expected_longitude=VALID_SITE["longitude"],
        )

    manifest_path = corrupt / BUNDLE_FILE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    manifest["bundle_version"] = 99
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(PackagingError, match="unsupported bundle_version"):
        verify_package(corrupt, verify_files=False)

    manifest["bundle_version"] = 1
    manifest["kind"] = "mystery"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(PackagingError, match="unsupported bundle kind"):
        verify_package(corrupt, verify_files=False)

    manifest["kind"] = "tabular"
    manifest["site"] = "not-a-mapping"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(PackagingError, match="missing site metadata"):
        verify_package(corrupt, verify_files=False)

    manifest["site"] = SITE_METADATA
    manifest["sha256"] = {}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(PackagingError, match="missing sha256 checksums"):
        verify_package(corrupt)

    manifest["sha256"] = {"../escape.txt": "abc"}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(PackagingError, match="escapes bundle"):
        verify_package(corrupt)

    manifest["sha256"] = {"gone.txt": "abc"}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(PackagingError, match="missing bundle file"):
        verify_package(corrupt)

    manifest["sha256"] = {CONFIG_FILE: "abc"}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(PackagingError, match="SHA-256 mismatch"):
        verify_package(corrupt)

    for required in (CONFIG_FILE, METRICS_FILE, MODEL_CARD_FILE):
        path = corrupt / required
        payload = path.read_bytes()
        path.unlink()
        manifest["sha256"] = {}
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(PackagingError, match=f"missing bundle file: .*{required}"):
            verify_package(corrupt, verify_files=False)
        path.write_bytes(payload)


def test_promote_compares_validation_mae_and_lists_models(repo: Path) -> None:
    _setup_tabular_run(repo, "run_a", mae=10.0)
    rows = list_models(VALID_SITE["site_id"], repo)
    assert [row["version"] for row in rows] == ["run_a"]
    assert rows[0]["active"] is False
    assert rows[0]["validation_target"] == "cloud_cover"
    assert rows[0]["validation_mae"] == pytest.approx(10.0)

    first = promote_version(VALID_SITE["site_id"], "run_a", repo)
    assert first["changed"] is True
    assert first["version"] == "run_a"
    assert first["previous_version"] is None
    assert first["forced"] is False
    pointer = repo / "models" / VALID_SITE["site_id"] / LATEST_FILE
    assert pointer.is_file()
    assert json.loads(pointer.read_text(encoding="utf-8"))["version"] == "run_a"
    assert list_models(VALID_SITE["site_id"], repo)[0]["active"] is True

    _setup_tabular_run(repo, "run_b", mae=8.0)
    improved = promote_version(VALID_SITE["site_id"], "run_b", repo)
    assert improved["changed"] is True
    assert improved["previous_version"] == "run_a"
    assert improved["previous_validation_mae"] == pytest.approx(10.0)
    assert improved["forced"] is False
    active_version, active_path = resolve_active_version(VALID_SITE["site_id"], repo)
    assert active_version == "run_b"
    assert active_path == version_dir(VALID_SITE["site_id"], "run_b", repo)

    _setup_tabular_run(repo, "run_c", mae=12.0)
    with pytest.raises(PackagingError, match="does not beat active version"):
        promote_version(VALID_SITE["site_id"], "run_c", repo)
    forced = promote_version(VALID_SITE["site_id"], "run_c", repo, force=True)
    assert forced["changed"] is True
    assert forced["forced"] is True
    assert forced["previous_version"] == "run_b"
    again = promote_version(VALID_SITE["site_id"], "run_c", repo)
    assert again["changed"] is False
    assert again["reason"] == "already active"

    with pytest.raises(PackagingError, match="not found.*run `train` first"):
        promote_version(VALID_SITE["site_id"], "missing", repo)


def test_promote_requires_comparable_active_metrics(repo: Path) -> None:
    _setup_tabular_run(repo, "old", mae=10.0)
    promote_version(VALID_SITE["site_id"], "old", repo)
    (version_dir(VALID_SITE["site_id"], "old", repo) / METRICS_FILE).unlink()
    _setup_tabular_run(repo, "new", mae=5.0)
    with pytest.raises(PackagingError, match="cannot compare validation MAE"):
        promote_version(VALID_SITE["site_id"], "new", repo)
    promoted = promote_version(VALID_SITE["site_id"], "new", repo, force=True)
    assert promoted["changed"] is True


def test_resolve_model_path_and_active_errors(repo: Path) -> None:
    with pytest.raises(PackagingError, match="run `train` first"):
        resolve_active_version(VALID_SITE["site_id"], repo)
    with pytest.raises(PackagingError, match="run `train` first"):
        resolve_model_path(VALID_SITE["site_id"], None, repo)

    _setup_tabular_run(repo, "run_1")
    path = version_dir(VALID_SITE["site_id"], "run_1", repo)
    with pytest.raises(PackagingError, match="run `train` first"):
        resolve_active_version(VALID_SITE["site_id"], repo)

    # Explicit version id works without latest.json.
    assert resolve_model_path(VALID_SITE["site_id"], "run_1", repo) == ("run_1", path)
    assert resolve_model_path(VALID_SITE["site_id"], str(path), repo) == ("run_1", path)
    assert resolve_model_path(VALID_SITE["site_id"], "models/test_site/run_1", repo) == (
        "run_1",
        path,
    )

    promote_version(VALID_SITE["site_id"], "run_1", repo)
    version, active_path = resolve_active_version(VALID_SITE["site_id"], repo)
    assert (version, active_path) == ("run_1", path)
    assert resolve_model_path(VALID_SITE["site_id"], None, repo) == ("run_1", path)
    assert resolve_model_path(VALID_SITE["site_id"], "latest", repo) == ("run_1", path)
    with pytest.raises(PackagingError, match="--model must not be empty"):
        resolve_model_path(VALID_SITE["site_id"], "  ", repo)
    with pytest.raises(PackagingError, match="model bundle not found.*run `train` first"):
        resolve_model_path(VALID_SITE["site_id"], "no_such_version", repo)

    pointer = repo / "models" / VALID_SITE["site_id"] / LATEST_FILE
    pointer.write_text(json.dumps({"site_id": "other_site", "version": "run_1"}), encoding="utf-8")
    with pytest.raises(PackagingError, match="latest.json site mismatch"):
        resolve_active_version(VALID_SITE["site_id"], repo)
    pointer.write_text(json.dumps({"site_id": VALID_SITE["site_id"], "version": "gone"}))
    with pytest.raises(PackagingError, match="active model 'gone'.*run `train` first"):
        resolve_active_version(VALID_SITE["site_id"], repo)


def test_list_models_handles_missing_and_corrupt_manifests(repo: Path) -> None:
    assert list_models(VALID_SITE["site_id"], repo) == []
    bad = version_dir(VALID_SITE["site_id"], "bad", repo)
    bad.mkdir(parents=True)
    (bad / BUNDLE_FILE).write_text("{not json", encoding="utf-8")
    rows = list_models(VALID_SITE["site_id"], repo)
    assert len(rows) == 1
    assert rows[0]["version"] == "bad"
    assert rows[0]["error"]
    pointer = repo / "models" / VALID_SITE["site_id"] / LATEST_FILE
    pointer.write_text("{bad", encoding="utf-8")
    assert list_models(VALID_SITE["site_id"], repo)[0]["active"] is False


def test_library_versions_and_warnings() -> None:
    current = collect_library_versions()
    assert current["python"]
    assert current["cloudcast"]
    assert "numpy" in current

    assert library_version_warnings({"numpy": "1.0"}, current={"numpy": "1.0"}) == []
    warnings = library_version_warnings(
        {"numpy": "1.0", "not-installed-pkg": "2.0", "skipped": None},
        current={"numpy": "2.0"},
    )
    assert any("numpy 1.0" in item and "2.0" in item for item in warnings)
    assert any("not-installed-pkg 2.0" in item and "not installed" in item for item in warnings)
    assert all("skipped" not in item for item in warnings)
    assert library_version_warnings(None) == []


def test_render_model_card_includes_metrics_limits_and_warnings() -> None:
    manifest = {
        "site_id": VALID_SITE["site_id"],
        "version": "20260101T000000Z_abc1234",
        "kind": "sequence",
        "model": "gru",
        "git_hash": "abc1234",
        "site": SITE_METADATA,
        "targets": ["cloud_cover", "precipitation"],
        "primary_targets": ["cloud_cover"],
        "horizons_h": [1, 3],
        "feature_groups": {"cloud_history": True},
        "training_range": {"start_utc": "2020-01-01 00:00", "end_utc": "2023-12-31 23:00"},
        "components": {
            "sequence": {
                "window_h": 6,
                "channels": ["cloud_cover", "issue_hour_sin"],
                "onnx_file": "sequence/model.onnx",
            }
        },
        "library_versions": {"numpy": "1.26.0"},
        "exported_utc": "2026-01-02T00:00:00+00:00",
        "created_utc": "2026-01-01T00:00:00+00:00",
    }
    metrics = _metrics(mae=9.5, model="gru")
    metrics["output"] = "sigmoid"
    metrics["loss"] = "l1"
    metrics["warnings"] = ["historical warning"]
    metrics["target_metrics"]["cloud_cover"]["val"]["probabilistic"] = {
        "crps": 4.2,
        "coverage_80": 0.8,
        "accuracy": 0.7,
    }
    card = render_model_card(manifest, metrics)
    assert "## Intended use" in card
    assert "## Model and data" in card
    assert "## Recorded metrics" in card
    assert "## Limitations" in card
    assert "## Integrity and provenance" in card
    assert "sequence/model.onnx" in card
    assert "crps 4.200" in card
    assert "coverage_80 0.800" in card
    assert "historical warning" in card
    assert "Not intended for severe-weather warnings" in card
    assert "1h 9.500" in card


def test_render_model_card_without_metrics_uses_placeholder() -> None:
    manifest = {
        "site_id": VALID_SITE["site_id"],
        "version": "v1",
        "kind": "tabular",
        "site": SITE_METADATA,
        "targets": ["cloud_cover"],
        "horizons_h": [1],
        "components": {
            "tabular": [
                {
                    "kind": "ridge",
                },
                {
                    "kind": "lightgbm_quantile",
                },
            ]
        },
    }
    card = render_model_card(manifest, {})
    assert "No validation/test metrics" in card
    assert "Tabular sub-bundles: 2" in card


@pytest.mark.needs_run
def test_export_sequence_onnx_parity_and_torch_free_load(repo: Path, monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    from cloudcast.features.windows import WindowScaler
    from cloudcast.models.sequence import build_sequence_model
    from cloudcast.models.sequence_bundle import SequenceModelBundle

    params = {"hidden_size": 4, "head_hidden": 4, "horizon_embedding": 2, "dropout": 0.0}
    model = build_sequence_model(
        "gru",
        input_channels=2,
        num_targets=1,
        horizons=(1, 3),
        target_feature_dim=1,
        params=params,
        output_mode="sigmoid",
    )
    scaler = WindowScaler(
        channel_names=("a", "b"),
        impute=(0.0, 0.0),
        mean=(1.0, 2.0),
        scale=(2.0, 4.0),
    )
    site = {
        "site_id": VALID_SITE["site_id"],
        "latitude": VALID_SITE["latitude"],
        "longitude": VALID_SITE["longitude"],
    }
    bundle = SequenceModelBundle(
        model_kind="gru",
        arch_params=params,
        output_mode="sigmoid",
        window_h=4,
        channel_names=("a", "b"),
        target_feature_names=("target_hour_sin",),
        target_names=("cloud_cover",),
        horizons=(1, 3),
        scaler=scaler,
        target_ranges={},
        target_feature_scaler=WindowScaler(("target_hour_sin",), (0.0,), (2.0,), (4.0,)),
        site=site,
        metadata={"run_id": "run_seq"},
        model=model,
        device="cpu",
    )
    run_id = "run_seq"
    seq_path = bundle.save(version_dir(VALID_SITE["site_id"], run_id, repo) / "sequence")
    write_yaml(
        repo / "experiments" / VALID_SITE["site_id"] / run_id / CONFIG_FILE,
        _config(),
    )
    (repo / "experiments" / VALID_SITE["site_id"] / run_id / METRICS_FILE).write_text(
        json.dumps(_metrics(mae=11.0, model="gru"), indent=2), encoding="utf-8"
    )

    payload = export_run(VALID_SITE["site_id"], run_id, repo)
    assert payload["sequence_onnx"] == str(seq_path / "model.onnx")
    assert (seq_path / "model.onnx").is_file()
    manifest = payload["manifest"]
    assert manifest["kind"] == "sequence"
    assert manifest["components"]["sequence"]["onnx_file"] == "sequence/model.onnx"
    assert (
        verify_package(
            version_dir(VALID_SITE["site_id"], run_id, repo),
            expected_site_id=VALID_SITE["site_id"],
            expected_latitude=VALID_SITE["latitude"],
            expected_longitude=VALID_SITE["longitude"],
        )["kind"]
        == "sequence"
    )

    windows = np.arange(24, dtype=np.float32).reshape(2, 4, 3)[:, :, :2]
    tf = np.array([[[6.0], [2.0]], [[10.0], [-2.0]]], dtype=np.float32)
    expected = bundle.predict(windows, tf)

    # Simulate discarding the in-memory model and deny any PyTorch load path.
    bundle.model = None

    def _deny_torch():
        raise AssertionError("PyTorch must not be imported for ONNX inference")

    monkeypatch.setattr("cloudcast.models.sequence_bundle.require_torch", _deny_torch)
    loaded = SequenceModelBundle.load(
        seq_path,
        backend="auto",
        expected_site_id=VALID_SITE["site_id"],
        expected_latitude=VALID_SITE["latitude"],
        expected_longitude=VALID_SITE["longitude"],
    )
    assert loaded.backend == "onnx"
    assert loaded.model is None
    assert loaded.onnx_file == "model.onnx"
    assert loaded.target_feature_scaler == WindowScaler(
        ("target_hour_sin",), (0.0,), (2.0,), (4.0,)
    )
    actual = loaded.predict(windows, tf)
    np.testing.assert_allclose(actual, expected, atol=1e-3, rtol=1e-3)
    assert torch  # imported above only by the test, not by the loader
