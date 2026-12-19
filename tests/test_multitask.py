"""Multi-task sequence learning config, data and weight handling (T7.5)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cloudcast.features.windows import WindowScaler, build_sequence_data
from cloudcast.models.sequence import SequenceError
from cloudcast.models.sequence_bundle import BundleError, SequenceModelBundle
from cloudcast.train_sequence import (
    _fingerprint,
    _ordered_target_ranges,
    _target_weight_vector,
    load_sequence_context,
)
from cloudcast.utils.config import (
    ConfigError,
    load_deep_model_config,
    load_features,
    project_root,
    resolve_target_ranges,
    resolve_target_weights,
)
from tests.helpers import write_yaml


def _make_long_interim(repo: Path, *, drop: str | None = None) -> None:
    index = pd.date_range("2018-01-01", "2023-12-31 23:00", freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "time_utc": index,
            "cloud_cover": rng.uniform(0, 100, len(index)),
            "cloud_cover_low": rng.uniform(0, 100, len(index)),
            "cloud_cover_mid": rng.uniform(0, 100, len(index)),
            "cloud_cover_high": rng.uniform(0, 100, len(index)),
            "temperature_2m": rng.normal(25, 3, len(index)),
            "dew_point_2m": rng.normal(20, 3, len(index)),
            "relative_humidity_2m": rng.uniform(40, 100, len(index)),
            "pressure_msl": rng.normal(1010, 5, len(index)),
            "surface_pressure": rng.normal(1000, 5, len(index)),
            "wind_speed_10m": rng.uniform(0, 20, len(index)),
            "wind_direction_10m": rng.uniform(0, 360, len(index)),
            "wind_speed_100m": rng.uniform(0, 25, len(index)),
            "wind_direction_100m": rng.uniform(0, 360, len(index)),
            "precipitation": rng.uniform(0, 2, len(index)),
            "shortwave_radiation": rng.uniform(0, 800, len(index)),
        }
    )
    if drop is not None:
        frame = frame.drop(columns=[drop])
    interim = repo / "data" / "test_site" / "interim"
    interim.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(interim / "era5_hourly.parquet", index=False)


def _write_sequence_config(repo: Path, **overrides) -> Path:
    path = repo / "configs" / "gru_test.yaml"
    write_yaml(
        path,
        {
            "model": "gru",
            "name": "gru_test",
            "targets": ["cloud_cover"],
            "window_h": 8,
            "output": "sigmoid",
            "loss": "l1",
            "batch_size": 16,
            "max_epochs": 2,
            "learning_rate": 0.001,
            "gradient_clip_norm": 1.0,
            "early_stopping_patience": 2,
            "max_train_windows": 200,
            "train_stride_h": 12,
            "num_threads": 2,
            "params": {"hidden_size": 8, "head_hidden": 8, "horizon_embedding": 2},
            "feature_groups": {"climate": False},
            "seed": 0,
            **overrides,
        },
    )
    return path


def test_shipped_multitask_config_loads_and_resolves_defaults() -> None:
    root = project_root()
    config = load_deep_model_config(Path("configs/gru_multitask.yaml"), root)
    assert config.model == "gru"
    assert config.targets == ("cloud_cover",)
    assert config.auxiliary_targets == ("precipitation", "shortwave_radiation")
    assert config.target_ranges["precipitation"] == (0.0, 50.0)
    assert config.target_weights == {
        "cloud_cover": 1.0,
        "precipitation": 0.2,
        "shortwave_radiation": 0.1,
    }
    names = ("cloud_cover", "precipitation", "shortwave_radiation", "rain")
    assert resolve_target_ranges(config, names) == {
        "cloud_cover": (0.0, 100.0),
        "precipitation": (0.0, 50.0),
        "shortwave_radiation": (0.0, 1200.0),
        "rain": (0.0, 100.0),
    }
    assert resolve_target_weights(config, names) == {
        "cloud_cover": 1.0,
        "precipitation": 0.2,
        "shortwave_radiation": 0.1,
        "rain": 1.0,
    }
    features = load_features(root)
    assert features.feature_groups["climate"] is True


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"auxiliary_targets": ["temperature_2m"]}, "auxiliary_targets must be a subset"),
        ({"auxiliary_targets": ["cloud_cover"]}, "auxiliary_targets must be a subset"),
        ({"target_ranges": {"bogus": [0, 10]}}, "unknown target"),
        ({"target_ranges": {"precipitation": [10]}}, r"must be \[low, high\]"),
        ({"target_ranges": {"precipitation": [10, 10]}}, "low < high"),
        ({"target_weights": {"bogus": 1.0}}, "unknown target"),
        ({"target_weights": {"precipitation": 0.0}}, "must be > 0"),
        ({"target_weights": {"precipitation": -1.0}}, "must be > 0"),
    ],
)
def test_multitask_config_rejects_invalid_values(repo: Path, override: dict, message: str) -> None:
    path = _write_sequence_config(repo, **override)
    with pytest.raises(ConfigError, match=message):
        load_deep_model_config(path, repo)


def test_multitask_context_and_sequence_data(repo: Path) -> None:
    _make_long_interim(repo)
    path = _write_sequence_config(
        repo,
        auxiliary_targets=["precipitation", "shortwave_radiation"],
        target_ranges={
            "cloud_cover": [0, 100],
            "precipitation": [0, 50],
            "shortwave_radiation": [0, 1200],
        },
        target_weights={
            "cloud_cover": 1.0,
            "precipitation": 0.2,
            "shortwave_radiation": 0.1,
        },
    )
    ctx = load_sequence_context("test_site", path, repo)
    assert ctx.targets == ("cloud_cover",)
    assert ctx.all_targets == ("cloud_cover", "precipitation", "shortwave_radiation")
    ranges = resolve_target_ranges(ctx.model, ctx.all_targets)
    data = build_sequence_data(
        ctx.table,
        ctx.features,
        ctx.site,
        ctx.split,
        targets=ctx.all_targets,
        horizons=ctx.horizons,
        window_h=ctx.model.window_h,
        feature_groups=ctx.feature_groups,
        target_ranges=ranges,
    )
    assert data.target_names == ctx.all_targets
    assert data.targets.shape == (len(ctx.table), 3)
    assert data.target_ranges == {
        "cloud_cover": (0.0, 100.0),
        "precipitation": (0.0, 50.0),
        "shortwave_radiation": (0.0, 1200.0),
    }
    assert _ordered_target_ranges(data) == (
        (0.0, 100.0),
        (0.0, 50.0),
        (0.0, 1200.0),
    )
    assert _target_weight_vector(ctx.model, data.target_names) == [1.0, 0.2, 0.1]
    assert _ordered_target_ranges(data)[1] != (0.0, 100.0)

    dataset = data.dataset_for(ctx.split.train, max_windows=5, seed=0)
    assert len(dataset) > 0
    x, target_features, labels, mask = dataset[0]
    assert x.shape == (ctx.model.window_h, len(data.channel_names))
    assert labels.shape == (3, len(ctx.horizons))
    assert mask.shape == labels.shape
    assert mask.dtype == np.bool_
    assert target_features.shape == (len(ctx.horizons), len(data.target_feature_names))
    # Channel names include auxiliary variables (read at issue time and earlier).
    assert "precipitation" in data.channel_names
    assert "shortwave_radiation" in data.channel_names


def test_default_weights_and_raw_fingerprint_stays_legacy_compatible(repo: Path) -> None:
    _make_long_interim(repo)
    path = _write_sequence_config(repo)
    ctx = load_sequence_context("test_site", path, repo)
    data = build_sequence_data(
        ctx.table,
        ctx.features,
        ctx.site,
        ctx.split,
        targets=ctx.targets,
        horizons=ctx.horizons,
        window_h=ctx.model.window_h,
        feature_groups=ctx.feature_groups,
        target_ranges=resolve_target_ranges(ctx.model, ctx.targets),
    )
    assert data.target_ranges == {"cloud_cover": (0.0, 100.0)}
    assert _target_weight_vector(ctx.model, data.target_names) is None
    base_fingerprint = _fingerprint(ctx, data, 0)
    assert base_fingerprint == _fingerprint(ctx, data, 0)

    # Adding auxiliary targets/ranges/weights must change the run fingerprint.
    weighted = load_deep_model_config(
        _write_sequence_config(
            repo,
            auxiliary_targets=["precipitation"],
            target_ranges={"precipitation": [0, 50]},
            target_weights={"precipitation": 0.2},
        ),
        repo,
    )
    data_with_aux = build_sequence_data(
        ctx.table,
        ctx.features,
        ctx.site,
        ctx.split,
        targets=("cloud_cover", "precipitation"),
        horizons=ctx.horizons,
        window_h=ctx.model.window_h,
        feature_groups=ctx.feature_groups,
        target_ranges=resolve_target_ranges(weighted, ("cloud_cover", "precipitation")),
    )
    aux_ctx = type(ctx)(
        site=ctx.site,
        data=ctx.data,
        features=ctx.features,
        train=ctx.train,
        model=weighted,
        source=ctx.source,
        table=ctx.table,
        split=ctx.split,
        feature_groups=ctx.feature_groups,
        targets=ctx.targets,
        horizons=ctx.horizons,
        climate=ctx.climate,
    )
    assert _fingerprint(aux_ctx, data_with_aux, 0) != base_fingerprint


def test_missing_auxiliary_target_is_rejected(repo: Path) -> None:
    _make_long_interim(repo, drop="precipitation")
    path = _write_sequence_config(repo, auxiliary_targets=["precipitation"])
    with pytest.raises(SequenceError, match="auxiliary target\\(s\\) missing"):
        load_sequence_context("test_site", path, repo)


def test_sequence_bundle_defaults_legacy_ranges_and_rejects_bad_ones() -> None:
    scaler = WindowScaler(("a",), (0.0,), (0.0,), (1.0,))
    bundle = SequenceModelBundle(
        model_kind="gru",
        arch_params={},
        output_mode="sigmoid",
        window_h=4,
        channel_names=("a",),
        target_feature_names=("f",),
        target_names=("cloud_cover", "precipitation"),
        horizons=(1,),
        scaler=scaler,
        site={"site_id": "test_site"},
        metadata={},
        target_ranges={"precipitation": (0.0, 50.0)},
    )
    assert bundle._ordered_target_ranges() == ((0.0, 100.0), (0.0, 50.0))
    legacy = SequenceModelBundle(
        model_kind="gru",
        arch_params={},
        output_mode="sigmoid",
        window_h=4,
        channel_names=("a",),
        target_feature_names=("f",),
        target_names=("cloud_cover",),
        horizons=(1,),
        scaler=scaler,
        site={"site_id": "test_site"},
        metadata={},
    )
    assert legacy._ordered_target_ranges() == ((0.0, 100.0),)
    with pytest.raises(BundleError, match="invalid target range"):
        SequenceModelBundle(
            model_kind="gru",
            arch_params={},
            output_mode="sigmoid",
            window_h=4,
            channel_names=("a",),
            target_feature_names=("f",),
            target_names=("cloud_cover",),
            horizons=(1,),
            scaler=scaler,
            site={"site_id": "test_site"},
            metadata={},
            target_ranges={"cloud_cover": (100.0, 0.0)},
        )._ordered_target_ranges()
