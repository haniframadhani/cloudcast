"""Windowed sequence dataset and train-only scaler (TASKS.md T5.1)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cloudcast.features.dataset import target_time_feature_names
from cloudcast.features.windows import (
    WindowedDataset,
    WindowScaler,
    build_sequence_channels,
    build_sequence_data,
    build_target_features,
    fit_window_scaler,
)
from cloudcast.models.split import Split
from tests.helpers import make_features_config, make_site, synthetic_hourly_table


def _small_config():
    return make_features_config(
        horizons_h=(1, 3, 24),
        lags_h=(1,),
        exogenous_lags_h=(1,),
    )


def _small_split(table: pd.DataFrame) -> Split:
    index = table.index
    return Split(train=index[:24], val=index[24:36], test=index[36:])


def test_sequence_channels_are_causal() -> None:
    table = synthetic_hourly_table(hours=48)
    config = _small_config()
    site = make_site()
    channels, groups = build_sequence_channels(table, config, site)
    altered = table.copy()
    altered.iloc[12:] = -999.0
    changed, _ = build_sequence_channels(altered, config, site)
    pd.testing.assert_frame_equal(channels.iloc[:12], changed.iloc[:12])
    assert set(groups.values()) <= set(config.feature_groups)
    assert "cloud_cover" in channels.columns
    assert "issue_hour_sin" in channels.columns


def test_disabled_feature_groups_are_skipped() -> None:
    table = synthetic_hourly_table(hours=48)
    config = _small_config()
    site = make_site()
    channels, groups = build_sequence_channels(
        table, config, site, feature_groups={"cloud_history": False, "radiation": False}
    )
    assert "cloud_cover" not in channels.columns
    assert not any(name.startswith("shortwave") for name in channels.columns)
    assert all(group not in ("cloud_history", "radiation") for group in groups.values())


def test_target_features_are_deterministic_geometry_only() -> None:
    table = synthetic_hourly_table(hours=48)
    config = _small_config()
    site = make_site()
    altered = table.copy()
    altered.loc[:, :] = -999.0
    first = build_target_features(table.index, config, site)
    second = build_target_features(altered.index, config, site)
    pd.testing.assert_frame_equal(first, second)
    assert list(first.columns) == target_time_feature_names(config)
    forbidden = {
        "cloud_cover",
        "target_sunshine_duration",
        "target_shortwave_radiation",
        "target_weather_code",
        "target_precipitation",
    }
    assert not (set(first.columns) & forbidden)


def test_target_features_without_calendar_or_solar_are_empty() -> None:
    config = _small_config()
    site = make_site()
    index = pd.date_range("2020-01-01", periods=4, freq="h", tz="UTC")
    frame = build_target_features(
        index, config, site, feature_groups={"calendar": False, "solar": False}
    )
    assert frame.empty
    assert len(frame) == 4


def test_scaler_fits_on_train_rows_only() -> None:
    index = pd.date_range("2020-01-01", periods=6, freq="h", tz="UTC")
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0, 100.0, 200.0, 300.0]}, index=index)
    train = index[:3]
    first = fit_window_scaler(frame, train)
    altered = frame.copy()
    altered.iloc[3:, 0] = [-999.0, 999.0, np.nan]
    second = fit_window_scaler(altered, train)
    assert first.payload() == second.payload()
    assert first.mean == pytest.approx((2.0,))
    assert first.scale == pytest.approx((np.std([1.0, 2.0, 3.0]),))
    assert first.impute == pytest.approx((2.0,))


def test_scaler_imputes_nan_and_round_trips(tmp_path) -> None:
    scaler = WindowScaler(
        channel_names=("a", "b"),
        impute=(10.0, 0.0),
        mean=(10.0, 0.0),
        scale=(2.0, 1.0),
    )
    matrix = np.array([[12.0, np.nan], [np.nan, 2.0]], dtype=np.float32)
    transformed = scaler.transform(matrix)
    np.testing.assert_allclose(transformed, [[1.0, 0.0], [0.0, 2.0]], atol=1e-6)
    path = scaler.save(tmp_path / "scaler.json")
    loaded = WindowScaler.load(path)
    assert loaded == scaler
    np.testing.assert_allclose(loaded.transform(matrix), transformed)
    with pytest.raises(ValueError, match="channels"):
        scaler.transform(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="scale"):
        WindowScaler.from_payload(
            {
                "kind": "standardise+mean-impute",
                "channel_names": ["a"],
                "impute": [0.0],
                "mean": [0.0],
                "scale": [0.0],
            }
        )
    with pytest.raises(ValueError, match="channel_names"):
        WindowScaler.from_payload(
            {
                "kind": "standardise+mean-impute",
                "channel_names": ["a", "b"],
                "impute": [0.0],
                "mean": [0.0],
                "scale": [1.0],
            }
        )


def test_constant_channel_gets_unit_scale() -> None:
    index = pd.date_range("2020-01-01", periods=4, freq="h", tz="UTC")
    frame = pd.DataFrame({"a": [5.0, 5.0, 5.0, 5.0]}, index=index)
    scaler = fit_window_scaler(frame, index)
    assert scaler.scale == (1.0,)


def test_build_sequence_data_scaler_is_train_only() -> None:
    table = synthetic_hourly_table(hours=48)
    config = _small_config()
    site = make_site()
    split = _small_split(table)
    base = build_sequence_data(
        table,
        config,
        site,
        split,
        targets=("cloud_cover",),
        horizons=config.horizons_h,
        window_h=4,
    )
    changed = table.copy()
    changed.iloc[24:] = -500.0
    other = build_sequence_data(
        changed,
        config,
        site,
        split,
        targets=("cloud_cover",),
        horizons=config.horizons_h,
        window_h=4,
    )
    assert base.scaler.payload() == other.scaler.payload()
    np.testing.assert_allclose(base.channels[:24], other.channels[:24])
    assert not np.allclose(base.channels[24:], other.channels[24:])
    assert base.table_index.equals(other.table_index)
    assert base.target_names == ("cloud_cover",)


def test_build_sequence_data_standardizes_target_features_with_train_only_scaler() -> None:
    table = synthetic_hourly_table(hours=48)
    config = _small_config()
    site = make_site()
    index = table.index
    split = Split(train=index[:12], val=index[12:24], test=index[24:])
    data = build_sequence_data(
        table,
        config,
        site,
        split,
        targets=("cloud_cover",),
        horizons=config.horizons_h,
        window_h=4,
    )
    raw = build_target_features(data.table_index, config, site)
    expected_scaler = fit_window_scaler(raw, split.train)
    assert data.target_feature_scaler == expected_scaler
    assert data.target_feature_scaler != fit_window_scaler(raw, raw.index)
    scaled = data.target_features.to_numpy(dtype=np.float32)
    np.testing.assert_allclose(
        scaled, expected_scaler.transform(raw.to_numpy(dtype=np.float32)), atol=1e-6
    )
    train_scaled = data.target_features.loc[split.train].to_numpy(dtype=np.float32)
    np.testing.assert_allclose(train_scaled.mean(axis=0), 0.0, atol=1e-5)


def test_build_sequence_data_rejects_missing_targets() -> None:
    table = synthetic_hourly_table(hours=48)
    config = _small_config()
    site = make_site()
    with pytest.raises(ValueError, match="missing from the interim table"):
        build_sequence_data(
            table,
            config,
            site,
            _small_split(table),
            targets=("not_a_target",),
            horizons=(1,),
            window_h=4,
        )
    with pytest.raises(ValueError, match="horizons"):
        build_sequence_data(
            table,
            config,
            site,
            _small_split(table),
            targets=("cloud_cover",),
            horizons=(0,),
            window_h=4,
        )


def test_windowed_dataset_slices_past_window_and_masks_labels() -> None:
    channels = np.arange(20, dtype=np.float32).reshape(10, 2)
    targets = np.arange(10, dtype=np.float32)[:, None]
    target_features = np.arange(10, dtype=np.float32)[:, None] * 2.0
    in_split = np.ones(10, dtype=bool)
    in_split[9] = False
    dataset = WindowedDataset(
        channels,
        targets,
        target_features,
        issue_positions=[3, 6],
        horizons=[1, 3],
        window_h=4,
        in_split=in_split,
        target_names=["cloud_cover"],
    )
    assert len(dataset) == 2
    x, tf, y, mask = dataset[0]
    np.testing.assert_array_equal(x, channels[0:4])
    np.testing.assert_array_equal(tf, target_features[[4, 6]])
    np.testing.assert_array_equal(y, np.array([[4.0, 6.0]], dtype=np.float32))
    assert mask.all()
    x2, tf2, y2, mask2 = dataset[1]
    np.testing.assert_array_equal(x2, channels[3:7])
    np.testing.assert_array_equal(tf2, target_features[[7, 9]])
    assert y2.tolist() == [[7.0, 9.0]]
    assert mask2.tolist() == [[True, False]]


def test_windowed_dataset_handles_padded_target_horizon() -> None:
    channels = np.zeros((5, 1), dtype=np.float32)
    targets = np.ones((5, 1), dtype=np.float32)
    target_features = np.zeros((5, 1), dtype=np.float32)
    dataset = WindowedDataset(
        channels,
        targets,
        target_features,
        issue_positions=[4],
        horizons=[1, 3],
        window_h=2,
    )
    _, tf, y, mask = dataset[0]
    assert tf.shape == (2, 1)
    assert y.tolist() == [[0.0, 0.0]]
    assert not mask.any()


def test_windowed_dataset_rejects_bad_inputs() -> None:
    channels = np.zeros((10, 2), dtype=np.float32)
    targets = np.zeros((10, 1), dtype=np.float32)
    features = np.zeros((10, 1), dtype=np.float32)
    with pytest.raises(ValueError, match="2-D"):
        WindowedDataset(np.zeros(10), targets, features, [3], [1], 2)
    with pytest.raises(ValueError, match="align"):
        WindowedDataset(channels, np.zeros((9, 1)), features, [3], [1], 2)
    with pytest.raises(ValueError, match="window_h"):
        WindowedDataset(channels, targets, features, [3], [1], 0)
    with pytest.raises(ValueError, match="horizons"):
        WindowedDataset(channels, targets, features, [3], [], 2)
    with pytest.raises(ValueError, match="complete input window"):
        WindowedDataset(channels, targets, features, [0], [1], 2)
    with pytest.raises(ValueError, match="outside the channel table"):
        WindowedDataset(channels, targets, features, [10], [1], 2)


def test_issue_positions_only_cover_targets_in_split() -> None:
    table = synthetic_hourly_table(hours=60)
    config = _small_config()
    site = make_site()
    split = _small_split(table)
    data = build_sequence_data(
        table,
        config,
        site,
        split,
        targets=("cloud_cover",),
        horizons=(1, 3, 24),
        window_h=4,
    )
    positions = data.issue_positions(split.val)
    assert len(positions) > 0
    split_mask = data.table_index.isin(split.val)
    for pos in positions:
        assert pos >= 3
        targets = pos + np.array([1, 3, 24])
        assert any(0 <= target < len(split_mask) and split_mask[target] for target in targets)
    assert positions.min() == 3
    assert positions.max() == 34


def test_issue_positions_stride_and_subsample_are_deterministic() -> None:
    table = synthetic_hourly_table(hours=60)
    config = _small_config()
    site = make_site()
    split = _small_split(table)
    data = build_sequence_data(
        table,
        config,
        site,
        split,
        targets=("cloud_cover",),
        horizons=(1, 3),
        window_h=4,
    )
    full = data.issue_positions(split.val)
    strided = data.issue_positions(split.val, stride=2)
    np.testing.assert_array_equal(strided, full[::2])
    first = data.issue_positions(split.val, max_windows=5, seed=3)
    second = data.issue_positions(split.val, max_windows=5, seed=3)
    np.testing.assert_array_equal(first, second)
    assert len(first) == 5
    dataset = data.dataset_for(split.val, target_names=("cloud_cover",))
    assert len(dataset) == len(full)
    assert dataset.target_names == ("cloud_cover",)
