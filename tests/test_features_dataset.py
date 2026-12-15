"""Direct multi-horizon dataset builder (TASKS.md T4.3)."""

from __future__ import annotations

import pandas as pd
import pytest

from cloudcast.features.dataset import (
    HORIZON_COLUMN,
    ISSUE_TIME_COLUMN,
    TARGET_TIME_COLUMN,
    build_direct_dataset,
    issue_index_for_targets,
    target_time_feature_names,
)
from cloudcast.features.lags import build_issue_features
from tests.helpers import make_features_config, make_site, synthetic_hourly_table


def _setup():
    table = synthetic_hourly_table()
    config = make_features_config()
    site = make_site()
    issue, _ = build_issue_features(table, config, site)
    return table, config, site, issue


def test_dataset_has_one_row_per_issue_and_horizon() -> None:
    table, config, site, issue = _setup()
    chosen_issue = issue.index[:-25]
    dataset = build_direct_dataset(
        issue,
        table,
        config,
        site,
        [1, 3, 24],
        issue_index=chosen_issue,
        targets=["cloud_cover"],
    )
    assert len(dataset.frame) == len(chosen_issue) * 3
    assert (
        (dataset.frame[TARGET_TIME_COLUMN] - dataset.frame[ISSUE_TIME_COLUMN])
        .dt.total_seconds()
        .div(3600)
        .eq(dataset.frame[HORIZON_COLUMN])
        .all()
    )
    assert set(dataset.horizons) == {1, 3, 24}
    assert HORIZON_COLUMN in dataset.feature_names


def test_dataset_labels_are_the_target_at_target_time() -> None:
    table, config, site, issue = _setup()
    dataset = build_direct_dataset(
        issue,
        table,
        config,
        site,
        [3],
        issue_index=issue.index[:50],
        targets=["cloud_cover"],
    )
    row = dataset.frame.iloc[10]
    expected = table["cloud_cover"].loc[row[TARGET_TIME_COLUMN]]
    assert row["y_cloud_cover"] == pytest.approx(expected)


def test_target_time_features_are_deterministic() -> None:
    """Target-time features depend only on timestamps, never on the weather values."""
    table, config, site, issue = _setup()
    changed = table.copy()
    changed.loc[:, :] = -999.0
    issue_changed, _ = build_issue_features(changed, config, site)
    a = build_direct_dataset(
        issue, table, config, site, [1, 24], issue_index=issue.index[:30], targets=["cloud_cover"]
    )
    b = build_direct_dataset(
        issue_changed,
        changed,
        config,
        site,
        [1, 24],
        issue_index=issue.index[:30],
        targets=["cloud_cover"],
    )
    target_columns = target_time_feature_names(config)
    pd.testing.assert_frame_equal(
        a.frame[target_columns], b.frame[target_columns], check_dtype=False
    )
    assert not a.frame[list(issue.columns)].equals(b.frame[list(issue.columns)])


def test_only_deterministic_target_features_are_added() -> None:
    table, config, site, issue = _setup()
    dataset = build_direct_dataset(
        issue, table, config, site, [1], issue_index=issue.index[:20], targets=["cloud_cover"]
    )
    target_names = {name for name in dataset.feature_names if name.startswith("target_")}
    assert target_names == set(target_time_feature_names(config))
    forbidden = {
        "cloud_cover",
        "sunshine_duration",
        "shortwave_radiation",
        "weather_code",
        "precipitation",
    }
    assert not (target_names & forbidden)


def test_dataset_feature_order_is_stable() -> None:
    table, config, site, issue = _setup()
    a = build_direct_dataset(
        issue, table, config, site, [1, 2], issue_index=issue.index[:20], targets=["cloud_cover"]
    )
    b = build_direct_dataset(
        issue, table, config, site, [1, 2], issue_index=issue.index[:20], targets=["cloud_cover"]
    )
    assert a.feature_names == b.feature_names
    assert list(a.X().columns) == list(a.feature_names)


def test_issue_index_for_targets_is_causal() -> None:
    index = pd.date_range("2021-01-01", periods=100, freq="h", tz="UTC")
    target = index[50:60]
    issue = issue_index_for_targets(target, 6, index)
    assert (issue == (target - pd.Timedelta(hours=6))).all()
    assert (issue <= target.max() - pd.Timedelta(hours=6)).all()


def test_dataset_rejects_bad_horizons() -> None:
    table, config, site, issue = _setup()
    with pytest.raises(ValueError, match="positive hours"):
        build_direct_dataset(issue, table, config, site, [0])
    with pytest.raises(ValueError, match="positive hours"):
        build_direct_dataset(issue, table, config, site, [])


def test_dataset_drops_rows_without_any_label() -> None:
    table, config, site, issue = _setup()
    dataset = build_direct_dataset(
        issue, table, config, site, [24], issue_index=issue.index[-30:], targets=["cloud_cover"]
    )
    # The last 24 target timestamps fall outside the table; only rows with a
    # finite label survive.
    assert dataset.frame["y_cloud_cover"].notna().all()
    assert 0 < len(dataset.frame) < 30


def test_dataset_rejects_unknown_targets() -> None:
    table, config, site, issue = _setup()
    with pytest.raises(ValueError, match="requested targets"):
        build_direct_dataset(
            issue, table, config, site, [1], issue_index=issue.index[:5], targets=["bogus"]
        )
