"""Causal lag/rolling features and the issue-time table (TASKS.md T4.2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cloudcast.features.lags import build_issue_features, lag_frame, rolling_frame
from tests.helpers import make_features_config, make_site, synthetic_hourly_table


def test_lag_frame_reads_past_values() -> None:
    index = pd.date_range("2021-01-01", periods=10, freq="h", tz="UTC")
    series = pd.Series(np.arange(10, dtype=float), index=index, name="x")
    frame = lag_frame(series, [1, 3])
    assert frame["x_lag_1h"].iloc[3] == series.iloc[2]
    assert frame["x_lag_3h"].iloc[7] == series.iloc[4]
    assert frame["x_lag_1h"].iloc[0] != frame["x_lag_1h"].iloc[0]  # NaN


def test_rolling_frame_matches_pandas() -> None:
    index = pd.date_range("2021-01-01", periods=20, freq="h", tz="UTC")
    series = pd.Series(np.arange(20, dtype=float), index=index, name="x")
    frame = rolling_frame(series, [3], ["mean", "std"])
    expected = series.rolling(3, min_periods=1).mean()
    assert np.allclose(frame["x_roll_mean_3h"].to_numpy(), expected.to_numpy())
    assert frame["x_roll_std_3h"].iloc[-1] > 0


def test_lags_and_windows_reject_bad_values() -> None:
    index = pd.date_range("2021-01-01", periods=5, freq="h", tz="UTC")
    series = pd.Series(np.arange(5, dtype=float), index=index, name="x")
    with pytest.raises(ValueError, match=">= 1"):
        lag_frame(series, [0])
    with pytest.raises(ValueError, match=">= 1"):
        rolling_frame(series, [0])
    with pytest.raises(ValueError, match="unknown rolling"):
        rolling_frame(series, [3], ["bogus"])


def test_issue_features_are_strictly_causal() -> None:
    """Changing values after t0 must not change any feature at t0."""
    table = synthetic_hourly_table()
    config = make_features_config()
    site = make_site()
    t0 = table.index[100]

    baseline, _ = build_issue_features(table, config, site)
    changed = table.copy()
    changed.loc[changed.index > t0, :] = 1_000_000.0
    after, _ = build_issue_features(changed, config, site)

    pd.testing.assert_series_equal(baseline.loc[t0], after.loc[t0], check_names=False)
    # And a later row *does* see the changed past.
    assert not after.loc[table.index[101]].equals(baseline.loc[table.index[101]])


def test_issue_feature_groups_and_names() -> None:
    table = synthetic_hourly_table()
    config = make_features_config()
    frame, groups = build_issue_features(table, config, make_site())
    assert set(groups) == set(frame.columns)
    assert "cloud_cover_lag_0h" in frame.columns
    assert "cloud_cover_lag_24h" in frame.columns
    assert "cloud_cover_roll_mean_3h" in frame.columns
    assert "dew_point_depression" in frame.columns
    assert "wind_u_10m" in frame.columns
    assert "pressure_msl_tendency_3h" in frame.columns
    assert "precipitation_now" in frame.columns
    assert "sunshine_duration_now" in frame.columns
    assert "issue_hour_sin" in frame.columns
    assert groups["precipitation_now"] == "precip"
    assert groups["issue_hour_sin"] == "calendar"


def test_issue_features_respect_disabled_groups() -> None:
    table = synthetic_hourly_table()
    config = make_features_config()
    frame, groups = build_issue_features(
        table, config, make_site(), feature_groups={"thermo": False, "precip": False}
    )
    assert "thermo" not in set(groups.values())
    assert "precip" not in set(groups.values())
    assert not any("precipitation" in name for name in frame.columns)


def test_issue_features_reject_unknown_group() -> None:
    with pytest.raises(ValueError, match="unknown feature group"):
        build_issue_features(
            synthetic_hourly_table(),
            make_features_config(),
            make_site(),
            feature_groups={"bogus": False},
        )


def test_issue_features_reject_unsorted_index() -> None:
    table = synthetic_hourly_table().iloc[::-1]
    with pytest.raises(ValueError, match="sorted"):
        build_issue_features(table, make_features_config(), make_site())
