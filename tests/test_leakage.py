"""Leakage guard used by feature tests and the feature builder."""

from __future__ import annotations

import pytest

from cloudcast.utils.leakage import (
    LeakageError,
    assert_no_forbidden_features,
    forbidden_features,
)


@pytest.mark.parametrize(
    "names",
    [
        ["cloud_cover", "relative_humidity_2m"],
        ["sunshine_duration"],
        ["shortwave_radiation", "temperature_2m"],
        ["weather_code"],
        ["precipitation"],
        ["cloud_cover_low_spread"],
    ],
)
def test_forbidden_columns_are_detected(names: list[str]) -> None:
    assert forbidden_features(names)


def test_safe_deterministic_columns_pass() -> None:
    assert forbidden_features(["terrestrial_radiation", "is_day", "temperature_2m"]) == []
    assert_no_forbidden_features(["is_day", "wind_speed_10m"])


def test_assertion_names_the_offending_columns() -> None:
    with pytest.raises(LeakageError, match="cloud_cover"):
        assert_no_forbidden_features(["temperature_2m", "cloud_cover"])
