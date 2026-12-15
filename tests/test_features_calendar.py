"""Calendar + solar features (TASKS.md T4.1)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cloudcast.features.calendar import (
    calendar_features,
    fixed_utc_offset_hours,
    local_clock,
)
from cloudcast.features.solar import solar_position, solar_position_values


def test_fixed_offset_reads_iana_offset() -> None:
    assert fixed_utc_offset_hours("Etc/UTC") == 0.0
    assert fixed_utc_offset_hours("Etc/GMT-8") == 8.0
    assert fixed_utc_offset_hours("Etc/GMT+5") == -5.0


def test_fixed_offset_auto_uses_longitude() -> None:
    assert fixed_utc_offset_hours("auto", 120.0) == 8.0
    assert fixed_utc_offset_hours(None, -75.0) == -5.0
    assert fixed_utc_offset_hours(None, None) == 0.0


def test_local_clock_shifts_utc_by_fixed_offset() -> None:
    index = pd.DatetimeIndex(["2021-01-01 00:00", "2021-01-01 12:00"], tz="UTC")
    local = local_clock(index, 8.0)
    assert local[0].hour == 8
    assert local[1].hour == 20
    assert local.tz is None


def test_calendar_hour_cycle_at_utc_offset_zero() -> None:
    index = pd.DatetimeIndex(["2021-06-21 00:00", "2021-06-21 12:00"], tz="UTC")
    frame = calendar_features(index, 0.0)
    assert np.allclose(frame["hour_sin"].to_numpy(), [0.0, 0.0], atol=1e-12)
    assert np.allclose(frame["hour_cos"].to_numpy(), [1.0, -1.0], atol=1e-12)
    assert frame["month"].tolist() == [6, 6]
    assert frame.index.equals(index)


def test_solar_equinox_and_solstice() -> None:
    equinox = solar_position_values(pd.DatetimeIndex(["2020-03-20 12:00"], tz="UTC"), 0.0, 0.0)
    assert float(equinox.elevation_deg[0]) > 85.0
    assert bool(equinox.is_day[0])

    solstice = solar_position_values(pd.DatetimeIndex(["2020-06-21 12:00"], tz="UTC"), 0.0, 0.0)
    assert 64.0 < float(solstice.elevation_deg[0]) < 69.0

    northern = solar_position_values(pd.DatetimeIndex(["2020-06-21 12:00"], tz="UTC"), 45.0, 0.0)
    assert 66.0 < float(northern.elevation_deg[0]) < 71.0


def test_solar_night_has_no_radiation() -> None:
    night = solar_position_values(pd.DatetimeIndex(["2020-06-21 00:00"], tz="UTC"), 0.0, 0.0)
    assert float(night.elevation_deg[0]) < 0.0
    assert not bool(night.is_day[0])
    assert float(night.terrestrial_radiation[0]) == 0.0


def test_solar_position_columns_and_index() -> None:
    index = pd.DatetimeIndex(["2021-01-01 06:00", "2021-01-01 18:00"], tz="UTC")
    frame = solar_position(index, 0.0, 0.0, prefix="target_")
    assert frame.index.equals(index)
    assert {
        "target_solar_zenith_deg",
        "target_solar_elevation_deg",
        "target_cos_zenith",
        "target_is_day",
        "target_terrestrial_radiation",
    } <= set(frame.columns)


def test_solar_rejects_bad_coordinates() -> None:
    index = pd.DatetimeIndex(["2021-01-01"], tz="UTC")
    with pytest.raises(ValueError, match="latitude"):
        solar_position_values(index, 91.0, 0.0)
    with pytest.raises(ValueError, match="longitude"):
        solar_position_values(index, 0.0, 181.0)
