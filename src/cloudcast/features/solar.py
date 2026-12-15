"""NOAA solar-position approximation (deterministic at any lead time).

Inputs are UTC timestamps and site facts (latitude, longitude in degrees).
Outputs are solar zenith/elevation in degrees, a day/night flag and
extraterrestrial horizontal radiation in W/m². The approximation follows the
NOAA Solar Calculator equations (accurate to a few hundredths of a degree for
the years used here), so no third-party astronomy package is required.

This module is safe at the target time ``t0 + h``: it only uses timestamps and
site geometry, never observed weather (DATA_SPEC.md §5).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Solar constant and the Earth-Sun distance correction (Spencer 1971).
SOLAR_CONSTANT_W_M2 = 1361.1


def as_utc(index: pd.DatetimeIndex | pd.Index) -> pd.DatetimeIndex:
    """Return ``index`` as a UTC ``DatetimeIndex`` (naive input is taken as UTC)."""
    idx = pd.DatetimeIndex(index)
    if idx.tz is None:
        return idx.tz_localize("UTC")
    return idx.tz_convert("UTC")


@dataclass(frozen=True)
class SolarPosition:
    """Solar geometry for an array of UTC timestamps (degrees, W/m²)."""

    zenith_deg: np.ndarray
    elevation_deg: np.ndarray
    cos_zenith: np.ndarray
    is_day: np.ndarray
    terrestrial_radiation: np.ndarray


def solar_position_values(
    index: pd.DatetimeIndex | pd.Index,
    latitude_deg: float,
    longitude_deg: float,
) -> SolarPosition:
    """Vectorised NOAA solar position for UTC timestamps."""
    if not -90.0 <= latitude_deg <= 90.0:
        raise ValueError(f"latitude must be in [-90, 90], got {latitude_deg}")
    if not -180.0 <= longitude_deg <= 180.0:
        raise ValueError(f"longitude must be in [-180, 180], got {longitude_deg}")

    idx = as_utc(index)
    day = idx.dayofyear.to_numpy(dtype=float)
    hour = (
        idx.hour.to_numpy(dtype=float)
        + idx.minute.to_numpy(dtype=float) / 60.0
        + idx.second.to_numpy(dtype=float) / 3600.0
    )

    # Fractional year (radians) and equation of time (minutes).
    gamma = 2.0 * np.pi / 365.0 * (day - 1.0 + (hour - 12.0) / 24.0)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2.0 * gamma)
        - 0.040849 * np.sin(2.0 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2.0 * gamma)
        + 0.000907 * np.sin(2.0 * gamma)
        - 0.002697 * np.cos(3.0 * gamma)
        + 0.00148 * np.sin(3.0 * gamma)
    )

    # True solar time (minutes) and hour angle (radians).
    time_offset = eqtime + 4.0 * longitude_deg
    true_solar_time = hour * 60.0 + time_offset
    hour_angle = np.deg2rad(true_solar_time / 4.0 - 180.0)

    lat = np.deg2rad(latitude_deg)
    cos_zenith = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(hour_angle)
    cos_zenith = np.clip(cos_zenith, -1.0, 1.0)
    zenith = np.rad2deg(np.arccos(cos_zenith))
    elevation = 90.0 - zenith

    eccentricity = 1.0 + 0.033 * np.cos(2.0 * np.pi * day / 365.0)
    terrestrial = SOLAR_CONSTANT_W_M2 * eccentricity * np.maximum(cos_zenith, 0.0)

    return SolarPosition(
        zenith_deg=zenith,
        elevation_deg=elevation,
        cos_zenith=cos_zenith,
        is_day=(elevation > 0.0),
        terrestrial_radiation=terrestrial,
    )


def solar_position(
    index: pd.DatetimeIndex | pd.Index,
    latitude_deg: float,
    longitude_deg: float,
    *,
    prefix: str = "",
) -> pd.DataFrame:
    """Solar features as a DataFrame indexed by the original UTC timestamps.

    Columns (``prefix`` prepended): ``solar_zenith_deg``, ``solar_elevation_deg``,
    ``cos_zenith``, ``is_day`` (bool) and ``terrestrial_radiation`` (W/m²).
    """
    values = solar_position_values(index, latitude_deg, longitude_deg)
    return pd.DataFrame(
        {
            f"{prefix}solar_zenith_deg": values.zenith_deg,
            f"{prefix}solar_elevation_deg": values.elevation_deg,
            f"{prefix}cos_zenith": values.cos_zenith,
            f"{prefix}is_day": values.is_day,
            f"{prefix}terrestrial_radiation": values.terrestrial_radiation,
        },
        index=as_utc(index),
    )
