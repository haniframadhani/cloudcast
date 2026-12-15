"""Values and writers shared by the test modules."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cloudcast.utils.config import FEATURE_GROUPS, FeaturesConfig, SiteConfig

VALID_SITE = {
    "site_id": "test_site",
    "latitude": 12.34,
    "longitude": 56.78,
    "elevation_m": 100.0,
    "timezone": "Etc/UTC",
    "start_date": "2026-11-18",
    "end_date": "2026-11-19",
    "models": ["era5"],
    "hourly": "ml_core",
    "daily": [],
    "layout": "per_model",
}


def write_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def make_site(**overrides) -> SiteConfig:
    """A generic site (no real location facts) for feature tests."""
    values = {
        "site_id": "test_site",
        "latitude": 12.34,
        "longitude": 56.78,
        "elevation_m": 100.0,
        "timezone": "Etc/UTC",
        "start_date": date(2020, 1, 1),
        "end_date": date(2020, 12, 31),
        "models": ("era5",),
        "hourly": ("ml_core",),
        "daily": (),
        "layout": "per_model",
        "output_dir": "data/{site_id}/raw/api",
    }
    values.update(overrides)
    return SiteConfig(**values)


def make_features_config(**overrides) -> FeaturesConfig:
    """A small but complete feature config for pure-function tests."""
    values = {
        "targets": (
            "cloud_cover",
            "cloud_cover_low",
            "cloud_cover_mid",
            "cloud_cover_high",
        ),
        "horizons_h": (1, 3, 24),
        "lags_h": (1, 2, 24),
        "rolling_windows_h": (3,),
        "rolling_stats": ("mean", "std"),
        "exogenous_lags_h": (1, 3),
        "feature_groups": {name: True for name in FEATURE_GROUPS},
    }
    values.update(overrides)
    return FeaturesConfig(**values)


def synthetic_hourly_table(hours: int = 24 * 12, seed: int = 0) -> pd.DataFrame:
    """A small hourly UTC table with cloud targets and a few drivers."""
    index = pd.date_range("2020-01-01", periods=hours, freq="h", tz="UTC", name="time_utc")
    rng = np.random.default_rng(seed)
    data = {
        "cloud_cover": rng.uniform(0, 100, hours),
        "cloud_cover_low": rng.uniform(0, 100, hours),
        "cloud_cover_mid": rng.uniform(0, 100, hours),
        "cloud_cover_high": rng.uniform(0, 100, hours),
        "temperature_2m": rng.normal(25, 3, hours),
        "dew_point_2m": rng.normal(20, 3, hours),
        "relative_humidity_2m": rng.uniform(40, 100, hours),
        "pressure_msl": rng.normal(1010, 5, hours),
        "surface_pressure": rng.normal(1000, 5, hours),
        "wind_speed_10m": rng.uniform(0, 20, hours),
        "wind_direction_10m": rng.uniform(0, 360, hours),
        "wind_speed_100m": rng.uniform(0, 25, hours),
        "wind_direction_100m": rng.uniform(0, 360, hours),
        "wind_gusts_10m": rng.uniform(0, 30, hours),
        "total_column_integrated_water_vapour": rng.uniform(20, 60, hours),
        "boundary_layer_height": rng.uniform(200, 1500, hours),
        "precipitation": rng.uniform(0, 2, hours),
        "rain": rng.uniform(0, 2, hours),
        "shortwave_radiation": rng.uniform(0, 800, hours),
        "direct_radiation": rng.uniform(0, 600, hours),
        "diffuse_radiation": rng.uniform(0, 300, hours),
        "direct_normal_irradiance": rng.uniform(0, 700, hours),
        "sunshine_duration": rng.uniform(0, 3600, hours),
        "weather_code": rng.integers(0, 4, hours),
    }
    return pd.DataFrame(data, index=index)
