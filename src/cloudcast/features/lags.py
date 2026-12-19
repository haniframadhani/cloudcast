"""Causal lag/rolling features and the issue-time feature table (TASKS.md T4.2).

A row of the issue-time table describes what is known at ``t0`` for one
forecast issue. Every feature is a lag, a trailing rolling statistic ending at
``t0``, a value at ``t0`` or a deterministic calendar feature. Nothing reads a
timestamp later than ``t0`` (AGENTS.md rule 1).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from cloudcast.features.calendar import calendar_features, fixed_utc_offset_hours
from cloudcast.features.solar import as_utc
from cloudcast.utils.config import FeaturesConfig, SiteConfig

TARGETS = ("cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high")

THERMO_VARIABLES = (
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "apparent_temperature",
    "wet_bulb_temperature_2m",
    "vapour_pressure_deficit",
)
PRESSURE_VARIABLES = ("pressure_msl", "surface_pressure")
WIND_VARIABLES = ("wind_speed_10m", "wind_speed_100m", "wind_gusts_10m")
WIND_COMPONENTS = (
    ("wind_speed_10m", "wind_direction_10m", "10m"),
    ("wind_speed_100m", "wind_direction_100m", "100m"),
)
MOISTURE_VARIABLES = (
    "total_column_integrated_water_vapour",
    "boundary_layer_height",
    "et0_fao_evapotranspiration",
    "soil_temperature_0_to_7cm",
    "soil_moisture_0_to_7cm",
)
PRECIP_VARIABLES = ("precipitation", "rain")
RADIATION_VARIABLES = (
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "direct_normal_irradiance",
    "sunshine_duration",
    # weather_code is a cloud/precip diagnostic; allowed only at <= t0.
    "weather_code",
)

# A small set of slow drivers whose recent trajectory is informative. These are
# lagged at issue time (never at the target time).
EXOGENOUS_LAG_VARIABLES = (
    "temperature_2m",
    "relative_humidity_2m",
    "pressure_msl",
    "wind_speed_10m",
    "total_column_integrated_water_vapour",
)

GROUP_VARIABLES: dict[str, tuple[str, ...]] = {
    "thermo": THERMO_VARIABLES,
    "pressure": PRESSURE_VARIABLES,
    "wind": WIND_VARIABLES,
    "moisture": MOISTURE_VARIABLES,
    "precip": PRECIP_VARIABLES,
    "radiation": RADIATION_VARIABLES,
}


def _base_name(series: pd.Series) -> str:
    return str(series.name or "value")


def lag_frame(
    series: pd.Series,
    lags: Iterable[int],
    *,
    name: str | None = None,
    suffix: str = "h",
) -> pd.DataFrame:
    """Trailing lags of ``series`` (``lag_1`` = value one hour before the index)."""
    base = name or _base_name(series)
    out = {}
    for lag in lags:
        if int(lag) < 1:
            raise ValueError(f"lags must be >= 1 hour, got {lag}")
        out[f"{base}_lag_{int(lag)}{suffix}"] = series.shift(int(lag))
    return pd.DataFrame(out, index=series.index)


def rolling_frame(
    series: pd.Series,
    windows: Iterable[int],
    stats: Iterable[str] = ("mean", "std"),
    *,
    name: str | None = None,
) -> pd.DataFrame:
    """Trailing rolling statistics ending at each timestamp (inclusive)."""
    base = name or _base_name(series)
    out = {}
    for window in windows:
        if int(window) < 1:
            raise ValueError(f"rolling windows must be >= 1 hour, got {window}")
        rolling = series.rolling(int(window), min_periods=max(1, int(window) // 2))
        for stat in stats:
            if not hasattr(rolling, stat):
                raise ValueError(f"unknown rolling statistic {stat!r}")
            out[f"{base}_roll_{stat}_{int(window)}h"] = getattr(rolling, stat)()
    return pd.DataFrame(out, index=series.index)


def _put(
    columns: dict[str, pd.Series],
    groups: dict[str, str],
    name: str,
    values: pd.Series,
    group: str,
) -> None:
    if name in columns:
        raise ValueError(f"duplicate feature name {name!r}")
    columns[name] = values
    groups[name] = group


def build_issue_features(
    table: pd.DataFrame,
    config: FeaturesConfig,
    site: SiteConfig,
    *,
    feature_groups: dict[str, bool] | None = None,
    climate_features: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Build one row per issue time ``t0`` with fully causal features.

    ``table`` is the cleaned hourly UTC table (index = ``time_utc``). Returns the
    feature frame and a mapping ``feature name -> feature group`` (used for
    ablations and the experiment log). Missing raw columns are skipped, so the
    same code works with a reduced variable preset.

    ``climate_features`` is an optional causal frame indexed by issue time (UTC)
    produced by :mod:`cloudcast.data.climate`; columns already respect each
    record's release timestamp, so they are copied as-is when the ``climate``
    group is enabled.
    """
    index = as_utc(table.index)
    if not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("table index must be unique and sorted (hourly UTC)")
    if not index.equals(table.index):
        table = table.copy()
        table.index = index

    enabled = dict(config.feature_groups)
    if feature_groups:
        unknown = sorted(set(feature_groups) - set(enabled))
        if unknown:
            raise ValueError(f"unknown feature group(s): {unknown}")
        enabled.update({name: bool(flag) for name, flag in feature_groups.items()})

    offset_hours = fixed_utc_offset_hours(site.timezone, site.longitude)
    columns: dict[str, pd.Series] = {}
    groups: dict[str, str] = {}

    if enabled["cloud_history"]:
        for target in config.targets:
            if target not in table.columns:
                continue
            series = table[target].astype("float64")
            _put(columns, groups, f"{target}_lag_0h", series, "cloud_history")
            for lag in config.lags_h:
                _put(
                    columns,
                    groups,
                    f"{target}_lag_{lag}h",
                    series.shift(lag),
                    "cloud_history",
                )
            for window in config.rolling_windows_h:
                rolling = series.rolling(window, min_periods=max(1, window // 2))
                for stat in config.rolling_stats:
                    if not hasattr(rolling, stat):
                        raise ValueError(f"unknown rolling statistic {stat!r}")
                    _put(
                        columns,
                        groups,
                        f"{target}_roll_{stat}_{window}h",
                        getattr(rolling, stat)(),
                        "cloud_history",
                    )

    # Current values of the exogenous drivers (at t0, never at the target time).
    for group, variables in GROUP_VARIABLES.items():
        if not enabled[group]:
            continue
        for variable in variables:
            if variable in table.columns:
                _put(columns, groups, f"{variable}_now", table[variable], group)

    if enabled["thermo"] and {"temperature_2m", "dew_point_2m"} <= set(table.columns):
        _put(
            columns,
            groups,
            "dew_point_depression",
            table["temperature_2m"] - table["dew_point_2m"],
            "thermo",
        )

    if enabled["pressure"] and "pressure_msl" in table.columns:
        pressure = table["pressure_msl"]
        for lag in (3, 6, 24):
            _put(
                columns,
                groups,
                f"pressure_msl_tendency_{lag}h",
                pressure - pressure.shift(lag),
                "pressure",
            )

    if enabled["wind"]:
        for speed_col, direction_col, label in WIND_COMPONENTS:
            if speed_col not in table.columns or direction_col not in table.columns:
                continue
            radians = np.deg2rad(table[direction_col].to_numpy(dtype=float))
            speed = table[speed_col].to_numpy(dtype=float)
            # Meteorological direction is where the wind comes from.
            _put(columns, groups, f"wind_u_{label}", -speed * np.sin(radians), "wind")
            _put(columns, groups, f"wind_v_{label}", -speed * np.cos(radians), "wind")

    if config.exogenous_lags_h:
        for variable in EXOGENOUS_LAG_VARIABLES:
            if variable not in table.columns:
                continue
            group = next(
                (name for name, variables in GROUP_VARIABLES.items() if variable in variables),
                "moisture",
            )
            if not enabled[group]:
                continue
            for lag in config.exogenous_lags_h:
                _put(
                    columns,
                    groups,
                    f"{variable}_lag_{lag}h",
                    table[variable].shift(lag),
                    group,
                )

    if enabled["calendar"]:
        calendar = calendar_features(index, offset_hours, prefix="issue_")
        for name in calendar.columns:
            _put(columns, groups, name, calendar[name], "calendar")

    if enabled["climate"] and climate_features is not None and not climate_features.empty:
        climate = climate_features.copy()
        climate.index = as_utc(climate.index)
        if climate.index.has_duplicates:
            raise ValueError("climate_features index must be unique")
        climate = climate.reindex(index)
        for name in climate.columns:
            _put(columns, groups, str(name), climate[name].astype("float64"), "climate")

    if not columns:
        raise ValueError("no features were built; check the table columns and feature groups")

    frame = pd.DataFrame(columns, index=index)
    frame.index.name = "time_utc"
    frame = frame.astype("float32")
    return frame, groups
