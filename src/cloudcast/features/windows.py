"""Windowed sequence dataset with train-only normalisation (TASKS.md T5.1).

One sample is one forecast issue time ``t0``:

* input window ``x`` covers the last ``window_h`` hours ending at and including
  ``t0`` (never a timestamp after ``t0``), shape ``(window_h, channels)``;
* target-time features ``tf`` are deterministic calendar/solar geometry at
  ``t0 + h`` for each horizon ``h``, shape ``(horizons, target_features)``;
* labels ``y`` are the observed cloud-cover targets at ``t0 + h``, shape
  ``(targets, horizons)``, with a boolean ``mask`` for valid in-split labels.

Normalisation statistics are fitted on the train split only and stored in the
model bundle. The dataset is importable without PyTorch (it duck-types a
PyTorch map-style ``Dataset`` for ``DataLoader``).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cloudcast.features.calendar import calendar_features, fixed_utc_offset_hours
from cloudcast.features.dataset import target_time_feature_names
from cloudcast.features.lags import GROUP_VARIABLES, WIND_COMPONENTS
from cloudcast.features.solar import as_utc, solar_position
from cloudcast.models.split import Split
from cloudcast.utils.config import FeaturesConfig, SiteConfig

SCALER_KIND = "standardise+mean-impute"


def _enabled(config: FeaturesConfig, overrides: dict[str, bool] | None) -> dict[str, bool]:
    enabled = dict(config.feature_groups)
    if overrides:
        unknown = sorted(set(overrides) - set(enabled))
        if unknown:
            raise ValueError(f"unknown feature group(s): {unknown}")
        enabled.update({key: bool(value) for key, value in overrides.items()})
    return enabled


def build_sequence_channels(
    table: pd.DataFrame,
    config: FeaturesConfig,
    site: SiteConfig,
    *,
    feature_groups: dict[str, bool] | None = None,
    climate_features: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Build per-timestamp sequence channels from allowed historical variables.

    Every channel at timestamp ``t`` is either an observed variable at ``t`` or
    deterministic calendar/solar geometry at ``t``. A sequence window ending at
    ``t0`` therefore only reads times ``<= t0`` (DATA_SPEC.md §5).
    ``climate_features`` is an optional causal frame aligned to timestamps (its
    values are only visible from each record's release time onward).
    """
    index = as_utc(table.index)
    if not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("table index must be unique and sorted (hourly UTC)")
    if not index.equals(table.index):
        table = table.copy()
        table.index = index

    enabled = _enabled(config, feature_groups)
    columns: dict[str, pd.Series] = {}
    groups: dict[str, str] = {}

    def put(name: str, values: pd.Series, group: str) -> None:
        if name in columns:
            raise ValueError(f"duplicate channel name {name!r}")
        columns[name] = values.astype("float64")
        groups[name] = group

    if enabled["cloud_history"]:
        for target in config.targets:
            if target in table.columns:
                put(target, table[target], "cloud_history")

    for group, variables in GROUP_VARIABLES.items():
        if not enabled[group]:
            continue
        for variable in variables:
            if variable in table.columns:
                put(variable, table[variable], group)

    if enabled["thermo"] and {"temperature_2m", "dew_point_2m"} <= set(table.columns):
        put(
            "dew_point_depression",
            table["temperature_2m"] - table["dew_point_2m"],
            "thermo",
        )

    if enabled["wind"]:
        for speed_col, direction_col, label in WIND_COMPONENTS:
            if speed_col not in table.columns or direction_col not in table.columns:
                continue
            radians = np.deg2rad(table[direction_col].to_numpy(dtype=float))
            speed = table[speed_col].to_numpy(dtype=float)
            put(
                f"wind_u_{label}",
                pd.Series(-speed * np.sin(radians), index=index),
                "wind",
            )
            put(
                f"wind_v_{label}",
                pd.Series(-speed * np.cos(radians), index=index),
                "wind",
            )

    offset_hours = fixed_utc_offset_hours(site.timezone, site.longitude)
    if enabled["calendar"]:
        calendar = calendar_features(index, offset_hours, prefix="issue_")
        for name in calendar.columns:
            put(name, calendar[name], "calendar")

    if enabled["solar"]:
        solar = solar_position(index, site.latitude, site.longitude, prefix="issue_")
        for name in solar.columns:
            put(name, solar[name], "solar")

    if enabled["climate"] and climate_features is not None and not climate_features.empty:
        climate = climate_features.copy()
        climate.index = as_utc(climate.index)
        if climate.index.has_duplicates:
            raise ValueError("climate_features index must be unique")
        climate = climate.reindex(index)
        for name in climate.columns:
            put(str(name), climate[name], "climate")

    if not columns:
        raise ValueError("no sequence channels were built; check the table columns and groups")
    frame = pd.DataFrame(columns, index=index).astype("float32")
    frame.index.name = "time_utc"
    return frame, groups


def build_target_features(
    index: pd.DatetimeIndex,
    config: FeaturesConfig,
    site: SiteConfig,
    *,
    feature_groups: dict[str, bool] | None = None,
) -> pd.DataFrame:
    """Deterministic calendar/solar features at each target timestamp only."""
    enabled = _enabled(config, feature_groups)
    idx = as_utc(index)
    offset_hours = fixed_utc_offset_hours(site.timezone, site.longitude)
    frames: list[pd.DataFrame] = []
    if enabled["calendar"]:
        frames.append(calendar_features(idx, offset_hours, prefix="target_"))
    if enabled["solar"]:
        frames.append(solar_position(idx, site.latitude, site.longitude, prefix="target_"))
    names = target_time_feature_names(config, feature_groups)
    if not frames:
        return pd.DataFrame(index=idx, columns=[], dtype="float32")
    frame = pd.concat(frames, axis=1)
    return frame[names].astype("float32")


@dataclass(frozen=True)
class WindowScaler:
    """Per-channel standardisation statistics fitted on the train split only."""

    channel_names: tuple[str, ...]
    impute: tuple[float, ...]
    mean: tuple[float, ...]
    scale: tuple[float, ...]

    def transform(self, matrix: np.ndarray) -> np.ndarray:
        """Impute NaNs with the train mean and standardise ``(rows, channels)``."""
        values = np.asarray(matrix, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != len(self.channel_names):
            raise ValueError(
                f"expected matrix with {len(self.channel_names)} channels, got {values.shape}"
            )
        mean = np.asarray(self.mean, dtype=np.float32)
        scale = np.asarray(self.scale, dtype=np.float32)
        impute = np.asarray(self.impute, dtype=np.float32)
        valid = np.isfinite(values)
        filled = np.where(valid, values, impute[None, :])
        return ((filled - mean[None, :]) / scale[None, :]).astype(np.float32)

    def payload(self) -> dict[str, Any]:
        return {
            "kind": SCALER_KIND,
            "channel_names": list(self.channel_names),
            "impute": list(self.impute),
            "mean": list(self.mean),
            "scale": list(self.scale),
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> WindowScaler:
        if payload.get("kind") != SCALER_KIND:
            raise ValueError(f"unsupported scaler kind {payload.get('kind')!r}")
        channels = tuple(str(name) for name in payload["channel_names"])
        arrays = {
            key: tuple(float(value) for value in payload[key])
            for key in ("impute", "mean", "scale")
        }
        if any(len(values) != len(channels) for values in arrays.values()):
            raise ValueError("scaler arrays must match channel_names")
        if any(not np.isfinite(value) or value == 0.0 for value in arrays["scale"]):
            raise ValueError("scaler scale values must be finite and non-zero")
        return cls(channel_names=channels, **arrays)

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.write_text(
            json.dumps(self.payload(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return path

    @classmethod
    def load(cls, path: Path) -> WindowScaler:
        return cls.from_payload(json.loads(Path(path).read_text(encoding="utf-8")))


def fit_window_scaler(channel_frame: pd.DataFrame, train_index: pd.Index) -> WindowScaler:
    """Fit impute/mean/scale on the train rows of ``channel_frame`` only."""
    if not isinstance(channel_frame, pd.DataFrame):
        raise TypeError("channel_frame must be a DataFrame")
    selected = channel_frame.reindex(train_index)
    if len(selected) == 0:
        raise ValueError("train_index has no rows in the channel table")
    values = selected.to_numpy(dtype=np.float64, copy=True)
    valid = np.isfinite(values)
    counts = valid.sum(axis=0)
    sums = np.where(valid, values, 0.0).sum(axis=0)
    impute = np.divide(sums, counts, out=np.zeros(values.shape[1]), where=counts > 0)
    filled = np.where(valid, values, impute[None, :])
    variance = np.divide(
        ((filled - impute[None, :]) ** 2).sum(axis=0),
        counts,
        out=np.zeros(values.shape[1]),
        where=counts > 0,
    )
    scale = np.sqrt(np.maximum(variance, 0.0))
    scale = np.where((scale > 1e-6) & np.isfinite(scale), scale, 1.0)
    return WindowScaler(
        channel_names=tuple(str(name) for name in channel_frame.columns),
        impute=tuple(float(value) for value in impute),
        mean=tuple(float(value) for value in impute),
        scale=tuple(float(value) for value in scale),
    )


class WindowedDataset:
    """Map-style dataset of causal sequence windows (works as a torch Dataset).

    Each item is ``(x, target_features, y, mask)`` with float32 arrays and a
    boolean mask; ``mask[k, j]`` is true when target ``k`` at horizon ``j`` has a
    finite observed label inside the requested split.
    """

    def __init__(
        self,
        channels: np.ndarray,
        target_values: np.ndarray,
        target_features: np.ndarray,
        issue_positions: np.ndarray,
        horizons: Iterable[int],
        window_h: int,
        *,
        in_split: np.ndarray | None = None,
        channel_names: Iterable[str] | None = None,
        target_names: Iterable[str] | None = None,
        target_feature_names: Iterable[str] | None = None,
    ) -> None:
        self.channels = np.asarray(channels, dtype=np.float32)
        if self.channels.ndim != 2:
            raise ValueError("channels must be a 2-D (time, channels) array")
        self.target_values = np.asarray(target_values, dtype=np.float32)
        if self.target_values.ndim == 1:
            self.target_values = self.target_values[:, None]
        if self.target_values.ndim != 2 or len(self.target_values) != len(self.channels):
            raise ValueError("target_values must align with channels as (time, targets)")
        self.target_features = np.asarray(target_features, dtype=np.float32)
        if self.target_features.ndim == 1:
            self.target_features = self.target_features[:, None]
        if len(self.target_features) != len(self.channels):
            raise ValueError("target_features must align with channels")
        if not isinstance(window_h, (int, np.integer)) or int(window_h) < 1:
            raise ValueError(f"window_h must be >= 1, got {window_h!r}")
        self.window_h = int(window_h)
        self.horizons = tuple(int(h) for h in horizons)
        if not self.horizons or min(self.horizons) < 1:
            raise ValueError("horizons must be a non-empty list of positive hours")
        self.max_horizon = max(self.horizons)
        if in_split is None:
            in_split = np.ones(len(self.channels), dtype=bool)
        self.in_split = np.asarray(in_split, dtype=bool)
        if len(self.in_split) != len(self.channels):
            raise ValueError("in_split must align with channels")

        self.issue_positions = np.asarray(issue_positions, dtype=np.int64)
        if self.issue_positions.ndim != 1:
            raise ValueError("issue_positions must be 1-D")
        if len(self.issue_positions):
            if self.issue_positions.min() < self.window_h - 1:
                raise ValueError("issue position has no complete input window")
            if self.issue_positions.max() >= len(self.channels):
                raise ValueError("issue position outside the channel table")

        self.channel_names = tuple(channel_names or ())
        self.target_names = tuple(target_names or ())
        self.target_feature_names = tuple(target_feature_names or ())
        self.extra_horizons = np.asarray(self.horizons, dtype=np.int64)

        # Padded tails make index arithmetic safe for issue times near the end.
        pad = self.max_horizon + 1
        self._targets_padded = np.full(
            (len(self.channels) + pad, self.target_values.shape[1]), np.nan, dtype=np.float32
        )
        self._targets_padded[: len(self.channels)] = self.target_values
        self._features_padded = np.zeros(
            (len(self.channels) + pad, self.target_features.shape[1]), dtype=np.float32
        )
        self._features_padded[: len(self.channels)] = self.target_features
        self._in_split_padded = np.zeros(len(self.channels) + pad, dtype=bool)
        self._in_split_padded[: len(self.channels)] = self.in_split

    def __len__(self) -> int:
        return int(len(self.issue_positions))

    def __getitem__(self, index: int):
        pos = int(self.issue_positions[index])
        window = self.channels[pos - self.window_h + 1 : pos + 1]
        target_positions = pos + self.extra_horizons
        target_features = self._features_padded[target_positions]
        labels = self._targets_padded[target_positions].T
        valid = self._in_split_padded[target_positions][None, :] & np.isfinite(labels)
        labels = np.where(np.isfinite(labels), labels, 0.0)
        return (
            np.ascontiguousarray(window, dtype=np.float32),
            np.ascontiguousarray(target_features, dtype=np.float32),
            np.ascontiguousarray(labels, dtype=np.float32),
            np.ascontiguousarray(valid, dtype=bool),
        )


@dataclass
class SequenceData:
    """Prepared channel/target arrays plus the train-only scaler."""

    table_index: pd.DatetimeIndex
    channels: np.ndarray
    target_features: pd.DataFrame
    targets: np.ndarray
    scaler: WindowScaler
    channel_names: tuple[str, ...]
    channel_groups: dict[str, str]
    target_names: tuple[str, ...]
    target_feature_names: tuple[str, ...]
    horizons: tuple[int, ...]
    window_h: int
    target_ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    target_feature_scaler: WindowScaler | None = None

    def _padded_in_split(self, split_index: pd.Index) -> np.ndarray:
        mask = np.asarray(self.table_index.isin(as_utc(split_index)), dtype=bool)
        pad = max(self.horizons) + 1
        padded = np.zeros(len(self.table_index) + pad, dtype=bool)
        padded[: len(mask)] = mask
        return padded

    def issue_positions(
        self,
        split_index: pd.Index,
        *,
        target_names: Iterable[str] | None = None,
        stride: int = 1,
        max_windows: int | None = None,
        seed: int = 0,
    ) -> np.ndarray:
        """Issue positions whose window is complete and has labels in this split."""
        if stride < 1:
            raise ValueError("stride must be >= 1")
        split_mask = np.asarray(self.table_index.isin(as_utc(split_index)), dtype=bool)
        split_positions = np.flatnonzero(split_mask)
        if len(split_positions) == 0:
            return np.zeros(0, dtype=np.int64)
        selected_targets = tuple(target_names) if target_names is not None else self.target_names
        target_indices = [self.target_names.index(name) for name in selected_targets]
        finite_any = np.isfinite(self.targets[:, target_indices]).any(axis=1)
        valid_label_time = split_mask & finite_any
        max_h = max(self.horizons)
        min_h = min(self.horizons)
        start = max(int(self.window_h) - 1, int(split_positions.min()) - max_h)
        end = min(len(self.table_index) - 1, int(split_positions.max()) - min_h)
        if start > end:
            return np.zeros(0, dtype=np.int64)
        positions = np.arange(start, end + 1, dtype=np.int64)
        any_valid = np.zeros(len(positions), dtype=bool)
        for horizon in self.horizons:
            target_pos = positions + int(horizon)
            ok = target_pos < len(self.table_index)
            valid = np.zeros(len(positions), dtype=bool)
            valid[ok] = valid_label_time[target_pos[ok]]
            any_valid |= valid
        positions = positions[any_valid]
        if stride > 1:
            positions = positions[::stride]
        if max_windows is not None and len(positions) > int(max_windows):
            rng = np.random.default_rng(seed)
            chosen = np.sort(rng.choice(len(positions), size=int(max_windows), replace=False))
            positions = positions[chosen]
        return positions.astype(np.int64)

    def dataset_for(
        self,
        split_index: pd.Index,
        *,
        target_names: Iterable[str] | None = None,
        stride: int = 1,
        max_windows: int | None = None,
        seed: int = 0,
    ) -> WindowedDataset:
        selected = tuple(target_names) if target_names is not None else self.target_names
        indices = [self.target_names.index(name) for name in selected]
        positions = self.issue_positions(
            split_index,
            target_names=selected,
            stride=stride,
            max_windows=max_windows,
            seed=seed,
        )
        in_split = self._padded_in_split(split_index)[: len(self.table_index)]
        return WindowedDataset(
            channels=self.channels,
            target_values=self.targets[:, indices],
            target_features=self.target_features.to_numpy(dtype=np.float32),
            issue_positions=positions,
            horizons=self.horizons,
            window_h=self.window_h,
            in_split=in_split,
            channel_names=self.channel_names,
            target_names=selected,
            target_feature_names=self.target_feature_names,
        )


def build_sequence_data(
    table: pd.DataFrame,
    config: FeaturesConfig,
    site: SiteConfig,
    split: Split,
    *,
    targets: Iterable[str],
    horizons: Iterable[int],
    window_h: int,
    feature_groups: dict[str, bool] | None = None,
    climate_features: pd.DataFrame | None = None,
    target_ranges: dict[str, tuple[float, float]] | None = None,
) -> SequenceData:
    """Build normalised sequence channels, target features and labels.

    Both the channel scaler and the target-time feature scaler are fitted on
    ``split.train`` only; validation and test values never influence
    normalisation. Standardising target-time calendar/solar features (notably
    `target_terrestrial_radiation`, whose raw scale is hundreds of W/m²) keeps
    the multi-horizon head's sigmoid logits well-scaled at initialisation.
    ``target_ranges`` optionally records the physical output range of each
    target (defaults to ``[0, 100]``).
    """
    index = as_utc(table.index)
    table = table.copy()
    table.index = index
    channel_frame, group_map = build_sequence_channels(
        table,
        config,
        site,
        feature_groups=feature_groups,
        climate_features=climate_features,
    )
    target_names = tuple(str(name) for name in targets)
    missing = [name for name in target_names if name not in table.columns]
    if missing:
        raise ValueError(f"target(s) missing from the interim table: {missing}")
    horizon_tuple = tuple(int(h) for h in horizons)
    if not horizon_tuple or min(horizon_tuple) < 1:
        raise ValueError("horizons must be a non-empty list of positive hours")
    if not isinstance(window_h, (int, np.integer)) or int(window_h) < 1:
        raise ValueError("window_h must be >= 1")

    scaler = fit_window_scaler(channel_frame, split.train)
    channels = scaler.transform(channel_frame.to_numpy(dtype=np.float32))
    raw_target_features = build_target_features(index, config, site, feature_groups=feature_groups)
    target_feature_scaler: WindowScaler | None = None
    if raw_target_features.shape[1] > 0:
        target_feature_scaler = fit_window_scaler(raw_target_features, split.train)
        target_features = pd.DataFrame(
            target_feature_scaler.transform(raw_target_features.to_numpy(dtype=np.float32)),
            index=raw_target_features.index,
            columns=raw_target_features.columns,
        )
    else:
        target_features = raw_target_features
    target_values = table[list(target_names)].to_numpy(dtype=np.float32)
    resolved_ranges: dict[str, tuple[float, float]] = {}
    for name in target_names:
        configured = (target_ranges or {}).get(name)
        if configured is None:
            resolved_ranges[name] = (0.0, 100.0)
        else:
            low, high = float(configured[0]), float(configured[1])
            if not low < high:
                raise ValueError(f"target range for {name!r} must satisfy low < high")
            resolved_ranges[name] = (low, high)
    dataset = SequenceData(
        table_index=index,
        channels=channels,
        target_features=target_features,
        targets=target_values,
        scaler=scaler,
        channel_names=tuple(channel_frame.columns),
        channel_groups=group_map,
        target_names=target_names,
        target_feature_names=tuple(target_features.columns),
        horizons=horizon_tuple,
        window_h=int(window_h),
        target_ranges=resolved_ranges,
        target_feature_scaler=target_feature_scaler,
    )
    return dataset
