"""Direct multi-horizon dataset builder (TASKS.md T4.3).

Rows are ``(issue_time t0, horizon h)`` pairs. Every row carries the issue-time
features (all causal), target-time calendar/solar features (deterministic, safe
at any lead time) and the observed target at ``t0 + h``. Nothing else from the
target timestamp is read (DATA_SPEC.md §5).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cloudcast.features.calendar import calendar_features, fixed_utc_offset_hours
from cloudcast.features.solar import as_utc, solar_position
from cloudcast.utils.config import FeaturesConfig, SiteConfig

HORIZON_COLUMN = "horizon_h"
ISSUE_TIME_COLUMN = "issue_time"
TARGET_TIME_COLUMN = "target_time"

# Only these deterministic families may be read at the target time.
TARGET_TIME_GROUPS = ("calendar", "solar")


@dataclass(frozen=True)
class DirectDataset:
    """Long-format direct dataset: one row per issue time and horizon."""

    frame: pd.DataFrame
    feature_names: tuple[str, ...]
    targets: tuple[str, ...]
    horizons: tuple[int, ...]

    def X(self) -> pd.DataFrame:
        """Model input matrix in the recorded feature order."""
        return self.frame[list(self.feature_names)]

    def y(self, target: str) -> pd.Series:
        """Observed target at the target timestamp (may contain NaN)."""
        return self.frame[f"y_{target}"]

    def valid(self, target: str) -> pd.Series:
        """Rows with a finite label for ``target``."""
        return self.y(target).notna()


def _enabled(config: FeaturesConfig, overrides: dict[str, bool] | None) -> dict[str, bool]:
    enabled = dict(config.feature_groups)
    if overrides:
        enabled.update({key: bool(value) for key, value in overrides.items()})
    return enabled


def target_time_feature_names(
    config: FeaturesConfig,
    feature_groups: dict[str, bool] | None = None,
) -> list[str]:
    """Names of the deterministic target-time features for this config."""
    enabled = _enabled(config, feature_groups)
    names: list[str] = []
    if enabled["calendar"]:
        names.extend(
            [
                "target_hour_sin",
                "target_hour_cos",
                "target_doy_sin",
                "target_doy_cos",
                "target_month",
            ]
        )
    if enabled["solar"]:
        names.extend(
            [
                "target_solar_zenith_deg",
                "target_solar_elevation_deg",
                "target_cos_zenith",
                "target_is_day",
                "target_terrestrial_radiation",
            ]
        )
    return names


def issue_index_for_targets(
    target_index: pd.DatetimeIndex | pd.Index,
    horizon_h: int,
    available_index: pd.DatetimeIndex | pd.Index,
) -> pd.DatetimeIndex:
    """Issue times ``t0 = target - h`` that exist in ``available_index``."""
    wanted = as_utc(target_index) - pd.Timedelta(hours=int(horizon_h))
    available = as_utc(available_index)
    # ``intersection`` keeps the order of the available index and avoids a mask.
    return available[available.isin(wanted)]


def _target_time_columns(
    issue_index: pd.DatetimeIndex,
    target_index: pd.DatetimeIndex,
    config: FeaturesConfig,
    site: SiteConfig,
    enabled: dict[str, bool],
) -> pd.DataFrame:
    offset_hours = fixed_utc_offset_hours(site.timezone, site.longitude)
    frames: list[pd.DataFrame] = []
    if enabled["calendar"]:
        calendar = calendar_features(target_index, offset_hours, prefix="target_").astype("float32")
        calendar.index = issue_index
        frames.append(calendar)
    if enabled["solar"]:
        solar = solar_position(
            target_index,
            site.latitude,
            site.longitude,
            prefix="target_",
        ).astype("float32")
        solar.index = issue_index
        frames.append(solar)
    if not frames:
        return pd.DataFrame(index=issue_index)
    return pd.concat(frames, axis=1)


def build_direct_dataset(
    issue_features: pd.DataFrame,
    table: pd.DataFrame,
    config: FeaturesConfig,
    site: SiteConfig,
    horizons: Iterable[int],
    *,
    issue_index: pd.DatetimeIndex | pd.Index | None = None,
    targets: Iterable[str] | None = None,
    feature_groups: dict[str, bool] | None = None,
    drop_missing_labels: bool = True,
    horizon_features: pd.DataFrame | None = None,
) -> DirectDataset:
    """Build the long ``(issue_time, horizon)`` dataset for ``horizons``.

    ``issue_features`` is the output of
    :func:`cloudcast.features.lags.build_issue_features`; ``table`` provides the
    observed targets. When ``issue_index`` is given only those issue times are
    kept (typically ``split ± horizon`` for a chronological split).
    ``horizon_features`` is an optional long frame keyed by
    ``(issue_time, horizon_h)`` (e.g. lead-selected NWP features whose release
    time is at or before the issue time); its columns are added after the
    deterministic target-time features.
    """
    issue = issue_features if issue_index is None else issue_features.loc[issue_index]
    issue = issue.sort_index()
    if not issue.index.is_unique:
        raise ValueError("issue_features index must be unique")

    chosen = tuple(int(h) for h in horizons)
    if not chosen or min(chosen) < 1:
        raise ValueError("horizons must be a non-empty list of positive hours")

    names = tuple(targets) if targets is not None else config.targets
    target_names = tuple(name for name in names if name in table.columns)
    if not target_names:
        raise ValueError("none of the requested targets are present in the table")

    enabled = _enabled(config, feature_groups)
    target_columns = target_time_feature_names(config, feature_groups)
    horizon_extra_names: tuple[str, ...] = ()
    prepared_horizon: pd.DataFrame | None = None
    if horizon_features is not None:
        prepared_horizon = horizon_features.copy()
        required = {ISSUE_TIME_COLUMN, HORIZON_COLUMN}
        missing = sorted(required - set(prepared_horizon.columns))
        if missing:
            raise ValueError(f"horizon_features is missing required column(s): {missing}")
        prepared_horizon[ISSUE_TIME_COLUMN] = pd.to_datetime(
            prepared_horizon[ISSUE_TIME_COLUMN], utc=True
        )
        reserved = {ISSUE_TIME_COLUMN, TARGET_TIME_COLUMN, HORIZON_COLUMN}
        horizon_extra_names = tuple(
            str(name) for name in prepared_horizon.columns if name not in reserved
        )
        base_names = set(issue.columns) | set(target_columns) | {HORIZON_COLUMN}
        overlap = sorted(set(horizon_extra_names) & base_names)
        if overlap:
            raise ValueError(f"horizon_features duplicates existing feature(s): {overlap}")
    feature_names = (
        tuple(issue.columns) + tuple(target_columns) + (HORIZON_COLUMN,) + horizon_extra_names
    )

    blocks: list[pd.DataFrame] = []
    for horizon in chosen:
        target_index = as_utc(issue.index) + pd.Timedelta(hours=horizon)
        block = pd.DataFrame(index=issue.index)
        block[ISSUE_TIME_COLUMN] = issue.index
        block[TARGET_TIME_COLUMN] = target_index
        block[HORIZON_COLUMN] = np.full(len(block), horizon, dtype=np.float32)
        block = pd.concat([block, issue], axis=1)
        target_features = _target_time_columns(
            as_utc(issue.index), target_index, config, site, enabled
        )
        if not target_features.empty:
            block = pd.concat([block, target_features], axis=1)
        if prepared_horizon is not None and horizon_extra_names:
            subset = prepared_horizon[prepared_horizon[HORIZON_COLUMN].astype(int) == int(horizon)]
            if subset.empty:
                raise ValueError(f"horizon_features has no rows for horizon {horizon}")
            if subset[ISSUE_TIME_COLUMN].duplicated().any():
                raise ValueError(
                    f"horizon_features has duplicate issue_time rows for horizon {horizon}"
                )
            aligned = (
                subset.set_index(ISSUE_TIME_COLUMN)[list(horizon_extra_names)]
                .reindex(as_utc(issue.index))
                .to_numpy()
            )
            extra = pd.DataFrame(aligned, index=issue.index, columns=list(horizon_extra_names))
            block = pd.concat([block, extra], axis=1)
        for target in target_names:
            block[f"y_{target}"] = table[target].reindex(target_index).to_numpy()
        blocks.append(block.reset_index(drop=True))

    frame = pd.concat(blocks, ignore_index=True)
    if drop_missing_labels:
        labels = [f"y_{target}" for target in target_names]
        frame = frame[frame[labels].notna().any(axis=1)].reset_index(drop=True)

    # Freeze the feature order: issue-time features, deterministic target-time
    # features, then the explicit horizon. All features are float32 so the model
    # matrix stays compact.
    feature_names = tuple(name for name in feature_names if name in frame.columns)
    for name in feature_names:
        if frame[name].dtype != np.float32:
            frame[name] = frame[name].astype(np.float32)
    return DirectDataset(
        frame=frame,
        feature_names=feature_names,
        targets=target_names,
        horizons=chosen,
    )
