"""Causal feature engineering for the tabular models (TASKS.md Phase 4).

Feature timestamps are described in hours relative to the forecast issue time
``t0``. Lag and rolling features only read values at or before ``t0``; target-time
features are restricted to deterministic calendar and solar geometry
(DATA_SPEC.md §5, AGENTS.md rule 1).
"""

from cloudcast.features.calendar import (
    calendar_features,
    fixed_utc_offset_hours,
    local_clock,
)
from cloudcast.features.dataset import (
    DirectDataset,
    build_direct_dataset,
    target_time_feature_names,
)
from cloudcast.features.lags import build_issue_features, lag_frame, rolling_frame
from cloudcast.features.solar import solar_position

__all__ = [
    "DirectDataset",
    "build_direct_dataset",
    "build_issue_features",
    "calendar_features",
    "fixed_utc_offset_hours",
    "lag_frame",
    "local_clock",
    "rolling_frame",
    "solar_position",
    "target_time_feature_names",
]
