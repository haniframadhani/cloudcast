"""Calendar features on a fixed site offset (TASKS.md T4.1).

The hourly truth is UTC (AGENTS.md rule 7). Local hour-of-day is derived with a
single fixed UTC offset per site instead of historic zone offsets, so the
feature is continuous over the full history (PLANNING.md §10, resolved
2026-12-14 by the human: fixed site-config offset).
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from cloudcast.features.solar import as_utc

# Deterministic reference instant for the fixed offset: the current IANA rules
# at 2020-01-01T12:00Z. DST zones therefore use their standard-time offset.
OFFSET_REFERENCE_UTC = datetime(2020, 1, 1, 12, 0, tzinfo=ZoneInfo("UTC"))


def fixed_utc_offset_hours(timezone: str | None, longitude: float | None = None) -> float:
    """Return one fixed UTC offset (hours) for a site.

    ``timezone`` is the IANA name from the site config. For ``None``/``"auto"``
    the offset is approximated from ``longitude`` (15° per hour, rounded to the
    nearest whole hour); without a longitude it falls back to 0.
    """
    if timezone in (None, "", "auto"):
        if longitude is None:
            return 0.0
        return float(round(float(longitude) / 15.0))

    zone = ZoneInfo(str(timezone))
    offset = OFFSET_REFERENCE_UTC.astimezone(zone).utcoffset()
    return 0.0 if offset is None else float(offset.total_seconds() / 3600.0)


def local_clock(index: pd.DatetimeIndex | pd.Index, offset_hours: float) -> pd.DatetimeIndex:
    """UTC timestamps shifted by ``offset_hours``, returned as naive local time."""
    naive = as_utc(index).tz_localize(None)
    return naive + pd.Timedelta(hours=float(offset_hours))


def calendar_features(
    index: pd.DatetimeIndex | pd.Index,
    offset_hours: float,
    *,
    prefix: str = "",
) -> pd.DataFrame:
    """Calendar features for UTC ``index`` on a fixed local offset.

    Columns (``prefix`` prepended): ``hour_sin``, ``hour_cos`` (24 h cycle),
    ``doy_sin``, ``doy_cos`` (annual cycle) and ``month`` (1-12).
    """
    idx = as_utc(index)
    local = local_clock(idx, offset_hours)
    hour = local.hour.to_numpy(dtype=float) + local.minute.to_numpy(dtype=float) / 60.0
    doy = local.dayofyear.to_numpy(dtype=float)
    month = local.month.to_numpy(dtype=int)

    return pd.DataFrame(
        {
            f"{prefix}hour_sin": np.sin(2.0 * np.pi * hour / 24.0),
            f"{prefix}hour_cos": np.cos(2.0 * np.pi * hour / 24.0),
            f"{prefix}doy_sin": np.sin(2.0 * np.pi * (doy - 1.0) / 365.25),
            f"{prefix}doy_cos": np.cos(2.0 * np.pi * (doy - 1.0) / 365.25),
            f"{prefix}month": month.astype("int16"),
        },
        index=idx,
    )
