"""Leakage guard for raw input columns (DATA_SPEC.md §5, AGENTS.md rule 1).

Pass raw Open-Meteo column names, never engineered feature names: the rule is
about which variables may be read at the *target* time ``t0 + h``.
"""

from __future__ import annotations

from collections.abc import Iterable

TARGETS = ("cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high")

# Known at the target time only deterministically (calendar/solar geometry).
SAFE_AT_TARGET = frozenset({"terrestrial_radiation", "is_day"})

# Never allowed as an input at the target time.
FORBIDDEN_AT_TARGET = frozenset(
    {
        *TARGETS,
        "sunshine_duration",
        "shortwave_radiation",
        "direct_radiation",
        "diffuse_radiation",
        "direct_normal_irradiance",
        "global_tilted_irradiance",
        "weather_code",
        "precipitation",
    }
)


class LeakageError(ValueError):
    """A forbidden target-time column was used as a feature."""


def is_spread(name: str) -> bool:
    """True for ensemble-spread columns such as ``cloud_cover_low_spread``."""
    return "_spread" in name


def forbidden_features(names: Iterable[str]) -> list[str]:
    """Return the sorted input names that may not be read at the target time."""
    return sorted({name for name in names if name in FORBIDDEN_AT_TARGET or is_spread(name)})


def assert_no_forbidden_features(names: Iterable[str]) -> None:
    """Raise LeakageError when any forbidden target-time column is present."""
    found = forbidden_features(names)
    if found:
        raise LeakageError(f"forbidden at target time (DATA_SPEC.md §5): {found}")
