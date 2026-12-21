"""Shared integrity and site guards for saved model bundles (TASKS.md T8.1c).

All model bundles store the site metadata used at training time.  Loading a
bundle for a site must verify the site id and coordinates so a model trained for
one location can never silently predict another one (AGENTS.md rule 8).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

DEFAULT_SITE_TOLERANCE_DEG = 1e-3


def sha256_file(path: Path) -> str:
    """Return the lowercase SHA-256 hex digest of ``path``."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def verify_site_match(
    site: Mapping[str, Any],
    *,
    expected_site_id: str | None = None,
    expected_latitude: float | None = None,
    expected_longitude: float | None = None,
    tolerance: float = DEFAULT_SITE_TOLERANCE_DEG,
    error: type[Exception] = ValueError,
) -> None:
    """Refuse a bundle whose site id or coordinates differ from the request.

    Coordinates are compared pairwise in degrees with an absolute tolerance
    (default 1e-3 degrees).  Supplying only one expected coordinate is an
    error; both are required to check the coordinate guard.
    """
    if expected_site_id is not None and site.get("site_id") != expected_site_id:
        raise error(
            f"site mismatch: bundle is for {site.get('site_id')!r}, expected {expected_site_id!r}"
        )
    if (expected_latitude is None) != (expected_longitude is None):
        raise error("both expected_latitude and expected_longitude are required")
    if expected_latitude is None:
        return
    if tolerance < 0 or not math.isfinite(tolerance):
        raise error(f"site tolerance must be finite and >= 0, got {tolerance!r}")
    bundle_lat = _finite_number(site.get("latitude"))
    bundle_lon = _finite_number(site.get("longitude"))
    if bundle_lat is None or bundle_lon is None:
        raise error(
            "site mismatch: bundle has no valid latitude/longitude metadata; "
            "cannot verify the input location"
        )
    requested_lat = float(expected_latitude)
    requested_lon = float(expected_longitude)
    if not math.isfinite(requested_lat) or not math.isfinite(requested_lon):
        raise error(
            f"site mismatch: invalid input coordinates ({requested_lat!r}, {requested_lon!r})"
        )
    if abs(bundle_lat - requested_lat) > tolerance or abs(bundle_lon - requested_lon) > tolerance:
        raise error(
            "site mismatch: bundle is for "
            f"({bundle_lat:.6f}, {bundle_lon:.6f}), input data is for "
            f"({requested_lat:.6f}, {requested_lon:.6f})"
        )
