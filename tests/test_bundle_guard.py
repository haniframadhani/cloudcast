"""Shared bundle integrity helpers: SHA-256 and site/coordinate guards (T8.1c)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from cloudcast.models.bundle_guard import (
    DEFAULT_SITE_TOLERANCE_DEG,
    sha256_file,
    verify_site_match,
)
from cloudcast.models.sequence_bundle import BUNDLE_FILE, BundleError, SequenceModelBundle
from cloudcast.models.tabular_bundle import TabularModelBundle


def test_sha256_file_matches_hashlib(tmp_path: Path) -> None:
    path = tmp_path / "payload.bin"
    payload = b"cloudcast bundle payload\n"
    path.write_bytes(payload)
    assert sha256_file(path) == hashlib.sha256(payload).hexdigest()


def test_verify_site_match_checks_id_and_coordinates() -> None:
    site = {"site_id": "test_site", "latitude": 12.34, "longitude": 56.78}
    verify_site_match(site, expected_site_id="test_site")
    verify_site_match(
        site,
        expected_site_id="test_site",
        expected_latitude=12.3405,
        expected_longitude=56.7805,
    )

    with pytest.raises(ValueError, match="site mismatch"):
        verify_site_match(site, expected_site_id="other_site")
    with pytest.raises(ValueError, match="site mismatch"):
        verify_site_match(site, expected_latitude=12.5, expected_longitude=56.78)
    with pytest.raises(ValueError, match="site mismatch"):
        verify_site_match(site, expected_latitude=12.34, expected_longitude=56.9)
    with pytest.raises(ValueError, match="site mismatch"):
        verify_site_match(
            site,
            expected_latitude=12.3501,
            expected_longitude=56.78,
            tolerance=DEFAULT_SITE_TOLERANCE_DEG,
        )


def test_verify_site_match_rejects_incomplete_or_invalid_coordinates() -> None:
    site = {"site_id": "test_site", "latitude": 12.34, "longitude": 56.78}
    with pytest.raises(ValueError, match="both expected_latitude"):
        verify_site_match(site, expected_latitude=12.34)
    with pytest.raises(ValueError, match="both expected_latitude"):
        verify_site_match(site, expected_longitude=56.78)
    with pytest.raises(ValueError, match="site mismatch"):
        verify_site_match(
            {"site_id": "test_site"},
            expected_latitude=12.34,
            expected_longitude=56.78,
        )
    with pytest.raises(ValueError, match="site mismatch"):
        verify_site_match(
            {"site_id": "test_site", "latitude": "bad", "longitude": 56.78},
            expected_latitude=12.34,
            expected_longitude=56.78,
        )
    with pytest.raises(ValueError, match="site mismatch"):
        verify_site_match(
            site,
            expected_latitude=float("nan"),
            expected_longitude=56.78,
        )
    with pytest.raises(ValueError, match="tolerance"):
        verify_site_match(
            site,
            expected_latitude=12.34,
            expected_longitude=56.78,
            tolerance=-1.0,
        )
    with pytest.raises(ValueError, match="tolerance"):
        verify_site_match(
            site,
            expected_latitude=12.34,
            expected_longitude=56.78,
            tolerance=float("inf"),
        )


def test_sequence_bundle_load_refuses_site_coordinate_mismatch(tmp_path: Path) -> None:
    directory = tmp_path / "bundle"
    directory.mkdir()
    payload = {
        "bundle_version": 1,
        "site": {"site_id": "test_site", "latitude": 12.34, "longitude": 56.78},
        "sha256": {},
    }
    (directory / BUNDLE_FILE).write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(BundleError, match="site mismatch"):
        SequenceModelBundle.load(
            directory,
            verify=False,
            expected_site_id="test_site",
            expected_latitude=13.0,
            expected_longitude=56.78,
        )
    with pytest.raises(BundleError, match="site mismatch"):
        SequenceModelBundle.load(
            directory,
            verify=False,
            expected_site_id="other",
        )


def test_tabular_bundle_load_refuses_site_coordinate_mismatch(tmp_path: Path) -> None:
    directory = tmp_path / "bundle"
    directory.mkdir()
    payload = {
        "bundle_version": 1,
        "site": {"site_id": "test_site", "latitude": 12.34, "longitude": 56.78},
        "sha256": {},
    }
    (directory / BUNDLE_FILE).write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="site mismatch"):
        TabularModelBundle.load(
            directory,
            verify=False,
            expected_site_id="test_site",
            expected_latitude=12.34,
            expected_longitude=57.9,
        )
