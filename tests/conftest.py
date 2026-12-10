"""Shared fixture: a throwaway repository root with valid configs."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.helpers import VALID_SITE, write_yaml


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A minimal repo root: pyproject.toml plus the four config files."""
    root = tmp_path / "repo"
    (root / "configs" / "sites").mkdir(parents=True)
    (root / "pyproject.toml").write_text('[project]\nname = "x"\n', encoding="utf-8")
    write_yaml(root / "configs" / "sites" / "test_site.yaml", VALID_SITE)
    write_yaml(
        root / "configs" / "variables.yaml",
        {"hourly": {"ml_core": ["cloud_cover"]}, "daily": {"cloud_daily": ["cloud_cover_mean"]}},
    )
    write_yaml(
        root / "configs" / "data.yaml",
        {
            "source": "era5",
            "hourly": "ml_core",
            "daily": [],
            "variables_file": "configs/variables.yaml",
        },
    )
    write_yaml(
        root / "configs" / "features.yaml",
        {
            "targets": ["cloud_cover", "cloud_cover_low"],
            "horizons_h": [1, 2, 24],
            "lags_h": [1, 24, 168],
            "rolling_windows_h": [3, 24],
        },
    )
    write_yaml(
        root / "configs" / "train.yaml",
        {"seed": 0, "device": "cpu", "val_years": 2, "test_years": 2},
    )
    return root
