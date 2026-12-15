"""Reproducibility helpers: git hash and run ids for experiments (TASKS.md T4.7)."""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime
from pathlib import Path


def git_hash(root: Path | None = None) -> str:
    """Short git hash of ``root``, or ``"nogit"`` outside a repository."""
    command = ["git", "rev-parse", "--short", "HEAD"]
    if root is not None:
        command = ["git", "-C", str(Path(root)), *command[1:]]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "nogit"
    value = completed.stdout.strip()
    return value if completed.returncode == 0 and value else "nogit"


def run_id(root: Path | None = None, now: datetime | None = None) -> str:
    """UTC timestamp + short git hash, e.g. ``20261214T101500Z_a1b2c3d``."""
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}_{git_hash(root)}"


def unique_run_id(root: Path, base: Path, now: datetime | None = None) -> str:
    """A run id whose directory under ``base`` does not exist yet."""
    candidate = run_id(root, now)
    if not (base / candidate).exists():
        return candidate
    suffix = 2
    while (base / f"{candidate}_{suffix}").exists():
        suffix += 1
    return f"{candidate}_{suffix}"
