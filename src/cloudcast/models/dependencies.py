"""Optional ML dependencies are imported lazily (AGENTS.md rule 11 context)."""

from __future__ import annotations


class MissingDependencyError(RuntimeError):
    """An optional dependency needed for fitting a model is not installed."""
