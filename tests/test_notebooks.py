"""Notebook JSON and code cells are valid without executing anything (rule 11)."""

from __future__ import annotations

import ast
import json

from cloudcast.utils.config import project_root


def test_notebooks_parse_and_compile() -> None:
    notebooks = sorted((project_root() / "notebooks").glob("*.ipynb"))
    assert notebooks, "expected at least one notebook"
    for path in notebooks:
        notebook = json.loads(path.read_text(encoding="utf-8"))
        assert notebook["nbformat"] == 4, path
        assert notebook["cells"], path
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))  # syntax only, never executed
