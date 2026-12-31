"""The self-contained cells of the 2026-12-31 tutorial notebook still run.

Covers the "Quick start" cell and every code cell of section 16, which make
their own toy data, so a renamed function or changed argument in
``opennmr.notebook`` fails here rather than in a user's Jupyter session.
"""
import json
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "SCRIPT_openNMR_Tutorial_20261231.ipynb"


def _self_contained_cells():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    sources = ["".join(c["source"]) for c in cells]
    quick = next(i for i, s in enumerate(sources) if s.startswith("## Quick start"))
    last = next(i for i, s in enumerate(sources) if s.startswith("## 16."))
    wanted = [quick + 1] + [i for i in range(last, len(cells)) if cells[i]["cell_type"] == "code"]
    return [(i, sources[i]) for i in wanted]


def test_quick_start_and_section_16_run(tmp_path, monkeypatch):
    if not NOTEBOOK.is_file():
        pytest.skip("tutorial notebook not present in this checkout")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)
    namespace = {"__name__": "tutorial"}
    try:
        for index, source in _self_contained_cells():
            exec(compile(source, f"notebook cell {index}", "exec"), namespace)
    finally:
        plt.close("all")
