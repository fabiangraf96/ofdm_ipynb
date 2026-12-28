import ast
import asyncio
import copy
import inspect
import os
from pathlib import Path

import nbformat
import pytest

CHAPTERS = [  # Tasks 2-4 append exact "## N. Title" strings here
    "## 1. Why OFDM? The problem with short pulses",
    "## 2. IQ modulation and QAM",
    "## 3. From one carrier to many",
    "## 4. Doing it with an IFFT",
    "## 5. A complete OFDM link",
    "## 6. Why OFDM wins: multipath and the cyclic prefix",
    "## 7. Summary",
]

NB_PATH = Path(os.environ.get("OFDM_NOTEBOOK", Path(__file__).parent / "ofdm.ipynb"))


def _tags(cell):
    return cell.get("metadata", {}).get("tags", [])


def _src(cell):
    return cell.source


def _run(source, namespace):
    """Run a cell like a notebook kernel: top-level await is allowed (the
    setup cell contains one inside the emscripten-only branch)."""
    code = compile(source, "<cell>", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    result = eval(code, namespace)
    if inspect.iscoroutine(result):
        asyncio.run(result)


@pytest.fixture(scope="module")
def nb():
    return nbformat.read(NB_PATH, as_version=4)


def test_chapters_in_order(nb):
    firsts = [
        _src(c).splitlines()[0].strip() if _src(c).strip() else ""
        for c in nb.cells
        if c.cell_type == "markdown"
    ]
    pos = -1
    for title in CHAPTERS:
        assert title in firsts, f"missing chapter: {title}"
        idx = firsts.index(title)
        assert idx > pos, f"chapter out of order: {title}"
        pos = idx


def test_first_code_cell_is_setup(nb):
    first = next(c for c in nb.cells if c.cell_type == "code")
    assert _src(first).startswith("# Setup")


def test_no_hidden_test_cells(nb):
    assert not [c for c in nb.cells if "hidden-test" in _tags(c)]


def test_outputs(nb):
    for c in nb.cells:
        if c.cell_type != "code":
            continue
        if "interactive" in _tags(c):
            assert not c.outputs, "interactive cell has outputs"
        elif any(
            line.lstrip().startswith("plot_") and "(" in line
            for line in _src(c).splitlines()
        ):
            assert any(
                "image/png" in o.get("data", {}) for o in c.outputs
            ), "static plot cell without image/png output"
        for o in c.outputs:
            assert "application/vnd.jupyter.widget-view+json" not in o.get("data", {}), (
                "widget view output present"
            )


def test_no_error_outputs(nb):
    for c in nb.cells:
        if c.cell_type == "code":
            assert not [o for o in c.outputs if o.output_type == "error"]


def test_plot_functions_are_self_contained(nb):
    import matplotlib

    matplotlib.use("Agg")
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    setup = _src(code_cells[0])
    ns = {}
    _run(setup, ns)
    for c in code_cells[1:]:
        if "def plot_" in _src(c):
            local = copy.copy(ns)
            try:
                _run(_src(c), local)
            except NameError as e:  # pragma: no cover
                pytest.fail(f"plot cell depends on non-setup cell: {e}")


def test_no_personal_data(nb):
    text = NB_PATH.read_text(encoding="utf-8").lower()
    for needle in ("@", "siemens", "pluto", "gemini", "z0044"):
        assert needle not in text, f"found {needle!r}"


def test_no_personal_data_in_source():
    text = (Path(__file__).parent / "ofdm.py").read_text(encoding="utf-8").lower()
    for needle in ("@", "siemens", "pluto", "gemini", "z0044"):
        assert needle not in text, f"found {needle!r} in ofdm.py"
