"""What ``import pylgn`` loads and gives access to."""

import subprocess
import sys

import pytest

import pylgn


def test_import_leaves_matplotlib_until_plotting():
    # A fresh interpreter, since these tests have imported matplotlib already
    code = (
        "import sys, pylgn\n"
        "print('matplotlib' in sys.modules)\n"
        "pylgn.plot.raster_plot\n"
        "print('matplotlib' in sys.modules)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.split() == ["False", "True"]


def test_plot_is_imported_on_first_use(monkeypatch):
    # Start from a pylgn that hasn't imported pylgn.plot; monkeypatch restores it
    monkeypatch.delitem(sys.modules, "pylgn.plot", raising=False)
    monkeypatch.delattr(pylgn, "plot", raising=False)
    assert "plot" in dir(pylgn)

    plot = pylgn.plot

    assert plot is sys.modules["pylgn.plot"]
    assert callable(plot.raster_plot)


def test_unknown_name_raises_attribute_error():
    name = "not_a_name"
    with pytest.raises(AttributeError, match="has no attribute 'not_a_name'"):
        getattr(pylgn, name)
