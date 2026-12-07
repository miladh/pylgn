"""Sphinx configuration for the pyLGN documentation."""

import datetime
import importlib.metadata

project = "pyLGN"
author = "Milad H. Mobarhan"
# From the first release to the year the docs are built
copyright = f"2017-{datetime.date.today().year}, Milad H. Mobarhan"
# The version of the installed package, so the docs always match the code
release = importlib.metadata.version("cinpla-pylgn")
version = ".".join(release.split(".")[:2])

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.doctest",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

html_theme = "sphinx_rtd_theme"
pygments_style = "sphinx"

# The docstrings are in NumPy style
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True
napoleon_use_param = False
napoleon_use_ivar = True

# Links types in signatures, such as ndarray or Figure, to their own docs
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
}

# Show default values as written in the code, such as 0.62 * pq.deg, rather than
# their computed value, array(0.62) * deg
autodoc_preserve_defaults = True
