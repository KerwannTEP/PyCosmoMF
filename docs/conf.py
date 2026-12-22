# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

import sys
from pathlib import Path
from importlib.metadata import version as _pkg_version, PackageNotFoundError

project = 'PyCosmoMF'
copyright = '2026, Kerwann TEP'
author = 'Kerwann TEP'
try:
    release = _pkg_version("PyCosmoMF")
except PackageNotFoundError:
    release = "unknown"
version = release

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
]
autosummary_generate = True
autodoc_default_options = {
    "ignore-module-all": True,
}
html_theme = "sphinx_rtd_theme"

html_context = {
    "display_github": True,
    "github_user": "KerwannTEP",
    "github_repo": "PyCosmoMF",
    "github_version": "main",
    "conf_py_path": "/docs/",
}