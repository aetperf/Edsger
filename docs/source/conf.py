# Configuration file for the Sphinx documentation builder.
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as installed_version

# The API reference is generated from the installed package (pip install .):
# the source tree does not contain the compiled Cython modules.

# -- Project information -----------------------------------------------------

project = "Edsger"
author = "François Pacull"
copyright = "2022-2026, Architecture & Performance"

try:
    release = installed_version("edsger")
except PackageNotFoundError:
    release = "0.2.0"
# Short X.Y.Z version, without the local part of development versions
version = ".".join(release.split(".")[:3])

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "myst_parser",
    "sphinx_copybutton",
    "sphinx_llms_txt",
]

source_suffix = {".md": "markdown"}
exclude_patterns = []

myst_enable_extensions = ["colon_fence", "deflist"]
myst_heading_anchors = 3

# -- API reference -----------------------------------------------------------

# Single backquotes in the docstrings are names of Python objects
default_role = "py:obj"
autodoc_member_order = "bysource"
autodoc_typehints = "none"
autodoc_class_signature = "mixed"
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_rtype = False
maximum_signature_line_length = 80

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "pandas": ("https://pandas.pydata.org/docs", None),
}

# -- HTML output -------------------------------------------------------------

html_theme = "furo"
templates_path = ["_templates"]
# Furo's sidebar, with a link to the GitHub repository below the search box
html_sidebars = {
    "**": [
        "sidebar/brand.html",
        "sidebar/search.html",
        "sidebar/github.html",
        "sidebar/scroll-start.html",
        "sidebar/navigation.html",
        "sidebar/ethical-ads.html",
        "sidebar/scroll-end.html",
        "sidebar/variant-selector.html",
    ]
}
html_title = f"Edsger {version}"
html_show_sphinx = False
# the page sources are copied for sphinx-llms-txt, without a link to them
html_copy_source = True
html_show_sourcelink = False

html_theme_options = {
    "source_repository": "https://github.com/aetperf/Edsger",
    "source_branch": "release",
    "source_directory": "docs/source/",
    "navigation_with_keys": True,
    "light_css_variables": {
        "color-brand-primary": "#2f5d8a",
        "color-brand-content": "#2f5d8a",
    },
    "dark_css_variables": {
        "color-brand-primary": "#8fb8de",
        "color-brand-content": "#8fb8de",
    },
}

# Copy button: do not copy the prompts and the outputs of interactive sessions
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

# llms.txt and llms-full.txt, for the AI coding assistants
# (https://llmstxt.org): a summary of the documentation with links to the
# pages, and the whole documentation as plain text
llms_txt_summary = (
    "Edsger is a Python library of graph algorithms written in Cython, for "
    "directed graphs given as pandas or Polars dataframes of edges: shortest "
    "paths (Dijkstra, Bellman-Ford, A*, bidirectional Dijkstra), traversals, "
    "connected components, minimum spanning trees, centrality, and "
    "frequency-based transit assignment (Spiess & Florian). The graph is built "
    "once from the dataframe, then the algorithms run any number of times."
)
llms_txt_exclude = ["changelog", "contributing"]
# absolute links in llms.txt: Read the Docs gives the URL of the version built
html_baseurl = os.environ.get(
    "READTHEDOCS_CANONICAL_URL", "https://edsger.readthedocs.io/en/latest/"
)
