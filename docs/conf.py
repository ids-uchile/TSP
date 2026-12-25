import os
from importlib.metadata import version as package_version
from pathlib import Path

GROUP = "Information and Decision Systems Group (IDS), Universidad de Chile"

project = "TSP"
author = GROUP
copyright = GROUP
version = release = package_version("tsp")

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
]
exclude_patterns = ["_build"]
myst_enable_extensions = ["amsmath", "colon_fence", "dollarmath"]
myst_heading_anchors = 3

# The tutorials are executed in every build, so their outputs always match the code
nb_execution_mode = "cache"
nb_execution_raise_on_error = True
nb_execution_timeout = 300
# The warnings show the folders of the machine that builds the site
nb_output_stderr = "remove"
nb_merge_streams = True
os.environ["MATPLOTLIBRC"] = str(Path(__file__).parent / "matplotlibrc")

autoclass_content = "both"
autodoc_member_order = "bysource"
autodoc_typehints = "none"
napoleon_google_docstring = False
napoleon_use_rtype = False
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "matplotlib": ("https://matplotlib.org/stable", None),
}

html_theme = "furo"
html_title = "TSP"
html_favicon = "_static/favicon.svg"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
templates_path = ["_templates"]
html_sidebars = {
    "**": [
        "sidebar/brand.html",
        "sidebar/ids.html",
        "sidebar/search.html",
        "sidebar/scroll-start.html",
        "sidebar/navigation.html",
        "sidebar/scroll-end.html",
    ]
}
html_theme_options = {
    "announcement": "Developed by the "
                    '<a href="https://ingenieria.uchile.cl/portal/investigacion/presentacion/laboratorios/90774/'
                    'laboratorio-de-informacion-y-decision">Information and Decision Systems Group (IDS)</a>, '
                    "Universidad de Chile",
    "light_logo": "ids-logo.svg",
    "dark_logo": "ids-logo-dark.svg",
    # Colors of the logo of the group
    "light_css_variables": {"color-brand-primary": "#006ca2", "color-brand-content": "#006ca2"},
    "dark_css_variables": {"color-brand-primary": "#4db3e6", "color-brand-content": "#4db3e6"},
    "source_repository": "https://github.com/ids-uchile/TSP/",
    "source_branch": "main",
    "source_directory": "docs/",
}
