import os
from pathlib import Path
import sys

project = "EnJade"
language = "en"
extensions = ["sphinx.ext.autodoc", "sphinx.ext.doctest", "myst_parser"]
myst_enable_extensions = ["dollarmath"]
autodoc_typehints = "none"
html_static_path = ["_static"]
html_css_files = ["enjade.css"]
html_title = "EnJade"
html_js_files = ["navigation.js"]
html_theme_options = {
    "github_user": "HaizhouZ",
    "github_repo": "enjade",
    "github_button": True,
    "github_type": "star",
}

templates_path = ["_templates"]
html_sidebars = {"**": ["about.html", "versions.html", "searchfield.html", "navigation.html", "relations.html"]}
if os.environ.get("ENJADE_MULTIVERSION"):
    extensions.extend(["sphinx_multiversion", "sphinx_sitemap"])
    sitemap_url_scheme = "{link}"
    sitemap_excludes = ["search.html", "genindex.html", "py-modindex.html"]
    autodoc_mock_imports = ["cuda", "cutlass"]
    smv_latest_version = "main"
    smv_branch_whitelist = r"^(main|release)$"
    smv_remote_whitelist = r"^origin$"
    smv_tag_whitelist = r"^v?\d+\.\d+\.\d+$"


def setup(app):
    # Multiversion shares conf.py but extracts each revision into its own source tree.
    sys.path.insert(0, str(Path(app.srcdir).parents[1] / "src"))
