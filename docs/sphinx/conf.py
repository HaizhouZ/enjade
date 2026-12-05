from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
project = "EnJade"
language = "en"
extensions = ["sphinx.ext.autodoc", "sphinx.ext.doctest"]
autodoc_typehints = "none"
html_static_path = ["_static"]
html_css_files = ["enjade.css"]
html_title = "EnJade"
html_js_files = ["navigation.js"]
