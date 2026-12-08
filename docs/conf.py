"""Sphinx configuration for kivi-book (中文小微风控业务知识库)."""

from __future__ import annotations

from pathlib import Path

import sphinx.search
from sphinx.search.zh import SearchChinese


class ChineseSearch(SearchChinese):
    # Sphinx 9.x ships english-stemmer.js for Chinese but assigns
    # `window.Stemmer = ChineseStemmer`, which is undefined and stops the search page.
    language_name = "English"


if SearchChinese.js_stemmer_rawcode == "english-stemmer.js":
    sphinx.search.languages["zh"] = ChineseSearch

project = "kivi-book"
author = "Chensy"
copyright = "2024-2026, Chensy"
release = "0.1.0"
version = release

extensions = [
    "myst_parser",
    "sphinx.ext.mathjax",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinxcontrib.mermaid",
    "sphinx_sitemap",
    "sphinxext.opengraph",
]

# MyST Markdown configuration
source_suffix = {
    ".md": "markdown",
    ".rst": "restructuredtext",
}
myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
    "fieldlist",
    "html_admonition",
    "html_image",
    "replacements",
    "smartquotes",
    "strikethrough",
    "substitution",
    "tasklist",
]
myst_heading_anchors = 3
myst_fence_as_directive = ["mermaid"]
myst_dmath_double_inline = True

# Mermaid rendering configuration (client-side via CDN with theme sync)
mermaid_d3_zoom = False

# Copy button skips shell / python REPL prompts
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

language = "zh_CN"
html_search_language = "zh"
html_search_options = {"dict": str(Path(__file__).resolve().parent / "risk_dict.txt")}
exclude_patterns = ["_build", "_templates", "risk_dict.txt", "Thumbs.db", ".DS_Store"]
templates_path = ["_templates"]

# Theme configuration modeled closely on kivi/docs
html_theme = "pydata_sphinx_theme"
html_title = "kivi-book · 中文小微风控业务知识库"
html_baseurl = "https://gchensy.github.io/kivi-book/"

# SEO & OpenGraph configuration
sitemap_url_scheme = "{link}"
ogp_site_url = "https://gchensy.github.io/kivi-book/"
ogp_site_name = "kivi-book · 中文小微风控业务知识库"
ogp_description_length = 160
ogp_social_cards = {"enable": False}
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_favicon = "_static/kivi-mark.svg"
html_show_sourcelink = False
html_copy_source = False
html_context = {
    "github_user": "gchensy",
    "github_repo": "kivi-book",
    "github_version": "main",
    "doc_path": "docs",
}
html_sidebars = {
    "**": ["sidebar-nav-bs"],
    "index": [],
}
html_theme_options = {
    "logo": {
        "text": "kivi-book",
        "image_light": "_static/kivi-mark.svg",
        "image_dark": "_static/kivi-mark.svg",
        "alt_text": "kivi-book · 中文小微风控业务知识库",
    },
    "github_url": "https://github.com/gchensy/kivi-book",
    "icon_links": [
        {
            "name": "kivi 工具包",
            "url": "https://github.com/gchensy/kivi",
            "icon": "fa-solid fa-cube",
            "type": "fontawesome",
        },
    ],
    "navbar_start": ["navbar-logo", "version-badge"],
    "navbar_align": "left",
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "header_links_before_dropdown": 6,
    "secondary_sidebar_items": ["page-toc", "edit-this-page"],
    "use_edit_page_button": True,
    "show_toc_level": 2,
    "navigation_with_keys": True,
    "show_prev_next": True,
    "footer_start": ["copyright"],
    "footer_center": [],
    "footer_end": ["sphinx-version"],
}
