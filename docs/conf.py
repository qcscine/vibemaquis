"""Sphinx configuration for the VibeMaquis documentation."""

from pygments.lexers import PythonLexer
from pygments.token import Name, Punctuation

project = "VibeMaquis"
author = "VibeMaquis developers"
copyright = "VibeMaquis developers"
extensions = ["myst_parser", "sphinx_design", "autoapi.extension"]
exclude_patterns = ["_build", ".venv"]
linkcheck_ignore = [r"^http://127\.0\.0\.1:8000/?$"]

myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence"]
myst_heading_anchors = 5

html_theme = "furo"
pygments_style = "gruvbox-light"
pygments_dark_style = "gruvbox-dark"
html_theme_options = {
    "light_logo": "vibemaquis-logo-light.png",
    "dark_logo": "vibemaquis-logo-dark.png",
    "sidebar_hide_name": True,
    "light_css_variables": {
        "color-foreground-primary": "#3c3836",
        "color-foreground-secondary": "#504945",
        "color-foreground-muted": "#665c54",
        "color-foreground-border": "#928374",
        "color-background-primary": "#fbf1c7",
        "color-background-secondary": "#f2e5bc",
        "color-background-hover": "#ebdbb2",
        "color-background-hover--transparent": "#ebdbb200",
        "color-background-border": "#d5c4a1",
        "color-background-item": "#ebdbb2",
        "color-brand-primary": "#af3a03",
        "color-brand-content": "#076678",
        "color-brand-visited": "#8f3f71",
        "color-problematic": "#9d0006",
        "color-highlight-on-target": "#ebdbb2",
        "color-highlighted-background": "#ebdbb2",
        "heading-section": "#af3a03",
        "heading-subsection": "#076678",
        "heading-detail": "#79740e",
    },
    "dark_css_variables": {
        "color-foreground-primary": "#ebdbb2",
        "color-foreground-secondary": "#d5c4a1",
        "color-foreground-muted": "#bdae93",
        "color-foreground-border": "#928374",
        "color-background-primary": "#282828",
        "color-background-secondary": "#32302f",
        "color-background-hover": "#3c3836",
        "color-background-hover--transparent": "#3c383600",
        "color-background-border": "#504945",
        "color-background-item": "#504945",
        "color-brand-primary": "#fe8019",
        "color-brand-content": "#83a598",
        "color-brand-visited": "#d3869b",
        "color-problematic": "#fb4934",
        "color-highlight-on-target": "#504945",
        "color-highlighted-background": "#504945",
        "heading-section": "#fe8019",
        "heading-subsection": "#83a598",
        "heading-detail": "#b8bb26",
    },
}
html_title = "VibeMaquis"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
templates_path = ["_templates"]
html_sidebars = {
    "**": [
        "sidebar/scroll-start.html",
        "sidebar/brand.html",
        "sidebar/search.html",
        "sidebar/navigation.html",
        "sidebar/page-toc.html",
        "sidebar/scroll-end.html",
    ]
}

# The Python API is read from the package sources and stubs; the C++ extension is not built.
autoapi_dirs = ["../python"]
autoapi_file_patterns = ["*.pyi", "*.py"]
autoapi_generate_api_docs = False
autoapi_add_toctree_entry = False
autoapi_options = ["members", "undoc-members", "show-inheritance", "imported-members"]
python_maximum_signature_line_length = 88
python_trailing_comma_in_multi_line_signatures = True
toc_object_entries = False


def _unwrap_tagged_math(app, doctree):
    """Sphinx wraps multi-line display math in `split`, where MathJax rejects `\\tag`; hand
    tagged equations to MathJax as written instead."""
    from docutils import nodes

    for node in doctree.findall(nodes.math_block):
        text = node.astext()
        if "\\tag" in text and not node.get("nowrap"):
            node["nowrap"] = True
            node.children = [nodes.Text(f"\\[{text}\\]")]


def _highlight_python_signatures(app, doctree, docname):
    """Keep Sphinx's links and structure while coloring signature tokens."""
    from docutils import nodes
    from pygments.token import Keyword, Number, String
    from sphinx import addnodes

    lexer = PythonLexer()
    for signature in doctree.findall(addnodes.desc_signature):
        if signature.parent.get("domain") != "py":
            continue
        for name in signature.findall(addnodes.desc_sig_name):
            if "sig-type" not in name["classes"]:
                name["classes"].append("sig-type")
        for parameter in signature.findall(addnodes.desc_parameter):
            if parameter.children and isinstance(parameter[0], addnodes.desc_sig_name):
                parameter[0]["classes"].remove("sig-type")
                if "sig-parameter" not in parameter[0]["classes"]:
                    parameter[0]["classes"].append("sig-parameter")
        for value in signature.findall(nodes.inline):
            if "default_value" not in value.get("classes", []):
                continue
            fragments = []
            for _, token, text in lexer.get_tokens_unprocessed(value.astext()):
                category = (
                    "sig-string"
                    if token in String
                    else "sig-number"
                    if token in Number
                    else "sig-keyword"
                    if token in Keyword
                    else "sig-constant"
                    if token in Name
                    else ""
                )
                fragments.append(
                    nodes.inline(text, text, classes=[category]) if category else nodes.Text(text)
                )
            value[:] = fragments


class _PythonCallLexer(PythonLexer):
    """Color call sites using Python's conventional function and class names."""

    def get_tokens_unprocessed(self, text, stack=("root",)):
        tokens = list(super().get_tokens_unprocessed(text, stack))
        for index, (offset, token, value) in enumerate(tokens):
            if token is Name:
                following = index + 1
                while following < len(tokens) and tokens[following][2].isspace():
                    following += 1
                if following < len(tokens) and tokens[following][1:] == (Punctuation, "("):
                    token = Name.Class if value[0].isupper() else Name.Function
            yield offset, token, value


def setup(app):
    app.add_lexer("python", _PythonCallLexer)
    app.connect("doctree-read", _unwrap_tagged_math)
    app.connect("doctree-resolved", _highlight_python_signatures)
