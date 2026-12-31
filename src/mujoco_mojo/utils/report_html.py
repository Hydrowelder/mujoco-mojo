# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The runtime report as a page of its own: its markdown rendered to HTML, in a file that needs nothing else, styled with the Dojo's own stylesheet (`frontend/src/styles/report.css`, built to `dist/report.css`)."""

from __future__ import annotations

import html
import re
from functools import cache

from markdown_it import MarkdownIt

from mujoco_mojo.meta import DOJO_DIST_DIR
from mujoco_mojo.utils.log import get_logger

logger = get_logger(__name__)

__all__ = ["render_report_html"]

_FOLLOW_SYSTEM_THEME = """const dark = matchMedia("(prefers-color-scheme: dark)");
const apply = () => document.documentElement.classList.toggle("dark", dark.matches);
apply();
dark.addEventListener("change", apply);"""

_ALERT = re.compile(
    r"<blockquote>\s*<p>\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*+(.*?)</p>\s*</blockquote>",
    re.DOTALL,
)
"""A GitHub alert, such as `> [!WARNING]` over the lines of its text, as markdown-it renders it: a quote that begins with the kind in brackets."""


@cache
def _built(name: str) -> str:
    """A file the Dojo's frontend build wrote for the report, or nothing when it has not been built (the page then shows plain)."""
    path = DOJO_DIST_DIR / name
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        logger.warning(f"The HTML report is missing {path}, so it is less styled")
        return ""


def _markdown() -> MarkdownIt:
    # the report's own raw html (`<progress>`, `<details>`) has to pass through, and its tables are pipe tables
    return MarkdownIt("commonmark", {"html": True}).enable("table")


def _alert(found: re.Match[str]) -> str:
    kind = found.group(1).lower()
    return f'<div class="alert alert-{kind}">\n<p>{found.group(2)}</p>\n</div>'


def render_report_html(markdown: str) -> str:
    """The whole page for a report written in markdown: its HTML with the Dojo's stylesheet and a small script inside, which follows the system's light or dark theme. The script (`report.ts`) turns the sections into the Dojo's expanders, and the progress bars and trial numbers into the Dojo's own, so a page with scripts off is still the plain report.

    Args:
        markdown: The report, as `JobStatus.generate_report` writes it.

    Returns:
        A complete HTML document, which makes no request for anything else.

    """
    body = _markdown().render(markdown)
    body = _ALERT.sub(_alert, body)
    # a table too wide for the page scrolls inside its own box, which is a card as the Dojo's are
    body = body.replace("<table>", '<div class="table-wrap card">\n<table>').replace(
        "</table>", "</table>\n</div>"
    )
    body = body.replace("<details>", '<details class="card">')

    heading = re.search(r"^# (.+)$", markdown, re.MULTILINE)
    title = html.escape(heading.group(1)) if heading else "Report"
    # a script cannot hold the end of its own element
    script = _built("report.js").replace("</script", "<\\/script")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<script>
{_FOLLOW_SYSTEM_THEME}
</script>
<style>
{_built("report.css")}
</style>
</head>
<body>
<main class="report">
{body}
</main>
<script>
{script}
</script>
</body>
</html>
"""
