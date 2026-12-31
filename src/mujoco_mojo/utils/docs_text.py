# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""A page of the docs source as plain markdown, for a reader that is not the docs site (SensAI's docs agent reads the docs this way).

The pages in `DOCS_SOURCE_DIR` are written for the docs site, and read as plain text a few lines would mislead: the pictures are image files that do not ship, and some lines are site markup. This removes it:

- a `<figure>` keeps its caption, as a line starting `Figure:`, and loses the image; any other image line, and any `<video>` block, is removed
- HTML comments (notes for the people who maintain the docs) are removed
- a page's front matter (the `---` block of site settings at its top) and its `<style>` and `<script>` blocks are removed
- a row of linked images (the badges at the top of the home page) is removed
- attribute lists after a link (`{ .md-button }`) and icon codes (`:material-open-in-new:`) are removed, except a check and a cross, which become `yes` and `no`
- a key as the site writes it (`++ctrl+shift+f++`) becomes its name (`Ctrl+Shift+F`)

Code blocks are left alone. The code the guides show is already in them: `scripts/gen_docs_source.py` replaces each `--8<--` include with the lines it names when it writes the docs source. It uses only the standard library.
"""

from __future__ import annotations

import re
from pathlib import Path

__all__ = ["clean", "plain_text"]

_FENCE = re.compile(r"^\s*(```|~~~)")
_FRONT_MATTER = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)
_STYLE_OR_SCRIPT = re.compile(r"<(style|script)\b.*?</\1>", re.DOTALL)
_VIDEO = re.compile(r"<video\b.*?</video>", re.DOTALL)
_BADGE_ROW = re.compile(
    r"<p\b[^>]*>\s*(?:<a\b[^>]*>\s*<img\b[^>]*>\s*</a>\s*)+</p>", re.DOTALL
)
_FIGURE_OPEN = re.compile(r"^(?P<indent>\s*)<figure\b[^>]*>\s*$")
_FIGURE_CLOSE = re.compile(r"^\s*</figure>\s*$")
_CAPTION = re.compile(r"<figcaption>(?P<text>.*?)</figcaption>", re.DOTALL)
_IMAGE_LINE = re.compile(r"^\s*!\[[^\]]*\]\([^)]*\)(?:\{[^}]*\})?\s*$")
_IMAGE_INLINE = re.compile(r"!\[(?P<alt>[^\]]*)\]\([^)]*\)(?:\{[^}]*\})?")
_LINK_ATTRS = re.compile(r"(\]\([^)]*\))\{[^}]*\}")
_AUTOREF = re.compile(r"\[(?P<text>[^\]]+)\]\[[\w.]+\]")
"""A cross-reference to the API reference, `[text][package.module.Name]`, which only the site can follow: the text is what a reader sees."""
_ICON = re.compile(r":(?:material|fontawesome|octicons|simple)-[a-z0-9-]+:")
_ICON_WORDS = {":material-check:": "yes", ":material-close:": "no"}
"""Icons that are all a table cell says, so a reader without them needs the word."""
_KEYS = re.compile(r"\+\+(?P<keys>[a-z0-9][a-z0-9-]*(?:\+[a-z0-9-]+)*)\+\+")
"""A key or a combination of keys as the site writes it, such as `++f12++` or `++ctrl+shift+f++`, which the site draws as keycaps."""
_VERSION_LINK = re.compile(
    r"^\[(?:Unreleased|\d+\.\d+\.\d+)\]:\s+\S+$\n?", re.MULTILINE
)
"""The changelog's link definition for a release, which compares it with the one before and says nothing to a reader."""
_FUNCTION_KEY = re.compile(r"f\d+")
_KEY_NAMES = {"slash": "/"}


def _key_name(key: str) -> str:
    """One key of a combination by the name printed on it: `F12`, `Ctrl`, `Page Up`."""
    if key in _KEY_NAMES:
        return _KEY_NAMES[key]
    if _FUNCTION_KEY.fullmatch(key):
        return key.upper()
    return key.replace("-", " ").title()


def _caption_text(html: str) -> str:
    """A figure caption as markdown: the few inline tags the guides use become their markdown, any others are dropped, and the lines become one."""
    text = re.sub(r"<b>(.*?)</b>", r"**\1**", html, flags=re.DOTALL)
    text = re.sub(r"<(?:i|em)>(.*?)</(?:i|em)>", r"*\1*", text, flags=re.DOTALL)
    text = re.sub(r"<code>(.*?)</code>", r"`\1`", text, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", "", text)
    return " ".join(text.split())


def _clean_prose(lines: list[str]) -> list[str]:
    """The lines outside code blocks with the site markup taken out: comments, style and script blocks, badge rows, figures, images, link attributes, cross-references to the API reference (kept as their text), keys (kept as their names) and icons."""
    text = "\n".join(lines)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = _STYLE_OR_SCRIPT.sub("", text)
    text = _BADGE_ROW.sub("", text)
    text = _VIDEO.sub("", text)
    text = _VERSION_LINK.sub("", text)
    out: list[str] = []
    in_figure: list[str] | None = None
    indent = ""
    # split, not splitlines: a blank line at the end of the lines (just before a code block) has to survive
    for line in text.split("\n"):
        if in_figure is not None:
            if _FIGURE_CLOSE.match(line):
                caption = _CAPTION.search("\n".join(in_figure))
                if caption is not None:
                    out.append(f"{indent}Figure: {_caption_text(caption['text'])}")
                in_figure = None
            else:
                in_figure.append(line)
            continue
        opened = _FIGURE_OPEN.match(line)
        if opened is not None:
            in_figure, indent = [], opened["indent"]
            continue
        if _IMAGE_LINE.match(line):
            continue
        line = _IMAGE_INLINE.sub(lambda m: m["alt"], line)
        line = _LINK_ATTRS.sub(r"\1", line)
        line = _AUTOREF.sub(lambda m: m["text"], line)
        line = _KEYS.sub(
            lambda m: "+".join(_key_name(key) for key in m["keys"].split("+")), line
        )
        for icon, word in _ICON_WORDS.items():
            line = line.replace(icon, word)
        # an icon goes with the blanks before it, which a pattern for both would read over and over
        *before, last = _ICON.split(line)
        out.append("".join(part.rstrip() for part in before) + last)
    return out


def clean(text: str) -> str:
    """The text with the site markup removed outside its code blocks, and the blank lines left behind collapsed."""
    text = _FRONT_MATTER.sub("", text, count=1)
    prose: list[str] = []
    result: list[str] = []
    in_code = False

    def flush() -> None:
        result.extend(_clean_prose(prose))
        prose.clear()

    for line in text.splitlines():
        if _FENCE.match(line):
            if not in_code:
                flush()
            result.append(line)
            in_code = not in_code
        elif in_code:
            result.append(line)
        else:
            prose.append(line)
    flush()

    # a removed comment or image leaves its blank lines behind: keep one, outside code
    collapsed: list[str] = []
    in_code = False
    for line in result:
        if _FENCE.match(line):
            in_code = not in_code
        if not in_code and not line.strip() and collapsed and not collapsed[-1].strip():
            continue
        collapsed.append(line.rstrip() if not in_code else line)
    return "\n".join(collapsed).strip("\n") + "\n"


def plain_text(page: Path) -> str:
    """The page at `page` as plain markdown."""
    return clean(page.read_text(encoding="utf-8"))
