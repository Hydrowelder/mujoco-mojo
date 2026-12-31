# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""SensAI's Tutorial Mode can only point at a button it can call something (`lib/sensai/tour-controls.ts`), so every button in the Dojo's templates has to have a name."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

import mujoco_mojo

TEMPLATES = Path(mujoco_mojo.__file__).parent / "utils/layers/dojo/templates"

NAMING_ATTRIBUTES = {
    "data-tour",
    "aria-label",
    ":aria-label",
    "title",
    ":title",
    ":data-tour",
}

VOID = {"br", "hr", "img", "input", "meta", "link", "source", "wbr"}


class _Buttons(HTMLParser):
    """Collects the lines of the buttons that have neither a naming attribute nor words on their face."""

    def __init__(self) -> None:
        super().__init__()
        self.unnamed: list[int] = []
        self._line = 0
        self._named = False
        self._open: list[tuple[str, bool]] = []
        """The elements open inside the current button, itself first, each with whether its text is left out of the name."""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag == "button":
            self._line = self.getpos()[0]
            self._named = bool(NAMING_ATTRIBUTES & values.keys()) or "x-text" in values
            self._open = [(tag, False)]
            return
        if not self._open or tag in VOID:
            return
        classes = (values.get("class") or "").split()
        left_out = (
            self._open[-1][1]
            or tag in {"svg", "template"}
            or "tooltip-panel" in classes
        )
        # text filled in by the page names the button too
        if "x-text" in values and not left_out:
            self._named = True
        self._open.append((tag, left_out))

    def handle_startendtag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None: ...

    def handle_endtag(self, tag: str) -> None:
        if not any(name == tag for name, _ in self._open):
            return
        while self._open and self._open.pop()[0] != tag:
            pass
        if tag == "button" and not self._named:
            self.unnamed.append(self._line)

    def handle_data(self, data: str) -> None:
        # a lone symbol such as + names nothing
        if self._open and not self._open[-1][1] and any(c.isalnum() for c in data):
            self._named = True


def unnamed_buttons(html: str) -> list[int]:
    """The line of each button in `html` that has no name."""
    parser = _Buttons()
    parser.feed(html)
    return parser.unnamed


def test_every_button_of_the_dojo_has_a_name() -> None:
    unnamed = [
        f"{path.relative_to(TEMPLATES)}:{line}"
        for path in sorted(TEMPLATES.rglob("*.html"))
        if "static" not in path.parts
        for line in unnamed_buttons(path.read_text(encoding="utf-8"))
    ]

    assert not unnamed, (
        "give these buttons an aria-label or a title (or data-tour, to name one only for Tutorial Mode): "
        + ", ".join(unnamed)
    )


def test_every_panel_names_the_button_that_opens_it(
    canvas_buttons: set[str],
) -> None:
    pages = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted(TEMPLATES.rglob("*.html"))
        if "static" not in path.parts
    )
    openers = re.findall(r'(?<![:\w-])data-tour-opener="([^"]+)"', pages)
    # the opening tag of each panel, whose quoted attributes may hold a `>`
    panels = [
        found.group(0)
        for found in re.finditer(r'<[a-z]+(?:\s+[^\s=>/]+(?:="[^"]*")?)*\s*/?>', pages)
        if "data-tour-area=" in found.group(0)
    ]

    assert len(panels) == pages.count("data-tour-area=")
    for panel in panels:
        assert "data-tour-opener=" in panel, f"this panel has no opener: {panel[:200]}"
    for opener in openers:
        assert opener in canvas_buttons or re.search(
            rf'(data-tour|title|aria-label)="{re.escape(opener)}"', pages
        ), f'no button is named "{opener}"'


def test_every_confirm_button_a_panel_names_is_there() -> None:
    pages = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted(TEMPLATES.rglob("*.html"))
        if "static" not in path.parts
    )

    for name in re.findall(r'data-tour-confirm="([^"]+)"', pages):
        wanted = re.escape(name)
        assert re.search(rf'data-tour="{wanted}"|>\s*{wanted}\s*<', pages), (
            f'no button is named "{name}"'
        )


def test_the_check_tells_a_named_button_from_an_unnamed_one() -> None:
    html = """
    <button title="Undo"><svg></svg></button>
    <button><svg><title>x</title></svg></button>
    <button><span x-text="label"></span></button>
    <button><span class="tooltip-panel">Only a tooltip</span></button>
    <button>+</button>
    <button>Apply</button>
    """

    assert unnamed_buttons(html) == [3, 5, 6]
