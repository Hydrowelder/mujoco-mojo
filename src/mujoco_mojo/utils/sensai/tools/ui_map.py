"""What the Dojo's templates say about their own buttons and fields, so SensAI's Tutorial Mode knows every control of a mapped page: from any page, and whether or not the page has drawn it yet. A control is described where it is written, with `data-tour` (its name) and `data-about` (what it does), and the map is read from the templates each time, so there is no file to keep up to date."""

from __future__ import annotations

from collections.abc import Sequence
from html.parser import HTMLParser
from pathlib import Path

from jinja2 import Environment, FileSystemLoader
from pydantic import BaseModel, ConfigDict

from .tour import PageControl

TEMPLATES = Path(__file__).parents[2] / "layers/dojo/templates"

MAPPED_PAGES = {
    "monitor": "monitor.html",
    "mosaic": "mosaic.html",
    "trial_viewer": "trial_viewer.html",
}
"""The pages whose controls are all described, each with its template."""

_VOID = {"br", "hr", "img", "input", "meta", "link", "source", "wbr", "col"}

_jinja = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=True)
# a page is rendered with none of its data, which cannot be written as JSON
_jinja.filters["tojson"] = lambda *_args, **_kwargs: "null"


class Element(BaseModel):
    """One element of a page and what is around it."""

    model_config = ConfigDict(frozen=True)

    tag: str
    attributes: dict[str, str]
    parents: tuple[Element, ...] = ()
    """The elements it is inside, outermost first."""

    line: int = 0
    """Where it starts in the rendered page."""

    def own_and_above(self, attribute: str) -> list[str]:
        """What `attribute` says on each element around this one and on this one, outermost first."""
        return [
            element.attributes[attribute]
            for element in (*self.parents, self)
            if attribute in element.attributes
        ]


class _Elements(HTMLParser):
    """Every element of a page, those inside a `<template>` included."""

    def __init__(self) -> None:
        super().__init__()
        self.found: list[Element] = []
        self._open: list[Element] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        element = Element(
            tag=tag,
            attributes={name: value or "" for name, value in attrs},
            parents=tuple(self._open),
            line=self.getpos()[0],
        )
        self.found.append(element)
        if tag not in _VOID:
            self._open.append(element)

    def handle_endtag(self, tag: str) -> None:
        if tag in _VOID or not any(element.tag == tag for element in self._open):
            return
        while self._open and self._open.pop().tag != tag:
            pass


def elements(html: str) -> list[Element]:
    """The elements of `html`, in page order."""
    parser = _Elements()
    parser.feed(html)
    return parser.found


def render_page(page: str) -> str:
    """The content of a mapped page, with its template's macros filled in."""
    template = _jinja.get_template(MAPPED_PAGES[page])
    return "".join(template.blocks["content"](template.new_context()))


def _area(element: Element) -> str:
    """The panel or section an element is in, as the browser works it out (`controlArea`)."""
    for attribute in ("data-tour-area", "data-toc"):
        if names := element.own_and_above(attribute):
            return names[-1]
    return ""


def map_controls(html: str, page: str) -> list[PageControl]:
    """The described controls of `html`, each name once in an area. What `data-tour-when` says on or around one is added to what it does."""
    found: dict[tuple[str, str], PageControl] = {}
    for element in elements(html):
        about = element.attributes.get("data-about")
        if about is None:
            continue
        name = element.attributes.get("data-tour", "")
        area = _area(element)
        # an empty one says only that the job's data decides, which needs no words
        whens = "".join(
            f", only {when}" for when in element.own_and_above("data-tour-when") if when
        )
        found.setdefault(
            (area, name),
            PageControl(name=name, area=area, about=f"{about}{whens}", page=page),
        )
    return list(found.values())


def map_openers(html: str) -> dict[str, str]:
    """The panel each control of `html` opens, by the control's name."""
    return {
        element.attributes["data-tour-opener"]: element.attributes["data-tour-area"]
        for element in elements(html)
        if element.attributes.get("data-tour-opener")
        and element.attributes.get("data-tour-area")
    }


def with_ui_map(controls: Sequence[PageControl], page: str | None) -> list[PageControl]:
    """The controls of a page, with what the templates say: those of `page` are told what they do, and every other described control is added."""
    found = list(controls)
    listed = {(control.area, control.name): at for at, control in enumerate(found)}
    # the page asked from goes first, so that its control wins one of the same name elsewhere
    openers: dict[str, str] = {}
    for mapped in sorted(MAPPED_PAGES, key=lambda other: other != page):
        html = render_page(mapped)
        openers |= map_openers(html)
        for control in map_controls(html, mapped):
            at = listed.get((control.area, control.name))
            if at is None:
                listed[(control.area, control.name)] = len(found)
                found.append(control)
            elif mapped == page:
                found[at] = found[at].model_copy(
                    update={"about": control.about, "page": mapped}
                )
    return [
        control.model_copy(update={"opens": openers[control.name]})
        if control.name in openers
        else control
        for control in found
    ]
