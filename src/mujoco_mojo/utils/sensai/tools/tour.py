"""The controls on the Dojo page a chat message came from, and the tour of them that shows the user how to do something. The browser lists the controls and plays the tour (`lib/sensai/tour.ts`)."""

from __future__ import annotations

import difflib
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from ..pages import DOJO_PAGES
from .settings_catalog import section_titles, settings

MAX_STEPS = 12
"""The most steps a tour may have."""

_AREA_SEPARATOR = " > "

# the settings button, and the panel it opens
_SETTINGS = "Settings"


class PageControl(BaseModel):
    """One button, link or field of the page."""

    model_config = ConfigDict(frozen=True)

    name: str
    """What it is called: its own label or tooltip."""

    area: str = ""
    """The section or panel it is in, empty when it is in none."""

    shown: bool = False
    """Whether it can be seen now. One that cannot is in a menu or panel that is closed."""

    opener: str = ""
    """What opens the closed panel or section it is in, when the page knows. The browser adds that step itself."""

    about: str = ""
    """What it is for, in a few words, when the name alone does not say."""

    via: str = ""
    """A control of the same area to click first, once the area is open, such as the settings section a setting is in."""

    page: str = ""
    """The Dojo page the templates say it is on, empty when only the browser listed it."""

    opens: str = ""
    """The panel pressing it opens, when the templates say."""

    @property
    def key(self) -> str:
        """How it is written in a tour: its name, after its area when it has one."""
        return f"{self.area}{_AREA_SEPARATOR}{self.name}" if self.area else self.name


class TourStep(BaseModel):
    """One control to click, and why."""

    model_config = ConfigDict(frozen=True)

    name: str
    area: str = ""
    say: str
    page: str = ""
    """The page it is on, when known. The browser opens that page first if it is on another."""


def with_settings(controls: Sequence[PageControl]) -> list[PageControl]:
    """The controls of a page, with every setting added when it has the settings button. The panel builds its rows only once it is open and a section is picked, so the page cannot list them."""
    found = list(controls)
    if not any(control.name == _SETTINGS for control in found):
        return found

    known = {(control.area, control.name) for control in found}
    titles = section_titles()
    for title in titles.values():
        if (_SETTINGS, title) not in known:
            found.append(PageControl(name=title, area=_SETTINGS, opener=_SETTINGS))
    for setting in settings():
        # a secret has no row, and a list or table is not one row to point at
        if setting.secret or setting.kind.startswith(("a list", "a table")):
            continue
        if (_SETTINGS, setting.key) not in known:
            found.append(
                PageControl(
                    name=setting.key,
                    area=_SETTINGS,
                    opener=_SETTINGS,
                    about=setting.label,
                    via=titles[setting.key.split(".")[0]],
                )
            )
    return found


def describe_controls(controls: Sequence[PageControl]) -> str:
    """The controls as a model is shown them, one to a line, with what one is for and whether it is in a closed menu or panel in brackets."""
    lines = []
    for control in controls:
        notes = [control.about] if control.about else []
        if control.page and not control.shown:
            notes.append(f"on the {DOJO_PAGES[control.page].title} page")
        if not control.shown:
            notes.append("not showing yet")
        lines.append(
            f"{control.key}  ({', '.join(notes)})" if notes else f"{control.key}"
        )
    return "\n".join(lines)


def _find(controls: Sequence[PageControl], written: str) -> PageControl:
    """
    The control a model wrote, by its key or, when only one has it, by its name.

    Raises:
        ValueError: If there is no such control, or the name alone does not say which.

    """
    # without the bracketed notes, which a model sometimes copies
    wanted = written.split("  (")[0].strip().casefold()
    for control in controls:
        if control.key.casefold() == wanted:
            return control

    named = [c for c in controls if c.name.casefold() == wanted]
    showing = [c for c in named if c.shown]
    if len(showing) == 1:
        return showing[0]
    if len(named) == 1:
        return named[0]
    if named:
        keys = ", ".join(f'"{c.key}"' for c in named)
        msg = f'"{written}" is the name of several controls: write one of {keys}.'
        raise ValueError(msg)

    close = difflib.get_close_matches(written, [c.key for c in controls], n=5)
    hint = (
        f" The closest are {', '.join(f'"{key}"' for key in close)}." if close else ""
    )
    msg = f'There is no control "{written}" in the list.{hint}'
    raise ValueError(msg)


def resolve_steps(
    controls: Sequence[PageControl],
    names: Sequence[str],
    explanations: Sequence[str],
) -> list[TourStep]:
    """
    The tour a model asked for, checked against the page's controls.

    Raises:
        ValueError: With what to fix: the lists differ in length or are empty or too long, a control is not on the page, the first one cannot be seen yet, or every one only opens a panel that is open.

    """
    if len(names) != len(explanations):
        msg = f"Give one explanation for each control: there are {len(names)} controls and {len(explanations)} explanations."
        raise ValueError(msg)
    if not 1 <= len(names) <= MAX_STEPS:
        msg = f"A tour has between 1 and {MAX_STEPS} steps, not {len(names)}."
        raise ValueError(msg)

    found = [_find(controls, name) for name in names]
    # the browser works out how to reach a control the templates describe
    if not (found[0].shown or found[0].opener or found[0].page):
        msg = f'"{found[0].key}" is not showing yet, so the tour cannot start there. Start with the control that opens it.'
        raise ValueError(msg)

    open_panels = {control.area for control in controls if control.shown}
    # a control inside the panel it is listed as opening is not what opens it
    if all(c.opens in open_panels - {"", c.area} for c in found):
        msg = f'The {found[-1].opens} is open already, so "{found[-1].key}" shows nothing new. Name the control in it that does what was asked, or call no_steps.'
        raise ValueError(msg)

    steps: list[TourStep] = []
    for control, say in zip(found, explanations, strict=True):
        if control.via and not any(step.name == control.via for step in steps):
            steps.append(
                TourStep(
                    name=control.via,
                    area=control.area,
                    say=f"Open the {control.via} section.",
                )
            )
        steps.append(
            TourStep(
                name=control.name,
                area=control.area,
                say=say.strip(),
                page=control.page,
            )
        )
    return steps
