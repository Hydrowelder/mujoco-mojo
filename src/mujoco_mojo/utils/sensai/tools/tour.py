# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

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

# what the ID of each kind of repeated control is (`data-tour-kind` in the templates)
_KIND_IDS = {
    "trial": "the trial's number",
    "signal": "the signal's full name",
    "node": "the node, such as n3",
    "setting": "the setting's name",
    "picker": "which picker",
    "metric": "the metric's name",
}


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

    kind: str = ""
    """What there is one of this control for each of, such as a trial or a node, when there are several alike. A tour says which by its ID."""

    ids: tuple[str, ...] = ()
    """The IDs the templates give it, when they are known without the page's data."""

    entries: bool = False
    """Whether it holds choices a tour can point at one of, such as a dropdown's, each said by the words on it."""

    @property
    def key(self) -> str:
        """How it is written in a tour: its name, after its area when it has one."""
        return f"{self.area}{_AREA_SEPARATOR}{self.name}" if self.area else self.name


class TourStep(BaseModel):
    """One control to click, and why."""

    model_config = ConfigDict(frozen=True)

    name: str
    """The name of the control."""
    area: str = ""
    """The area of the page that holds it."""
    say: str
    """What the card says."""
    page: str = ""
    """The page it is on, when known. The browser opens that page first if it is on another."""

    id: str = ""
    """Which one of several controls alike, such as a trial's number, or which choice of a control with entries. The browser points at that one or at none."""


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
        if control.kind:
            which = _KIND_IDS.get(control.kind, "which one")
            among = f": {', '.join(control.ids)}" if control.ids else ""
            notes.append(
                f"one for each {control.kind}, add {which} in square brackets{among}"
            )
        elif control.entries:
            notes.append("has entries")
        lines.append(
            f"{control.key}  ({', '.join(notes)})" if notes else f"{control.key}"
        )
    return "\n".join(lines)


def _find(controls: Sequence[PageControl], written: str) -> PageControl:
    """The control a model wrote, by its key or, when only one has it, by its name.

    Returns:
        The control.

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


def _find_one(controls: Sequence[PageControl], written: str) -> tuple[PageControl, str]:
    """The control a model wrote and, when it is one of several alike, the ID of the one meant.

    Returns:
        The control and the ID.

    Raises:
        ValueError: If there is no such control, a single control was given an ID, the ID is not one of those it has, or a trial's control was given no number.

    """
    text = written.split("  (")[0].strip()
    # a control followed by which one of its kind, as in `Failed Trials > Trial [7]`, though a control may have brackets in its own name
    named, bracket, inside = text.removesuffix("]").rpartition("[")
    if (
        text.endswith("]")
        and bracket
        and not any(c.key.casefold() == text.casefold() for c in controls)
    ):
        control, item = _find(controls, named), inside.strip()
    else:
        control, item = _find(controls, written), ""

    if item and not (control.kind or control.entries):
        msg = f'"{control.key}" is a single control: write it without [{item}].'
        raise ValueError(msg)
    if control.kind == "trial":
        # the number at the end, so that `trial_07` and `7` are the same trial
        number = item[len(item.rstrip("0123456789")) :]
        if not number:
            msg = f'"{control.key}" is one for each trial: add the trial\'s number, such as "{control.key} [7]". When no one trial is meant, name the list it is in instead.'
            raise ValueError(msg)
        item = str(int(number))
    if control.kind == "node" and item.isdigit():
        item = f"n{item}"
    if item and control.ids and item not in control.ids:
        msg = f'"{control.key}" has no [{item}]: write one of {", ".join(control.ids)}.'
        raise ValueError(msg)
    return control, item


def resolve_steps(
    controls: Sequence[PageControl],
    names: Sequence[str],
    explanations: Sequence[str],
) -> list[TourStep]:
    """The tour a model asked for, checked against the page's controls.

    Returns:
        The steps.

    Raises:
        ValueError: With what to fix: the lists differ in length or are empty or too long, a control is not on the page, the first one cannot be seen yet, or every one only opens a panel that is open.

    """
    if len(names) != len(explanations):
        msg = f"Give one explanation for each control: there are {len(names)} controls and {len(explanations)} explanations."
        raise ValueError(msg)
    if not 1 <= len(names) <= MAX_STEPS:
        msg = f"A tour has between 1 and {MAX_STEPS} steps, not {len(names)}."
        raise ValueError(msg)

    meant = [_find_one(controls, name) for name in names]
    found = [control for control, _ in meant]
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
    for (control, item), say in zip(meant, explanations, strict=True):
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
                id=item,
            )
        )
    return steps
