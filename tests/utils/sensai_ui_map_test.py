# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Every button, field, chart and table of a mapped Dojo page has to say what it is (`data-tour`, `data-about`) and how it comes into view, which is all SensAI's Tutorial Mode knows of a page it is not on. A new one added without them fails here, so no tour has to be tried by hand."""

import re
from collections.abc import Callable

import pytest

from mujoco_mojo.utils.sensai.tools.tour import PageControl, resolve_steps
from mujoco_mojo.utils.sensai.tools.ui_map import (
    MAPPED_PAGES,
    TEMPLATES,
    Element,
    area_of,
    elements,
    map_controls,
    render_page,
    with_ui_map,
)

# the longest name the browser keeps (`MAX_NAME` in lib/sensai/tour-controls.ts)
MAX_NAME = 60


def _is_interactive(element: Element) -> bool:
    """Whether a user can click or type in it."""
    attributes = element.attributes
    if element.tag in {"button", "input", "select", "textarea"}:
        return True
    if element.tag == "a":
        return "href" in attributes or ":href" in attributes
    return "@click" in attributes


def _is_display(element: Element) -> bool:
    """Whether it shows results a user may be looking for."""
    return element.tag == "table" or element.attributes.get("id", "").endswith("-chart")


def _covered(element: Element) -> bool:
    # a tour names it by itself, as an entry of the described box around it, or as an
    # entry of the control its list belongs to (data-tour-list). a section's own header is
    # reached as a matter of course
    around = (*element.parents, element)
    # a teleported panel is drawn elsewhere, so nothing outside it describes it
    start = max(
        (at for at, one in enumerate(around) if "x-teleport" in one.attributes),
        default=0,
    )
    return "expander-header" in element.attributes.get("class", "") or any(
        {"data-about", "data-tour-list"} & one.attributes.keys()
        for one in around[start:]
    )


def _label(element: Element) -> str:
    said = {
        name: value[:40]
        for name, value in element.attributes.items()
        if name in {"id", "@click", "aria-label", "title", "x-model", "x-show"}
    }
    return f"<{element.tag} {said}>"


@pytest.fixture(params=sorted(MAPPED_PAGES))
def page(request: pytest.FixtureRequest) -> str:
    assert isinstance(request.param, str)
    return request.param


@pytest.fixture
def found(page: str) -> list[Element]:
    return elements(render_page(page))


@pytest.mark.parametrize(
    "wanted", [_is_interactive, _is_display], ids=["control", "display"]
)
def test_everything_to_point_at_is_described(
    found: list[Element], wanted: Callable[[Element], bool]
) -> None:
    missing = [_label(e) for e in found if wanted(e) and not _covered(e)]

    assert not missing, (
        "give each of these data-tour (its name) and data-about (what it does), put them in an element that has both, or name the control their list belongs to with data-tour-list:\n"
        + "\n".join(missing)
    )


def test_a_list_belongs_to_a_control_of_its_area(
    page: str, found: list[Element]
) -> None:
    controls = map_controls(render_page(page), page)
    described = {(control.area, control.name) for control in controls}

    orphans = {
        f"{area_of(e)} > {e.attributes['data-tour-list']}: line {e.line}"
        for e in found
        if "data-tour-list" in e.attributes
        and (area_of(e), e.attributes["data-tour-list"]) not in described
    }

    assert not orphans, "no control of that name is in that area:\n" + "\n".join(
        sorted(orphans)
    )


def test_a_name_and_what_it_does_go_together(found: list[Element]) -> None:
    half = [
        _label(e)
        for e in found
        if ("data-about" in e.attributes) != ("data-tour" in e.attributes)
        and not e.own_and_above("data-tour-skip")
    ]

    assert not half, "these have only one of data-tour and data-about:\n" + "\n".join(
        half
    )


def test_no_described_control_is_inside_a_skipped_list(found: list[Element]) -> None:
    # one with a kind is found by its ID, skipped list or not
    buried = [
        _label(e)
        for e in found
        if "data-about" in e.attributes
        and e.own_and_above("data-tour-skip")
        and not e.own_and_above("data-tour-kind")
    ]

    assert not buried, (
        "no tour can point at these, so move data-tour-skip onto the rows alone:\n"
        + "\n".join(buried)
    )


def test_every_hidden_part_says_when_it_shows(found: list[Element]) -> None:
    silent = {
        _label(holder)
        for e in found
        if "data-about" in e.attributes
        for holder in (*e.parents, e)
        if {"x-show", "x-if"} & holder.attributes.keys()
        and "data-tour-when" not in holder.attributes
    }

    assert not silent, (
        'add data-tour-when to each, saying when it shows ("" if only the job\'s data decides):\n'
        + "\n".join(sorted(silent))
    )


def test_a_name_is_used_once_in_a_panel_unless_each_has_an_id(
    found: list[Element],
) -> None:
    alike: dict[tuple[str, str], list[Element]] = {}
    for element in found:
        if "data-about" in element.attributes:
            key = (area_of(element), element.attributes.get("data-tour", ""))
            alike.setdefault(key, []).append(element)

    unclear = []
    for (area, name), same in alike.items():
        if len(same) == 1:
            continue
        written: list[str] = []
        for element in same:
            ids = element.own_and_above("data-tour-key")
            bound = element.own_and_above(":data-tour-key")
            if element.own_and_above("data-tour-kind") and (ids or bound):
                written += ids[-1:]
            else:
                unclear.append(f"{area} > {name}: line {element.line} has no ID")
        if len(written) != len(set(written)):
            unclear.append(f"{area} > {name}: the same ID twice")

    assert not unclear, (
        "rename these, or give each data-tour-kind and data-tour-key so that a tour can say which one:\n"
        + "\n".join(unclear)
    )


def test_a_teleported_panel_names_its_area(found: list[Element]) -> None:
    # the browser draws it in the body, where the section around its template is not
    nowhere = set()
    for element in found:
        around = (*element.parents, element)
        jumps = [at for at, one in enumerate(around) if "x-teleport" in one.attributes]
        if (
            jumps
            and "data-about" in element.attributes
            and not any("data-tour-area" in o.attributes for o in around[jumps[-1] :])
        ):
            nowhere.add(_label(element))

    assert not nowhere, (
        "give the panel each of these is in data-tour-area and data-tour-opener:\n"
        + "\n".join(sorted(nowhere))
    )


def test_the_header_has_a_link_a_tour_can_follow_to_the_page(page: str) -> None:
    header = (TEMPLATES / "base.html").read_text(encoding="utf-8")
    heads_for = re.findall(r'data-tour-page="([^"]+)"', header)

    assert any(page in pages.split() for pages in heads_for)


def test_a_trial_is_opened_from_the_mosaic() -> None:
    # the header cannot link to the trial viewer, so a tour goes on to one of these
    links = [
        e
        for e in elements(render_page("mosaic"))
        if e.attributes.get("data-tour-page") == "trial_viewer"
    ]

    assert [e.attributes.get("data-tour") for e in links] == ["Trial tiles"]


def test_a_panel_is_opened_by_a_control_of_the_page(
    page: str, found: list[Element], canvas_buttons: set[str]
) -> None:
    controls = map_controls(render_page(page), page)

    for element in found:
        opener = element.attributes.get("data-tour-opener")
        if opener and opener not in canvas_buttons:
            # found by name in the browser, one of the same area ahead of the rest
            named = [c for c in controls if c.name == opener]
            near = [c for c in named if c.area == area_of(element)]
            assert len(near or named) == 1, opener


def test_a_condition_that_names_a_control_says_to_press_it(
    page: str, found: list[Element]
) -> None:
    names = {c.name for c in map_controls(render_page(page), page)}

    unsaid = set()
    for element in found:
        when = element.attributes.get("data-tour-when", "")
        named = [n for n in names if re.search(rf"\b{re.escape(n)}\b", when)]
        # a bound one names a control after its data, such as a signal's settings button
        said = element.own_and_above("data-tour-opener") + element.own_and_above(
            ":data-tour-opener"
        )
        if named and not said:
            unsaid.add(f"line {element.line}: '{when}' names {', '.join(named)}")

    assert not unsaid, (
        "the browser cannot follow words: add data-tour-opener with the control to press to each:\n"
        + "\n".join(sorted(unsaid))
    )


def test_the_names_are_short_and_the_descriptions_say_something(page: str) -> None:
    controls = map_controls(render_page(page), page)

    assert controls
    for control in controls:
        assert 0 < len(control.name) <= MAX_NAME, control.key
        assert len(control.about.split()) > 2, control.key
        assert "{{" not in control.name + control.about, control.key


def test_the_check_tells_a_described_control_from_an_undescribed_one() -> None:
    html = """
    <button data-tour="Undo" data-about="Takes the last change back"></button>
    <div data-tour="Modes" data-about="Switches the mode"><button></button></div>
    <div data-tour-skip data-tour-list="Modes"><button></button></div>
    <div data-tour-skip><button></button></div>
    <button></button>
    <div @click="open()"></div>
    """

    missing = [e.line for e in elements(html) if _is_interactive(e) and not _covered(e)]

    assert missing == [5, 6, 7]


def test_the_page_asked_from_is_told_what_its_controls_do() -> None:
    listed = PageControl(name="Input", area="Input Distributions", shown=True)

    controls = with_ui_map([listed], "mosaic")

    first = controls[0]
    assert first.shown and first.page == "mosaic"
    assert "sampled input" in first.about
    assert sum(c.key == listed.key for c in controls) == 1


def test_a_tour_from_another_page_says_where_its_control_is() -> None:
    steps = resolve_steps(
        with_ui_map([], "monitor"),
        ["Input Distributions > Draws table"],
        ["Every draw is listed here."],
    )

    assert [(s.name, s.page) for s in steps] == [("Draws table", "mosaic")]


def test_another_page_is_offered_the_controls_of_a_mapped_one() -> None:
    controls = with_ui_map([], "trial_viewer")

    histogram = next(c for c in controls if c.name == "Draws histogram")
    assert histogram.area == "Input Distributions"
    assert histogram.page == "mosaic"
    assert not histogram.shown


LAB_TRIGGER = PageControl(name="Open Signal Lab", area="Plot", shown=True)


def test_a_tour_that_only_opens_an_open_panel_is_refused() -> None:
    canvas = PageControl(name="Lab canvas", area="Signal Lab", shown=True)
    controls = with_ui_map([LAB_TRIGGER, canvas], "trial_viewer")

    with pytest.raises(ValueError, match="open already"):
        resolve_steps(controls, ["Plot > Open Signal Lab"], ["Open the Lab."])
    steps = resolve_steps(
        controls,
        ["Plot > Open Signal Lab", "Signal Lab > Lab canvas"],
        ["Open the Lab.", "Group the nodes."],
    )
    assert [s.name for s in steps] == ["Open Signal Lab", "Lab canvas"]


def test_a_tour_may_open_a_panel_that_is_closed() -> None:
    controls = with_ui_map([LAB_TRIGGER], "trial_viewer")

    steps = resolve_steps(controls, ["Plot > Open Signal Lab"], ["Open the Lab."])

    assert [s.name for s in steps] == ["Open Signal Lab"]


@pytest.mark.parametrize("asked_from", [*sorted(MAPPED_PAGES), "morph"])
def test_each_control_is_listed_once(asked_from: str) -> None:
    keys = [c.key for c in with_ui_map([], asked_from)]

    assert len(keys) == len(set(keys))
