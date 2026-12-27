"""Every button, field, chart and table of a mapped Dojo page has to say what it is (`data-tour`, `data-about`) and how it comes into view, which is all SensAI's Tutorial Mode knows of a page it is not on. A new one added without them fails here, so no tour has to be tried by hand."""

import re
from collections.abc import Callable

import pytest

from mujoco_mojo.utils.sensai.tools.tour import PageControl, resolve_steps
from mujoco_mojo.utils.sensai.tools.ui_map import (
    MAPPED_PAGES,
    TEMPLATES,
    Element,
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
    # a section's own header is reached by the tour as a matter of course, and a list
    # filled from data is left out on purpose
    around = (*element.parents, element)
    # a teleported panel is drawn elsewhere, so nothing outside it describes it
    start = max(
        (at for at, one in enumerate(around) if "x-teleport" in one.attributes),
        default=0,
    )
    return "expander-header" in element.attributes.get("class", "") or any(
        {"data-about", "data-tour-skip"} & one.attributes.keys()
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
        "give each of these data-tour (its name) and data-about (what it does), or put them in an element that has both (data-tour-skip for a list filled from data):\n"
        + "\n".join(missing)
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
    page: str, found: list[Element]
) -> None:
    controls = map_controls(render_page(page), page)

    for element in found:
        if opener := element.attributes.get("data-tour-opener"):
            # found by name alone in the browser, so it has to be the only one
            assert [c.name for c in controls].count(opener) == 1, opener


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
    <div data-tour-skip><button></button></div>
    <button></button>
    <div @click="open()"></div>
    """

    missing = [e.line for e in elements(html) if _is_interactive(e) and not _covered(e)]

    assert missing == [5, 6]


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
