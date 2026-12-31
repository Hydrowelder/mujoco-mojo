# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests of `scripts/dojo_walk.py`, which walks the Dojo to the controls its templates describe. The walk itself is tried on a made up site, so no browser is needed."""

import importlib
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from mujoco_mojo.utils.sensai.tools.tour import PageControl

pytest.importorskip("playwright.sync_api")

SCRIPTS = Path(__file__).parents[2] / "scripts"


@pytest.fixture(scope="module")
def app() -> ModuleType:
    """The script as a module."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(SCRIPTS))
        return importlib.import_module("dojo_walk")


def control(name: str, page: str = "monitor") -> PageControl:
    return PageControl(name=name, area="Jobs", about="", page=page)


def start(app: ModuleType, name: str = "monitor") -> Any:
    return app.Start(
        name=name,
        page="monitor",
        job="monte-carlo",
        path="/monitor",
        storage={},
        states=(),
        celebrates=False,
    )


def button(app: ModuleType, label: str) -> Any:
    return app.Press(name=label, area="Jobs", itself=True, label=label, at="Jobs")


def site(
    app: ModuleType, shows: dict[tuple[str, ...], tuple[list[str], list[str]]]
) -> tuple[Any, list[tuple[str, ...]]]:
    """A visit to a made up site, where `shows` says by the buttons pressed which controls are seen and what can be pressed, and the routes that were gone to."""
    gone: list[tuple[str, ...]] = []

    def visit(_start: object, presses: Any, wanted: list[PageControl]) -> object:
        route = tuple(p.label for p in presses)
        gone.append(route)
        seen, buttons = shows.get(route, ([], []))
        keys = [app.key(c.name, c.area) for c in wanted if c.name in seen]
        return app.Look(
            shown=keys, drawn=keys, presses=[button(app, b) for b in buttons]
        )

    return visit, gone


def test_the_shortest_route_to_each_control_is_kept(app: ModuleType) -> None:
    visit, gone = site(
        app,
        {
            (): (["a"], ["Open", "More"]),
            ("Open",): (["b"], ["More", "Deep"]),
            ("More",): (["c"], []),
            ("Open", "Deep"): (["d"], []),
        },
    )
    found = app.walk([start(app)], [control(n) for n in "abcd"], visit)
    routes = {k[1].split("\n")[1]: r.presses for k, r in found.reached.items()}
    assert routes == {
        "a": (),
        "b": ("Open",),
        "c": ("More",),
        "d": ("Open", "Deep"),
    }
    # each button once, however many routes show it
    assert gone == [(), ("Open",), ("More",), ("Open", "Deep")]


def test_nodes_visited_side_by_side_are_taken_in_their_order(
    app: ModuleType,
) -> None:
    visit, gone = site(
        app,
        {(): ([], ["One", "Two"]), ("One",): (["a"], []), ("Two",): (["a", "b"], [])},
    )

    def backwards(attempt: Any, level: list[Any]) -> list[Any]:
        return [attempt(node) for node in reversed(level)][::-1]

    found = app.walk([start(app)], [control(n) for n in "ab"], visit, each=backwards)
    routes = {k[1].split("\n")[1]: r.presses for k, r in found.reached.items()}
    assert gone == [(), ("Two",), ("One",)]
    assert routes == {"a": ("One",), "b": ("Two",)}


def test_the_walk_stops_once_every_control_is_reached(app: ModuleType) -> None:
    visit, gone = site(app, {(): (["a"], ["Open"])})
    app.walk([start(app), start(app, "again")], [control("a")], visit)
    assert gone == [()]


def test_buttons_that_open_each_other_end(app: ModuleType) -> None:
    visit, gone = site(
        app,
        {(): ([], ["One"]), ("One",): ([], ["Two"]), ("One", "Two"): ([], ["One"])},
    )
    found = app.walk([start(app)], [control("never")], visit)
    assert gone == [(), ("One",), ("One", "Two")]
    assert not found.reached and not found.drawn


def test_a_press_that_fails_is_reported_and_the_walk_goes_on(app: ModuleType) -> None:
    looked, _ = site(app, {(): ([], ["Broken", "Open"]), ("Open",): (["a"], [])})

    def visit(begin: object, presses: Any, wanted: list[PageControl]) -> object:
        if presses and presses[-1].label == "Broken":
            raise app.WalkError("Broken cannot be pressed")
        return looked(begin, presses, wanted)

    found = app.walk([start(app)], [control("a")], visit)
    assert found.failed == ["monitor > Broken: Broken cannot be pressed"]
    assert len(found.reached) == 1


def test_the_report_says_what_was_missed_first(app: ModuleType) -> None:
    hidden, absent, seen = control("hidden | one"), control("absent"), control("seen")
    found = app.Found(
        reached={app.identity(seen): app.Route(start="monitor", presses=("Open",))},
        drawn={app.identity(hidden)},
    )
    text = app.report(
        found, [hidden, absent, seen], {app.identity(absent): "once a trial failed"}
    )
    assert "Reached 1 of 3 described controls." in text
    missed, reached = text.split("## Reached")
    assert "never drawn" in missed and "once a trial failed" in missed
    assert "hidden \\| one" in missed
    assert "Open" in reached and "absent" not in reached


def test_the_walk_starts_where_shots_do(app: ModuleType) -> None:
    begin = {s.name: s for s in app.starts()}
    assert begin["monitor"].page == "monitor"
    assert begin["lab"].page == "trial_viewer" and begin["lab"].states
    assert begin["trial-failed"].path.startswith("/mosaic/")
    # the Morph page's controls are not described
    assert "morph-tab" not in begin


def test_the_templates_give_the_controls_and_what_opens_them(app: ModuleType) -> None:
    controls, openers, needs = app.described()
    assert {c.page for c in controls} == {"monitor", "mosaic", "trial_viewer"}
    assert all(c.name for c in controls)
    assert openers["Plot configuration"] == "Edit Plot Configuration"
    assert needs


def test_a_covered_button_waits_for_a_node_that_shows_it(app: ModuleType) -> None:
    under = button(app, "Under").model_copy(update={"covered": True})

    def visit(_start: object, presses: Any, wanted: list[PageControl]) -> object:
        return app.Look(presses=[under])

    found = app.walk([start(app)], [control("a")], visit)
    text = app.report(found, [control("a")], {})
    assert not found.pressed and not found.failed
    assert "## Buttons never pressed" in text
    assert "- monitor: Under (Jobs)" in text
