# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Walks the Dojo from the states the screenshots are taken from, pressing only what opens something, and reports which of the controls its templates describe can be reached, by which presses, and which cannot.

    python scripts/dojo_walk.py                  # from every starting page
    python scripts/dojo_walk.py --start trial    # from one of them

It is a graph: a node is a page as a state left it plus the presses made since, and a press is an edge. Taking a picture is not part of the walk, since it changes nothing. What counts as shown, and what to press for a hidden control, are Tutorial Mode's own functions (`frontend/src/lib/sensai/tour-controls.ts`), bundled and run in the page, so a control this cannot reach is one a tour cannot either. It needs the built Dojo and `npm ci` in `frontend/`.
"""

import argparse
import http.client
import json
import shutil
import subprocess
import tempfile
import threading
import urllib.parse
from collections.abc import Callable, Generator, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, suppress
from functools import partial
from pathlib import Path
from queue import SimpleQueue

import gen_dojo_screenshots as shots
from playwright.sync_api import Browser, Page, sync_playwright
from playwright.sync_api import Error as PlaywrightError
from pydantic import BaseModel, ConfigDict
from rich.console import Console
from rich.markup import escape
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table
from tabulate import tabulate

from mujoco_mojo.utils.sensai.tools import ui_map
from mujoco_mojo.utils.sensai.tools.tour import PageControl

console = Console()

MAX_PRESSES = 4
"""The most presses made from a starting page."""

MAX_NAME = 60
"""Where the browser cuts a control's name (`MAX_NAME` in `tour-controls.ts`)."""

CLICK_MS = 3000
SETTLE_MS = 700
"""The longest a press is given to take effect."""

QUIET_MS = 150
"""How long the page has to stay unchanged, with nothing asked of the server and unanswered, to count as at rest."""

TRIAL_PAGES = {
    "trial-sampled": shots.TRIAL_SAMPLED,
    "trial-failed": shots.TRIAL_FAILED,
    "trial-error": shots.TRIAL_ERROR,
}
"""Trials that show what the plain one does not, each started like it."""

LOOK_SCRIPT = """
({ wanted, openers }) => {
  const key = (c) => `${c.area}\\n${c.name}`.toLowerCase();
  const listed = mojoWalk.listControls();
  // a button under something else, such as the Signal Lab's overlay, cannot be pressed from here
  const onTop = (el) => {
    el.scrollIntoView({ block: "center", inline: "center" });
    const box = el.getBoundingClientRect();
    const hit = document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2);
    return hit !== null && el.contains(hit);
  };
  const byKey = new Map(listed.map((c) => [key(c), c]));
  const shown = [], drawn = [], ways = new Map();
  // one of several alike may be in a list that is not listed, such as a trial's link, and is found by its id
  const ids = new Map();
  for (const box of document.querySelectorAll("[data-tour-key]")) {
    for (const el of [box, ...box.querySelectorAll(mojoWalk.CLICKABLE)]) {
      if (!el.matches(mojoWalk.CLICKABLE)) continue;
      const name = key({ name: mojoWalk.controlName(el), area: mojoWalk.controlArea(el) });
      if (!ids.has(name)) ids.set(name, box.getAttribute("data-tour-key"));
    }
  }
  const byId = (control) => {
    const id = ids.get(key(control));
    if (id === undefined) return;
    const items = mojoWalk.findControls({ name: control.name, area: control.area, id });
    if (!items.length) return;
    if (items.some((el) => mojoWalk.isShown(el))) return { shown: true };
    const first = mojoWalk.findOpeners(items[0])[0];
    if (first) ways.set(`${control.name}\\n${control.area}`, { name: control.name, area: control.area, itself: false, id });
    return { shown: false };
  };
  for (const control of wanted) {
    const found = byKey.get(key(control)) ?? (control.kind ? byId(control) : undefined);
    if (found) drawn.push(key(control));
    if (found?.shown) { shown.push(key(control)); continue; }
    if (found?.opener) ways.set(`${found.opener}\\n${control.area}`, { name: control.name, area: control.area, itself: false });
    else if (!found) {
      // not built yet, so press what its template declares, else what opens its panel
      const declared = mojoWalk.findUnbuiltOpeners(control)[0];
      const opener = declared
        ? { name: mojoWalk.controlName(declared), area: mojoWalk.controlArea(declared) }
        : listed.find((c) => c.name.toLowerCase() === openers[control.area]?.toLowerCase());
      if (opener) ways.set(`${opener.name}\\n${opener.area}`, { name: opener.name, area: opener.area, itself: true });
    }
  }
  const presses = [];
  for (const way of ways.values()) {
    const target = mojoWalk.findControl(way);
    if (!target) continue;
    const first = mojoWalk.findOpeners(target)[0] ?? (way.itself ? target : null);
    // one that is not drawn, such as a filter with nothing to choose between, is hidden and not covered
    if (first && mojoWalk.isShown(first)) presses.push({ ...way, label: mojoWalk.controlName(first), at: mojoWalk.controlArea(first), covered: !onTop(first) });
  }
  return { shown, drawn, presses };
}
"""

COUNT_SCRIPT = """
(() => {
  window.mojoPending = 0;
  const real = window.fetch;
  window.fetch = (...args) => {
    window.mojoPending += 1;
    return real(...args).finally(() => { window.mojoPending -= 1; });
  };
})();
"""
"""Counts the requests the page has not had an answer to, for `REST_SCRIPT`."""

REST_SCRIPT = """
({ cap, quiet }) => new Promise((done) => {
  let timer;
  const finish = () => { watcher.disconnect(); clearTimeout(timer); clearTimeout(limit); done(); };
  // a fade changes nothing in the page's structure, and lies over what is under it until it ends. a spinner never ends
  const moving = () => document.getAnimations().some((a) => a.playState === "running" && a.effect?.getComputedTiming().endTime !== Infinity);
  const wait = () => { clearTimeout(timer); timer = setTimeout(() => (window.mojoPending || moving() ? wait() : finish()), quiet); };
  const watcher = new MutationObserver(wait);
  watcher.observe(document, { subtree: true, childList: true, attributes: true });
  const limit = setTimeout(finish, cap);
  wait();
})
"""

PRESS_SCRIPT = """
(press) => {
  const target = mojoWalk.findControl(press);
  if (!target) return null;
  const el = mojoWalk.findOpeners(target)[0] ?? (press.itself ? target : null);
  // a list or table is what a tour rings, and one of its entries is what gets pressed
  if (!el || el.matches('button, a, input, select, summary, [role="button"], [role="switch"]')) return el;
  return el.querySelector("[data-tour-key]:enabled") ?? el;
}
"""


SCALE_TEMPLATE = "walk/scale"
EXAMPLE_LAB = "walk/every-picker"

TEMPLATE_GRAPH: shots.LabGraph = shots.lab_graph(
    [
        shots.lab_node(
            1,
            "Template/template_in",
            (40, 60),
            (180, 80),
            properties={"label": "in"},
            outputs=("signal",),
        ),
        shots.filter_node(2, "Arithmetic/scale", (260, 60), {"factor": 100}),
        shots.lab_node(
            3,
            "Template/template_out",
            (500, 60),
            (180, 80),
            properties={"label": "out"},
            inputs=("signal",),
        ),
    ],
    [(1, 0, 2, 0), (2, 0, 3, 0)],
)

EXAMPLE_GRAPH: shots.LabGraph = shots.lab_graph(
    [
        shots.signal_in(1, (40, 60), "Bodies/box1/xvelp:x"),
        shots.lab_node(
            2,
            "Signal/variable",
            (40, 240),
            (220, 80),
            properties={"name": "Trial/number"},
            outputs=("value",),
        ),
        shots.filter_node(3, "Vector/rotation", (340, 40), {}, height=130),
        shots.filter_node(4, "Vector/translation", (340, 240), {}, height=110),
        shots.lab_node(
            5,
            "Template/template_ref",
            (620, 60),
            (200, 80),
            properties={"name": SCALE_TEMPLATE, "graph": TEMPLATE_GRAPH},
            inputs=("in",),
            outputs=("out",),
        ),
        shots.signal_out(6, (880, 60), "scaled"),
    ],
    [(1, 0, 3, 0), (3, 0, 4, 0), (4, 0, 5, 0), (5, 0, 6, 0)],
)
"""A lab holding each kind of node that has a picker: a variable, a rotation, a translation and a template."""


def profile(changes: dict[str, object]) -> dict[str, object]:
    """A saved profile of one tab: the screenshots' plot, with `changes` put over it."""
    return {
        "version": 2,
        "activeTabIndex": 0,
        "tabs": [{"config": {**shots.PLOT, **changes}}],
    }


def save_examples(base_url: str) -> None:
    """Saves on the Dojo at `base_url` what some controls only show with: a profile that fits the trial and one that does not, a template, a lab of every picker, a lab that does not fit and a deleted one."""
    address = urllib.parse.urlsplit(base_url)

    def send(method: str, path: str, body: object = None) -> None:
        connection = http.client.HTTPConnection(address.netloc, timeout=30)
        try:
            connection.request(
                method,
                path,
                body=None if body is None else json.dumps(body),
                headers={"Content-Type": "application/json"},
            )
            answer = connection.getresponse()
            said = answer.read().decode(errors="replace")
        finally:
            connection.close()
        if answer.status >= 300:
            raise WalkError(f"{method} {path} gave {answer.status}: {said}")

    other = {"Bodies/box9:ke_trans": next(iter(shots.PLOT_Y_AXES.values()))}
    profiles: dict[str, dict[str, object]] = {
        "walk/energy": {},
        "walk/other-job": {"yAxes": other},
        "walk/tip-speeds": shots.POLAR_PLOT,
    }
    for name, changes in profiles.items():
        send("POST", f"/mosaic/api/profiles/{name}", profile(changes))
    for name, graph in (
        (SCALE_TEMPLATE, TEMPLATE_GRAPH),
        (EXAMPLE_LAB, EXAMPLE_GRAPH),
        ("walk/box9-speed", shots.BROKEN_GRAPH),
        ("walk/deleted", shots.LAB_GRAPH),
    ):
        send("POST", f"/mosaic/api/lab/{name}?create=true", graph)
    send("DELETE", "/mosaic/api/lab/walk/deleted")


class Press(BaseModel):
    """An edge of the graph: what is pressed on the way to a control."""

    model_config = ConfigDict(frozen=True)

    name: str
    """The name of the control to press."""
    area: str
    """The area of the page that holds the control."""
    itself: bool
    """Whether the control named is what gets pressed when nothing stands before it, rather than only what is being made visible."""
    id: str = ""
    """Which of several controls alike is meant, when it is one that is only found by its ID."""
    label: str
    """What the pressed control is called."""
    at: str
    """The panel or section the pressed control is in. With `label` it says which button this is."""
    covered: bool = False
    """Whether something lies over the button, so it cannot be pressed from this node."""


class Look(BaseModel):
    """What a node of the graph shows of the controls asked about."""

    shown: list[str] = []
    """The keys of the wanted controls that are on screen."""
    drawn: list[str] = []
    """Those that are on the page, seen or not."""
    presses: list[Press] = []
    """What could be pressed to get at those that are not seen."""


class Start(BaseModel):
    """A page the walk starts from: the states that lead to it, as a shot would take them."""

    name: str
    """The name of the starting point."""
    page: str
    """The page it starts on."""
    job: shots.Job
    """The job the Dojo serves."""
    path: str
    """The address to open."""
    storage: dict[str, str]
    """What the browser's local storage holds."""
    states: tuple[shots.State, ...]
    """The states to go through first."""
    celebrates: bool
    """Whether the page is left to celebrate the finished job."""
    saves: bool = False
    """Whether the server is given `save_examples` before the page is loaded."""


class Route(BaseModel):
    """How a control was reached."""

    start: str
    """The name of the starting point."""
    presses: tuple[str, ...]
    """The labels pressed from there, in order."""


class Found(BaseModel):
    """What the walk found, by the page, area and name of each control."""

    reached: dict[tuple[str, str], Route] = {}
    """The route that first showed each control."""
    drawn: set[tuple[str, str]] = set()
    """The controls that the page built, shown or not."""
    failed: list[str] = []
    """The presses that could not be made."""
    pressed: set[tuple[str, str, str]] = set()
    """The buttons that were pressed, by page, label and panel."""
    covered: set[tuple[str, str, str]] = set()
    """The buttons that were found under something else, named the same way."""


class Step(BaseModel):
    """A node the walk just went to, for whoever shows its progress."""

    start: str
    """The name of the starting point."""
    route: str
    """The presses that lead here."""
    new: int
    """How many controls were reached there for the first time."""
    error: str = ""
    """What went wrong, empty when nothing did."""
    visited: int
    """How many places have been looked at so far."""
    planned: int
    """The nodes of this start gone to, and those known of."""
    reached: int
    """The controls reached so far, from every start."""


class WalkError(RuntimeError):
    """A node of the graph could not be got to."""


Visit = Callable[[Start, tuple[Press, ...], list[PageControl]], Look]
"""Goes to a node, from a fresh page, and says what it shows of the controls given."""


def key(name: str, area: str) -> str:
    """A control as the browser tells one from another."""
    return f"{area}\n{name[:MAX_NAME].rstrip()}".lower()


def identity(control: PageControl) -> tuple[str, str]:
    """The page and key that name a control across the walk."""
    return (control.page or "", key(control.name, control.area))


def page_of(path: str) -> str | None:
    """The mapped page at `path`, or None for one whose controls are not described."""
    if path.startswith("/mosaic/"):
        return "trial_viewer"
    return {"/monitor": "monitor", "/mosaic": "mosaic"}.get(path)


def starts() -> list[Start]:
    """The pages to walk from: every state of the screenshot script on a described page, and the other trials."""
    chosen = [(name, name, None) for name in shots.STATES]
    chosen += [
        (name, "trial", f"/mosaic/{trial}") for name, trial in TRIAL_PAGES.items()
    ]
    found: list[Start] = []
    for name, last, other in chosen:
        states = shots.path_to(last)
        path = other or next(s.path for s in reversed(states) if s.path)
        page = page_of(path)
        if page is None:
            continue
        storage: dict[str, str] = {}
        for step in states:
            storage.update(step.storage)
        found.append(
            Start(
                name=name,
                page=page,
                job=next((s.job for s in reversed(states) if s.job), "monte-carlo"),
                path=path,
                storage=storage,
                states=states,
                celebrates=any(s.celebrates for s in states),
            )
        )
    return found + saved_starts()


def lab_open(page: Page) -> None:
    """Waits for the Signal Lab to draw its nodes, and lays them out so that none lies over another."""
    page.locator(".lab-node").first.wait_for()
    page.locator('button[title^="Format"]').click()
    shots.settle(page, 800)


def saved_starts() -> list[Start]:
    """The trial page over a server with something saved: its plot with several tabs and one closed, and the Lab on the lab of every picker. They come last, so they only look for what nothing else reached."""
    trial = shots.path_to("trial")
    storage: dict[str, str] = {}
    for step in trial:
        storage.update(step.storage)
    in_lab = shots.State(
        name="walk-lab",
        describe="The Signal Lab open on the walk's lab of every picker.",
        reach=lab_open,
        after="trial",
        path=None,
        job=None,
        storage=shots.lab_storage(
            shots.lab_tab("walk-lab", EXAMPLE_LAB, EXAMPLE_GRAPH)
        ),
        frozen_clock=False,
        celebrates=False,
    )
    return [
        Start(
            name=name,
            page="trial_viewer",
            job="monte-carlo",
            path=f"/mosaic/{shots.TRIAL_PLAIN}",
            storage={**storage, **own},
            states=states,
            celebrates=False,
            saves=True,
        )
        for name, own, states in (
            ("saved", shots.plot_tabs_storage(), trial),
            ("saved-lab", in_lab.storage, (*trial, in_lab)),
        )
    ]


def described() -> tuple[list[PageControl], dict[str, str], dict[tuple[str, str], str]]:
    """What the templates say: the controls, the control that opens each panel, and what each control says it needs before it shows (by `identity`)."""
    controls: list[PageControl] = []
    openers: dict[str, str] = {}
    needs: dict[tuple[str, str], str] = {}
    for page in ui_map.MAPPED_PAGES:
        html = ui_map.render_page(page)
        controls += [c for c in ui_map.map_controls(html, page) if c.name]
        openers |= {area: opener for opener, area in ui_map.map_openers(html).items()}
        for element in ui_map.elements(html):
            if "data-about" not in element.attributes:
                continue
            whens = [w for w in element.own_and_above("data-tour-when") if w]
            if whens:
                name = element.attributes.get("data-tour", "")
                # the first of a name in a panel is the one the map keeps
                needs.setdefault(
                    (page, key(name, ui_map.area_of(element))), ", then ".join(whens)
                )
    return controls, openers, needs


def walk(
    begin: Sequence[Start],
    controls: Sequence[PageControl],
    visit: Visit,
    tell: Callable[[Step], None] = lambda _step: None,
    found: Found | None = None,
    each: Callable[..., Iterable[Look | WalkError]] = map,
) -> Found:
    """Goes through the graph breadth first from each start, only toward controls not reached yet, adding to `found` when given what an earlier walk found. Each button is pressed once from a start, by the shortest route that shows it, or the routes would multiply. The nodes the same number of presses from a start are visited through `each`, which may do so side by side: what they show is still taken in their order, so the result is the same."""
    found = Found() if found is None else found
    for start in begin:
        level: list[tuple[Press, ...]] = [()]
        planned: set[tuple[str, str]] = set()
        visited = 0
        while level:
            wanted = [
                c
                for c in controls
                if c.page == start.page and identity(c) not in found.reached
            ]
            if not wanted:
                break
            further: list[tuple[Press, ...]] = []
            looks = each(partial(attempt, visit, start, wanted), level)
            for index, (presses, look) in enumerate(zip(level, looks, strict=True)):
                visited += 1
                route = " > ".join(p.label for p in presses)
                new, failure = 0, ""
                if isinstance(look, WalkError):
                    failure = str(look)
                    found.failed.append(
                        f"{' > '.join(filter(None, [start.name, route]))}: {failure}"
                    )
                else:
                    if presses:
                        found.pressed.add(
                            (start.page, presses[-1].label, presses[-1].at)
                        )
                    for control in wanted:
                        name = key(control.name, control.area)
                        if name in look.drawn:
                            found.drawn.add(identity(control))
                        if (
                            name in look.shown
                            and identity(control) not in found.reached
                        ):
                            new += 1
                            found.reached[identity(control)] = Route(
                                start=start.name,
                                presses=tuple(p.label for p in presses),
                            )
                    for press in look.presses if len(presses) < MAX_PRESSES else []:
                        button = (press.label, press.at)
                        if press.covered:
                            found.covered.add((start.page, *button))
                        elif button not in planned:
                            planned.add(button)
                            further.append((*presses, press))
                tell(
                    Step(
                        start=start.name,
                        route=route,
                        new=new,
                        error=failure,
                        visited=visited,
                        planned=visited + len(level) - index - 1 + len(further),
                        reached=len(found.reached),
                    )
                )
            level = further
    return found


def attempt(
    visit: Visit,
    start: Start,
    wanted: list[PageControl],
    presses: tuple[Press, ...],
) -> Look | WalkError:
    """A visit, with what stopped it handed back and not raised, so that one node cannot end those visited beside it."""
    try:
        return visit(start, presses, wanted)
    except WalkError as error:
        return error


def cell(words: str) -> str:
    """`words` as they can stand in a markdown table."""
    return words.replace("|", "\\|")


def report(
    found: Found, controls: Sequence[PageControl], needs: dict[tuple[str, str], str]
) -> str:
    """The walk as markdown: what was not reached first, then the presses that failed, then how each other control was reached."""
    missed: list[list[str]] = []
    reached: list[list[str]] = []
    for control in sorted(controls, key=lambda c: (c.page or "", c.area, c.name)):
        page = control.page or ""
        row = [page, cell(control.area), cell(control.name)]
        route = found.reached.get(identity(control))
        if route is None:
            state = "hidden" if identity(control) in found.drawn else "never drawn"
            missed.append([*row, state, cell(needs.get(identity(control), ""))])
        else:
            reached.append([*row, route.start, cell(" > ".join(route.presses))])
    parts = [
        "# Dojo walk",
        f"Reached {len(reached)} of {len(controls)} described controls.",
        "## Not reached",
        tabulate(
            missed,
            headers=["page", "area", "control", "state", "shows"],
            tablefmt="github",
        )
        if missed
        else "Every control was reached.",
    ]
    if found.failed:
        parts += [
            "## Presses that failed",
            "\n".join(f"- {line}" for line in found.failed),
        ]
    if never := sorted(found.covered - found.pressed):
        parts += [
            "## Buttons never pressed",
            "Something lay over each of these every time it was wanted.",
            "\n".join(
                f"- {page}: {label} ({at or 'no section'})" for page, label, at in never
            ),
        ]
    parts += [
        "## Reached",
        tabulate(
            reached,
            headers=["page", "area", "control", "from", "presses"],
            tablefmt="github",
        ),
    ]
    return "\n\n".join(parts) + "\n"


def bundle_tour_code() -> str:
    """Tutorial Mode's own functions as one script that defines `mojoWalk`."""
    result = subprocess.run(
        [
            "./node_modules/.bin/rolldown",
            "src/lib/sensai/tour-controls.ts",
            "--format",
            "iife",
            "--name",
            "mojoWalk",
        ],
        cwd=shots.ROOT / "frontend",
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def press(page: Page, chosen: Press) -> None:
    """Presses the control on the page."""
    element = page.evaluate_handle(PRESS_SCRIPT, chosen.model_dump()).as_element()
    if element is None:
        raise WalkError(f"there is nothing to press for {chosen.label}")
    try:
        element.click(timeout=CLICK_MS)
    except PlaywrightError as error:
        raise WalkError(
            f"{chosen.label} cannot be pressed: {str(error).splitlines()[0]}"
        ) from error
    shots.settle(page, SETTLE_MS)


def rest(page: Page, ms: int) -> None:
    """Waits for the page to come to rest, at most `ms`. A walk takes no pictures, so what is still fading or sliding does not matter to it."""
    page.evaluate(REST_SCRIPT, {"cap": ms, "quiet": QUIET_MS})


def browser_visit(
    browser: Browser, base_url: str, home: Path, script: str, openers: dict[str, str]
) -> Visit:
    """Visits nodes in `browser`, on the Dojo at `base_url`."""

    def visit(
        start: Start, presses: tuple[Press, ...], wanted: list[PageControl]
    ) -> Look:
        shots.reset_saved_state(home)
        if start.saves:
            save_examples(base_url)
        context, page = shots.new_page(
            browser, "light", start.storage, celebrates=start.celebrates
        )
        try:
            context.add_init_script(COUNT_SCRIPT)
            page.goto(base_url + start.path, wait_until="commit")
            for state in start.states:
                state.reach(page)
            page.add_script_tag(content=script)
            for chosen in presses:
                press(page, chosen)
            asked = [
                {"name": c.name[:MAX_NAME].rstrip(), "area": c.area, "kind": c.kind}
                for c in wanted
            ]
            return Look.model_validate(
                page.evaluate(LOOK_SCRIPT, {"wanted": asked, "openers": openers})
            )
        except PlaywrightError as error:
            raise WalkError(str(error).splitlines()[0]) from error
        finally:
            context.close()

    return visit


@contextmanager
def crew(
    count: int,
    workdir: Path,
    scratch: Path,
    script: str,
    openers: dict[str, str],
    headed: bool = False,
) -> Generator[tuple[Visit, Callable[..., Iterable[Look | WalkError]]]]:
    """`count` threads, each with its own browser, Dojo and home, since visiting a node deletes what the Dojo saved. Gives the visit that runs on whichever of them calls it, and the `map` that hands them nodes."""
    local = threading.local()
    with ExitStack() as dojos:
        waiting: SimpleQueue[tuple[str, Path]] = SimpleQueue()
        for index in range(count):
            home = scratch / f"home-{index}"
            home.mkdir(parents=True, exist_ok=True)
            env = shots.clean_environment(home)
            waiting.put((dojos.enter_context(shots.serve(workdir, env)), home))

        def join() -> None:
            base_url, home = waiting.get()
            local.playwright = sync_playwright().start()
            browser = local.playwright.chromium.launch(
                headless=not headed, args=shots.CHROMIUM_ARGS
            )
            local.visit = browser_visit(browser, base_url, home, script, openers)

        def visit(
            start: Start, presses: tuple[Press, ...], wanted: list[PageControl]
        ) -> Look:
            own: Visit = local.visit
            return own(start, presses, wanted)

        # a browser can only be closed by the thread that opened it, and no thread gets past the barrier until each has one of these
        leaving = threading.Barrier(count)

        def leave(_index: int) -> None:
            leaving.wait()
            local.playwright.stop()

        with ThreadPoolExecutor(count, initializer=join) as pool:
            try:
                yield visit, pool.map
            finally:
                list(pool.map(leave, range(count)))


def progress_bars() -> Progress:
    """The progress bars shown while the walk runs."""
    return Progress(
        SpinnerColumn(),
        TextColumn("{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    )


def follow(
    progress: Progress, overall: TaskID, current: TaskID
) -> Callable[[Step], None]:
    """Shows each step: the bar of all controls, the bar of the start being walked, and a line for what it found or what failed."""
    walking = ""

    def tell(step: Step) -> None:
        nonlocal walking
        if step.start != walking:
            walking = step.start
            progress.reset(current, description=f"from {escape(walking)}")
        progress.update(overall, completed=step.reached)
        progress.update(current, completed=step.visited, total=step.planned)
        where = f"[bold]{escape(step.start)}[/bold] {escape(step.route) or '[dim]as it opens[/dim]'}"
        if step.error:
            progress.console.print(
                f"[red]fail[/red] {where}: [red]{escape(step.error)}[/red]"
            )
        elif step.new:
            progress.console.print(f"[green]{f'+{step.new}':>4}[/green] {where}")

    return tell


def summary(found: Found, controls: Sequence[PageControl]) -> Table:
    """How much of each page the walk reached."""
    table = Table("page")
    for heading in ("reached", "described", "not reached"):
        table.add_column(heading, justify="right")
    for page in dict.fromkeys(c.page or "" for c in controls):
        own = [c for c in controls if (c.page or "") == page]
        got = sum(identity(c) in found.reached for c in own)
        table.add_row(page, f"[green]{got}[/green]", str(len(own)), str(len(own) - got))
    return table


def serve_examples(cache_dir: Path) -> None:
    """A Dojo on the walk's job with what the walk saves in it, until interrupted, to look at by hand."""
    home = cache_dir / "walk-home"
    home.mkdir(parents=True, exist_ok=True)
    env = shots.clean_environment(home)
    # what is left from the last time would be refused as already there
    shots.reset_saved_state(home)
    workdir = shots.cached_job("monte-carlo", cache_dir, env, refresh=False)
    with shots.serve(workdir, env) as base_url:
        save_examples(base_url)
        address = base_url.replace("127.0.0.1", "localhost")
        console.print(
            f"open [bold cyan]{address}/mosaic/{shots.TRIAL_PLAIN}[/bold cyan] (ctrl+c to stop)\n"
            f"saved: the profiles in Saved Profiles, and the labs under walk/ in the Signal Lab ({EXAMPLE_LAB} holds every picker)",
            soft_wrap=True,
        )
        with suppress(KeyboardInterrupt):
            threading.Event().wait()


def main(argv: list[str] | None = None) -> int:
    """Walks the Dojo and reports which described controls were reached."""
    begin = starts()
    parser = argparse.ArgumentParser(
        description="Report which of the Dojo's described controls can be reached."
    )
    parser.add_argument(
        "--start",
        nargs="+",
        choices=[s.name for s in begin],
        help="walk only from these",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=shots.CACHE_DIR / "walk.md",
        help="where to write the report",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=shots.CACHE_DIR,
        help="where the finished jobs are kept",
    )
    parser.add_argument("--headed", action="store_true", help="show the browser")
    parser.add_argument(
        "--workers",
        type=int,
        default=shots.default_workers(),
        help="how many pages to walk at once",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="do not walk: open a Dojo with what the walk saves, to look at by hand",
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.start:
        begin = [s for s in begin if s.name in args.start]
    if args.serve:
        serve_examples(args.cache_dir)
    else:
        run_walk(begin, args)
    return 0


def run_walk(begin: list[Start], args: argparse.Namespace) -> None:
    """Walks from each of `begin` and writes the report."""
    controls, openers, needs = described()
    # a run of a few of the starts is only about their pages
    controls = [c for c in controls if c.page in {s.page for s in begin}]
    script = bundle_tour_code()

    scratch = Path(tempfile.mkdtemp(prefix="dojo-walk-"))
    env = shots.clean_environment(scratch / "home")
    (scratch / "home").mkdir()
    found = Found()
    # the states then wait only for the page to come to rest
    shots.settle = rest
    try:
        with progress_bars() as progress:
            overall = progress.add_task("controls reached", total=len(controls))
            current = progress.add_task("starting the Dojo", total=None)
            tell = follow(progress, overall, current)
            for job in ("monte-carlo", "optimize"):
                group = [s for s in begin if s.job == job]
                if not group:
                    continue
                workdir = shots.cached_job(job, args.cache_dir, env, refresh=False)
                with crew(
                    args.workers, workdir, scratch, script, openers, args.headed
                ) as (visit, each):
                    walk(group, controls, visit, tell, found, each)
    finally:
        shots.settle = shots.wait_out
        shutil.rmtree(scratch, ignore_errors=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report(found, controls, needs), encoding="utf-8")
    console.print(summary(found, controls))
    console.print(
        f"report: [bold cyan]{escape(str(args.out))}[/bold cyan]", soft_wrap=True
    )


if __name__ == "__main__":
    raise SystemExit(main())
