"""
Walks the Dojo from the states the screenshots are taken from, pressing only what opens something, and reports which of the controls its templates describe can be reached, by which presses, and which cannot.

    python scripts/dojo_walk.py                  # from every starting page
    python scripts/dojo_walk.py --start trial    # from one of them

It is a graph: a node is a page as a state left it plus the presses made since, and a press is an edge. Taking a picture is not part of the walk, since it changes nothing. What counts as shown, and what to press for a hidden control, are Tutorial Mode's own functions (`frontend/src/lib/sensai/tour-controls.ts`), bundled and run in the page, so a control this cannot reach is one a tour cannot either. It needs the built Dojo and `npm ci` in `frontend/`.
"""

import argparse
import shutil
import subprocess
import tempfile
from collections import deque
from collections.abc import Callable, Sequence
from pathlib import Path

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
  const ids = [...new Set(Array.from(document.querySelectorAll("[data-tour-key]"), (el) => el.getAttribute("data-tour-key")))];
  // one of several alike may be in a list that is not listed, such as a trial's link, and is found by its id
  const byId = (control) => {
    for (const id of ids) {
      const items = mojoWalk.findControls({ name: control.name, area: control.area, id });
      if (!items.length) continue;
      if (items.some((el) => mojoWalk.isShown(el))) return { shown: true };
      const first = mojoWalk.findOpeners(items[0])[0];
      if (first) ways.set(`${control.name}\\n${control.area}`, { name: control.name, area: control.area, itself: false, id });
      return { shown: false };
    }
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

PRESS_SCRIPT = """
(press) => {
  const target = mojoWalk.findControl(press);
  if (!target) return null;
  return mojoWalk.findOpeners(target)[0] ?? (press.itself ? target : null);
}
"""


class Press(BaseModel):
    """An edge of the graph: what is pressed on the way to a control."""

    model_config = ConfigDict(frozen=True)

    name: str
    area: str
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
    drawn: list[str] = []
    """Those that are on the page, seen or not."""
    presses: list[Press] = []
    """What could be pressed to get at those that are not seen."""


class Start(BaseModel):
    """A page the walk starts from: the states that lead to it, as a shot would take them."""

    name: str
    page: str
    job: shots.Job
    path: str
    storage: dict[str, str]
    states: tuple[shots.State, ...]
    celebrates: bool


class Route(BaseModel):
    """How a control was reached."""

    start: str
    presses: tuple[str, ...]


class Found(BaseModel):
    """What the walk found, by the page, area and name of each control."""

    reached: dict[tuple[str, str], Route] = {}
    drawn: set[tuple[str, str]] = set()
    failed: list[str] = []
    pressed: set[tuple[str, str, str]] = set()
    """The buttons that were pressed, by page, label and panel."""
    covered: set[tuple[str, str, str]] = set()
    """The buttons that were found under something else, named the same way."""


class Step(BaseModel):
    """A node the walk just went to, for whoever shows its progress."""

    start: str
    route: str
    new: int
    """How many controls were reached there for the first time."""
    error: str = ""
    visited: int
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
    return found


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
) -> Found:
    """Goes through the graph breadth first from each start, only toward controls not reached yet, adding to `found` when given what an earlier walk found. Each button is pressed once from a start, by the shortest route that shows it, or the routes would multiply."""
    found = Found() if found is None else found
    for start in begin:
        queue: deque[tuple[Press, ...]] = deque([()])
        planned: set[tuple[str, str]] = set()
        visited = 0
        while queue:
            presses = queue.popleft()
            wanted = [
                c
                for c in controls
                if c.page == start.page and identity(c) not in found.reached
            ]
            if not wanted:
                break
            visited += 1
            route = " > ".join(p.label for p in presses)
            new, failure = 0, ""
            try:
                look = visit(start, presses, wanted)
            except WalkError as error:
                failure = str(error)
                found.failed.append(
                    f"{' > '.join(filter(None, [start.name, route]))}: {failure}"
                )
            else:
                if presses:
                    found.pressed.add((start.page, presses[-1].label, presses[-1].at))
                for control in wanted:
                    name = key(control.name, control.area)
                    if name in look.drawn:
                        found.drawn.add(identity(control))
                    if name in look.shown:
                        new += 1
                        found.reached[identity(control)] = Route(
                            start=start.name, presses=tuple(p.label for p in presses)
                        )
                for press in look.presses if len(presses) < MAX_PRESSES else []:
                    button = (press.label, press.at)
                    if press.covered:
                        found.covered.add((start.page, *button))
                    elif button not in planned:
                        planned.add(button)
                        queue.append((*presses, press))
            tell(
                Step(
                    start=start.name,
                    route=route,
                    new=new,
                    error=failure,
                    visited=visited,
                    planned=visited + len(queue),
                    reached=len(found.reached),
                )
            )
    return found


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
    element = page.evaluate_handle(PRESS_SCRIPT, chosen.model_dump()).as_element()
    if element is None:
        raise WalkError(f"there is nothing to press for {chosen.label}")
    try:
        element.click(timeout=CLICK_MS)
    except PlaywrightError as error:
        raise WalkError(
            f"{chosen.label} cannot be pressed: {str(error).splitlines()[0]}"
        ) from error
    page.wait_for_timeout(SETTLE_MS)


def browser_visit(
    browser: Browser, base_url: str, home: Path, script: str, openers: dict[str, str]
) -> Visit:
    """Visits nodes in `browser`, on the Dojo at `base_url`."""

    def visit(
        start: Start, presses: tuple[Press, ...], wanted: list[PageControl]
    ) -> Look:
        shots.reset_saved_state(home)
        context, page = shots.new_page(
            browser, "light", start.storage, celebrates=start.celebrates
        )
        try:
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


def progress_bars() -> Progress:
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


def main(argv: list[str] | None = None) -> int:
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
    args = parser.parse_args(argv)
    if args.start:
        begin = [s for s in begin if s.name in args.start]
    controls, openers, needs = described()
    # a run of a few of the starts is only about their pages
    controls = [c for c in controls if c.page in {s.page for s in begin}]
    script = bundle_tour_code()

    scratch = Path(tempfile.mkdtemp(prefix="dojo-walk-"))
    env = shots.clean_environment(scratch / "home")
    (scratch / "home").mkdir()
    found = Found()
    try:
        with sync_playwright() as playwright, progress_bars() as progress:
            overall = progress.add_task("controls reached", total=len(controls))
            current = progress.add_task("starting the Dojo", total=None)
            tell = follow(progress, overall, current)
            browser = playwright.chromium.launch(
                headless=not args.headed, args=shots.CHROMIUM_ARGS
            )
            for job in ("monte-carlo", "optimize"):
                group = [s for s in begin if s.job == job]
                if not group:
                    continue
                workdir = shots.cached_job(job, args.cache_dir, env, refresh=False)
                with shots.serve(workdir, env) as base_url:
                    visit = browser_visit(
                        browser, base_url, scratch / "home", script, openers
                    )
                    walk(group, controls, visit, tell, found)
            browser.close()
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report(found, controls, needs), encoding="utf-8")
    console.print(summary(found, controls))
    console.print(
        f"report: [bold cyan]{escape(str(args.out))}[/bold cyan]", soft_wrap=True
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
