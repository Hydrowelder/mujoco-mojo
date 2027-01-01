# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Takes the Dojo screenshots in the docs with Playwright, in the light and the dark theme, so they can be made again whenever the Dojo changes.

It runs `scripts/dojo_screenshots_job.py` to make a Monte Carlo job and an optimization job, starts a Dojo on each with an empty home (so no setting, profile or saved lab of the machine shows), and writes `docs/assets/user-guides/<guide>/<theme>/<name>.webp` for each shot, which is named `<guide>/<name>` after the docs page that shows it. A shot that fails is reported and the rest carry on, so a Dojo that changed under one shot does not stop the others.

The shots are dealt out to several worker processes (`--workers`), each with its own Dojo, home and browser, because the shots are independent and one after another they take minutes.

The shots are the leaves of a tree of states (`state`): each state is a step, such as opening the Signal Lab on a trial's page, taken from the state before it. A shot goes down its path once, in a fresh page, and takes its picture in the light theme and then, switching the open page, in the dark one. So a change to the Dojo that breaks a step is fixed in one place, and no shot depends on another having run.

`--changed-only` takes every shot into a scratch folder and replaces an image in the docs only when it shows something different, so a rerun does not rewrite every image (a Dojo draws the time of each job, and the same page is never quite the same pixels twice). It exits 1 when it replaced any. It also writes a picture of what changed in each image that is not what the last commit holds (cyan pixels for what is new and rose ones for what was there, on black, `docs/assets/user-guides-diff/<guide>/<theme>/<name>.png`, which git ignores and each run empties first), to see at a glance whether a change is real. The last commit, not the image the run replaced, so a change is still shown on the next run, until it is committed. Open `docs/assets/user-guides-diff/index.html` to walk the tree: each state and shot in both themes, and the committed image, the new one and what changed for each that did.

The finished jobs are cached (see `--cache-dir`), because they do not depend on the Dojo: changing the Dojo and taking the shots again reuses them. A job runs again when the scripts that define it change, or with `--refresh-jobs`, which is what to do after changing how the library records a run.

The Dojo ships its own sans font (Roboto), so that does not depend on the machine. Its monospace font does (the Dojo asks for the system's), so `FONT_MONO` pins one for the images.

Setup, once (Playwright's browser is not part of the Python package):

    uv sync
    uv run playwright install chromium

Usage:

    python scripts/gen_dojo_screenshots.py                       # every shot, both themes
    python scripts/gen_dojo_screenshots.py --list                # the shots and what each shows
    python scripts/gen_dojo_screenshots.py --only monitor/view mosaic/plot-editor
    python scripts/gen_dojo_screenshots.py --theme dark
    python scripts/gen_dojo_screenshots.py --scale 2             # twice the pixels, for sharper text
    python scripts/gen_dojo_screenshots.py --workers 1           # one process, to watch a shot with --headed
    python scripts/gen_dojo_screenshots.py --refresh-jobs        # run the jobs again
    python scripts/gen_dojo_screenshots.py --no-changed-only     # rewrite every image (the default rewrites only the ones that changed)
    python scripts/gen_dojo_screenshots.py --headed              # watch it work
    python scripts/gen_dojo_screenshots.py --check               # the browser test CI runs: no image is kept
    python scripts/gen_dojo_screenshots.py --export-labs         # the Signal Lab shots' labs, as your own saved labs to open and edit

The docs pages name each image, so a new shot is a function below with the `shot` decorator, and a figure on the page that points at `<guide>/<theme>/<name>.webp`. Everything here reads the Dojo's own markup (button titles, headings, element ids), so a shot that stops working after a UI change is fixed by finding the new title or heading.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import IO, Literal, Protocol

from dojo_screenshots_report import (
    BEFORE,
    STEPS,
    Node,
    clear_report,
    picture_path,
    write_report,
)
from PIL import Image, ImageChops
from playwright.sync_api import (
    Browser,
    BrowserContext,
    ConsoleMessage,
    FloatRect,
    Locator,
    Page,
    Request,
    Response,
    ViewportSize,
    sync_playwright,
)
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from pydantic import TypeAdapter

from mujoco_mojo.meta import (
    APP_NAME,
    LAB_DIR,
    LAB_TRASH_DIR,
    PROFILES_DIR,
    SENSAI_DIR,
    USER_DIR_VARIABLES,
)
from mujoco_mojo.meta import CACHE_DIR as USER_CACHE_DIR

ROOT = Path(__file__).parents[1]
ASSETS = ROOT / "docs" / "assets" / "user-guides"
CHANGES = ROOT / "docs" / "assets" / "user-guides-diff"
"""Where `--changed-only` puts the report, with a picture of what changed in each image since the last commit (cyan for the new, rose for the old, on black). Git ignores the folder."""

NEW_COLOR = (6, 182, 212)
"""Tailwind's cyan-500, for what the new image has in a picture of a change."""

OLD_COLOR = (244, 63, 94)
"""Tailwind's rose-500, for what the old image had in a picture of a change."""
JOB_SCRIPT = Path(__file__).parent / "dojo_screenshots_job.py"


class Save(Protocol):
    """What a shot is given to take its picture. It saves a whole page, or one element, as the image of the shot, or the area that holds an element and the others given after it (with `CROP_PADDING` around it). `in_view` takes that area from what the window shows now, which an element fixed to the window (a tooltip) needs, and all of it has to be on screen. Without it the area is taken from the whole page, which can be taller than the window."""

    def __call__(
        self, what: Page | Locator, *also: Locator, in_view: bool = False
    ) -> None:
        """Saves a picture of the page or of the given parts of it."""
        ...


Runner = Callable[[Page, Save], None]
"""A shot: it brings the page to the state to show, then saves it."""

ImageFile = Path | IO[bytes]
"""A picture to read: a file, or one held in memory."""

Theme = Literal["light", "dark"]
THEMES: tuple[Theme, ...] = ("light", "dark")
Job = Literal["monte-carlo", "optimize"]

EXAMPLES = ROOT / "src" / "mujoco_mojo" / "examples"

JOB_INPUTS: dict[Job, tuple[Path, ...]] = {
    "monte-carlo": (JOB_SCRIPT, EXAMPLES / "boxes_and_springs" / "simulation.py"),
    "optimize": (
        JOB_SCRIPT,
        EXAMPLES / "boxes_and_springs_optimization" / "simulation.py",
    ),
}
"""The files a job is made from. A cached job is reused only while these are unchanged."""

CACHE_DIR = USER_CACHE_DIR / "dojo-screenshots"
"""Where the finished jobs are kept between runs."""

COMPLETE_MARKER = ".complete"
"""Written beside a cached job once it has finished, so a run that was stopped halfway is never mistaken for one."""

VIEWPORT: ViewportSize = {"width": 1280, "height": 900}
STARTUP_SECONDS = 120
JOB_SECONDS = 1200

FONT_MONO = '"Liberation Mono", Cousine, "DejaVu Sans Mono", Menlo, Consolas, monospace'
"""The monospace font of every shot. The Dojo ships its sans font, but for monospace it asks for the system's (Menlo, Consolas and so on), so a machine that has none of them would otherwise show whichever font its settings point at, and the images would differ from machine to machine."""

PAGE_CSS = f"""
:root {{
  --font-mono: {FONT_MONO};
  --default-mono-font-family: {FONT_MONO};
}}
kbd, .number-input {{ font-family: {FONT_MONO}; }}
.js-plotly-plot text {{ font-family: {FONT_MONO} !important; }}
button[title="SensAI"], button[title="Table of contents"], button[title="Back to top"] {{ visibility: hidden !important; }}
"""
"""The style added to every page. The theme's monospace variables are set on the root, `kbd` and the number inputs name a font of their own, and Plotly draws its text in the generic `monospace` family, which only a rule on its text can change. The SensAI, table of contents and back to top buttons float in the corners of the window, so they would land inside any tall or whole-page picture; the chat shot shows SensAI's again."""

STYLE_SCRIPT = (
    "if (window.top === window) {"
    "document.addEventListener('DOMContentLoaded', () => {"
    "const style = document.createElement('style');"
    f"style.textContent = {json.dumps(PAGE_CSS)};"
    "document.head.appendChild(style);"
    "}); }"
)
"""Adds `PAGE_CSS` to the page before the Dojo draws anything. It skips frames inside the page, so the Optuna Dashboard in the Morph tab keeps its own look."""

PIXEL_TOLERANCE = 32
"""How many levels (of 255) a pixel's color has to change by to count as changed."""

CHANGED_PIXELS = 1000
"""How many changed pixels make an image a different one. A rerun of an unchanged Dojo changes up to several hundred (an edge or a shadow drawn a hair differently, a transition caught at another point); a changed paragraph, a moved panel or a new element changes thousands."""

VERSION_SCRIPT = (
    "if (window.top === window) {"
    "document.addEventListener('DOMContentLoaded', () => {"
    "for (const el of document.querySelectorAll('span')) {"
    "const m = el.children.length === 0 && /^v(\\d+\\.\\d+\\.\\d+)[.+-]\\S+$/.exec(el.textContent.trim());"
    "if (m) el.textContent = 'v' + m[1];"
    "}}); }"
)
"""Shows the footer's version as the release it is heading to (`v2.8.2`, not `v2.8.2.dev2+gf354c449a.d20261111`), so an image does not change with every commit. A release version, with nothing after it, is left as it is, and so is a longer number (`v2.8.10`)."""

CROP_PADDING = 12
"""Pixels added around the area of several elements, so the shadow of a panel and the edge of a button are not cut off."""

CELEBRATED_SCRIPT = (
    "(() => {"
    "const getItem = Storage.prototype.getItem;"
    "Storage.prototype.getItem = function (key) {"
    "return typeof key === 'string' && key.startsWith('mojo_celebrated_') ? '1' : getItem.call(this, key);"
    "};"
    "})();"
)
"""Makes the Monitor think a job's completion was celebrated already (it remembers that under `mojo_celebrated_<start time>`), so a shot does not wait out the confetti and reload. Only the notifications shot, which shows the message the celebration adds, runs without it."""

CHROMIUM_ARGS = ["--font-render-hinting=none"]
"""Turns off font hinting, which headless Chromium on Linux otherwise applies and which can round each glyph's width to whole pixels, so text looks spaced out."""

FROZEN_AFTER_JOB = timedelta(minutes=30)
"""How long after the job finished the browser's clock is frozen for a shot that shows how long ago something happened (the Logs table), so it reads "30m ago" every time and not however long it has been since the cached job was made."""

THEME_SETTLE_MS = 900
ATTEMPTS = 2
"""How many times a shot is tried before it counts as failed: a page that is slow to load the first time (a Dojo that has only just started, a browser with several others beside it) is slow once."""

CONFETTI_SECONDS = 6.5
"""How long a finished job's confetti lasts, which a Monitor shot waits out before it reloads the page."""

TRIAL_PLAIN = "trial_00"
"""A trial that succeeded and has the video: the plot, the distributions, the animation and the trial status come from it."""

TRIAL_SAMPLED = "trial_01"
"""A trial that succeeded and has values drawn from the distributions, so the Distributions table shows a draw that is not the nominal one (`trial_00` is the nominal trial, where every draw equals its nominal value)."""

TRIAL_FAILED = "trial_03"
"""A trial that failed its requirement: the trial status shows the failed requirement."""

TRIAL_ERROR = "trial_06"
"""A trial that raised an error halfway through: its log holds the traceback."""

JUST_NOW = 4_102_444_800_000
"""The time of a chat message in a shot (milliseconds, the year 2100). A time in the future reads "just now" however late the shot is taken, where a fixed past one would read as so many days ago and a time taken from the clock would read "2m ago" in a shot taken a while after the script started."""


# ----- the server and the browser --------------------------------------------


def clean_environment(home: Path) -> dict[str, str]:
    """The environment a Dojo starts in: an empty home with none of the variables that move the user folders (`USER_DIR_VARIABLES`), no `MUJOCO_MOJO_*` variable of the machine, and the settings the shots need."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("MUJOCO_MOJO_") and k not in USER_DIR_VARIABLES
    }
    env.update(
        HOME=str(home),
        USERPROFILE=str(home),
        # the What's Changed window opens over the page on a first launch
        MUJOCO_MOJO_DOJO__SHOW_WHATS_CHANGED="false",
        # and the quick tours' cards
        MUJOCO_MOJO_DOJO__OFFER_MONITOR_TOUR="false",
        MUJOCO_MOJO_DOJO__OFFER_MOSAIC_TOUR="false",
        MUJOCO_MOJO_DOJO__OFFER_TRIAL_VIEWER_TOUR="false",
        MUJOCO_MOJO_DOJO__OFFER_SIGNAL_LAB_TOUR="false",
        # the chat button is only drawn when SensAI is on; the chat shots fill the chat themselves, so no model is called
        MUJOCO_MOJO_SENSAI__ENABLED="true",
        # naming no search model, even as the default, keeps the chat from offering to turn RAG search on, and nothing is indexed or downloaded
        MUJOCO_MOJO_SENSAI__SEARCH_MODEL="none",
        MUJOCO_GL=os.environ.get("MUJOCO_GL", "egl"),
    )
    return env


def free_port() -> int:
    """A local port that nothing is listening on."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def make_job(kind: Job, workdir: Path, env: dict[str, str]) -> None:
    """Runs the job that a shot group shows into `workdir`."""
    print(f"running the {kind} job into {workdir} ...", flush=True)
    subprocess.run(  # noqa: S603, the sample job script
        [sys.executable, str(JOB_SCRIPT), kind, str(workdir)],
        env=env,
        cwd=workdir.parent,
        check=True,
        timeout=JOB_SECONDS,
        stdout=subprocess.DEVNULL,
    )


def job_key(kind: Job) -> str:
    """A short fingerprint of the files `kind` is made from, which changes when any of them does."""
    digest = hashlib.sha256()
    for path in JOB_INPUTS[kind]:
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def cached_job(
    kind: Job, cache_dir: Path, env: dict[str, str], *, refresh: bool
) -> Path:
    """The finished `kind` job in the cache, made first if there is none for the current files (or `refresh`). The Dojo only reads a job, so one cached job serves every run."""
    folder = cache_dir / f"{kind}-{job_key(kind)}"
    workdir = folder / f"{kind}-job"
    if (folder / COMPLETE_MARKER).exists() and not refresh:
        print(f"using the cached {kind} job in {workdir}", flush=True)
        return workdir
    # the earlier jobs of this kind are out of date, or were stopped halfway
    for stale in cache_dir.glob(f"{kind}-*"):
        shutil.rmtree(stale, ignore_errors=True)
    folder.mkdir(parents=True)
    make_job(kind, workdir, env)
    (folder / COMPLETE_MARKER).touch()
    return workdir


def job_ended(workdir: Path) -> datetime:
    """When the job in `workdir` says it finished, which the job script fixes (see its `pin_times`)."""
    status = json.loads((workdir / "job_status.json").read_text())
    elapsed = TypeAdapter(timedelta).validate_python(status["elapsed"])
    return datetime.fromisoformat(status["start_time"]) + elapsed


@contextlib.contextmanager
def serve(workdir: Path, env: dict[str, str]) -> Generator[str]:
    """A Dojo on `workdir`, as its address. It is stopped when the block ends."""
    port = free_port()
    code = "from mujoco_mojo.utils.layers.cli import cli_app; cli_app()"
    process = subprocess.Popen(  # noqa: S603, a Dojo on the sample job
        [
            sys.executable,
            "-c",
            code,
            "dojo",
            str(workdir),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        env=env,
        cwd=workdir.parent,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + STARTUP_SECONDS
        while True:
            if process.poll() is not None:
                raise RuntimeError(
                    f"the Dojo exited with {process.returncode}:\n{process.stderr.read() if process.stderr else ''}"
                )
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/monitor/api/status/job", timeout=2
                ) as response:
                    if response.status == 200:
                        break
            except (urllib.error.URLError, OSError):
                pass
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"the Dojo did not answer within {STARTUP_SECONDS} s"
                )
            time.sleep(0.5)
        yield url
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


def seed_storage(values: dict[str, str]) -> str:
    """A script that puts `values` in the browser's storage before the page's own scripts run, leaving a key alone if the page already wrote it."""
    return (
        f"(() => {{ const values = {json.dumps(values)}; for (const [k, v] of Object.entries(values)) "
        "{ try { if (localStorage.getItem(k) === null) localStorage.setItem(k, v); } catch {} } })();"
    )


def new_page(
    browser: Browser,
    theme: Theme,
    storage: dict[str, str] | None = None,
    scale: float = 1,
    now: datetime | None = None,
    celebrates: bool = False,
) -> tuple[BrowserContext, Page]:
    """A page in a fresh browser context in `theme`, so nothing one shot saved reaches the next. `scale` is how many pixels of the image make one pixel of the page, and `now` freezes the page's date and time (its timers keep running). A finished job is celebrated with confetti and a notification the first time a page sees it, unless `celebrates` is false, which is for every shot but the one that shows the notification."""
    context = browser.new_context(
        viewport=VIEWPORT, color_scheme=theme, device_scale_factor=scale
    )
    if now is not None:
        context.clock.set_fixed_time(now)
    # a sidebar would take width from every shot, so both start closed, and a shot of one opens it in its `storage`
    seeded = {
        "theme": theme,
        "mojo-toc-collapsed": "1",
        "sensai-open": "0",
        **(storage or {}),
    }
    context.add_init_script(seed_storage(seeded))
    context.add_init_script(STYLE_SCRIPT)
    if not celebrates:
        context.add_init_script(CELEBRATED_SCRIPT)
    context.add_init_script(VERSION_SCRIPT)
    return context, context.new_page()


def wait_out(page: Page, ms: int) -> None:
    """Waits `ms`, whatever the page does."""
    page.wait_for_timeout(ms)


settle: Callable[[Page, int], None] = wait_out
"""Gives what a load or a press set moving time to finish, at most `ms`. Every state waits through this, so the walk, which takes no pictures, can put a shorter wait in its place."""


def wait_ready(page: Page) -> None:
    """Waits for the Dojo's own loader to leave, which is when the page is drawn."""
    page.wait_for_function(
        "() => window.Alpine && Alpine.store('dojo') && Alpine.store('dojo').isPageReady === true",
        timeout=60_000,
    )
    # every font the page asked for is loaded, so no text is drawn in a fallback and swapped later
    page.evaluate("document.fonts.ready.then(() => true)")
    settle(page, 600)


def plot_ready(page: Page) -> None:
    """Waits for the trial page's plot to be drawn."""
    wait_ready(page)
    page.wait_for_selector("#plot-area .main-svg", timeout=60_000)
    settle(page, 900)


def popover(page: Page, heading: str) -> Locator:
    """The panel a sidebar button opens (it is moved to the end of the body), found by its heading."""
    return page.locator(
        "body > div.shadow-2xl", has=page.get_by_text(heading, exact=True)
    ).last


def click_sidebar(page: Page, title: str) -> Locator:
    """Presses a button of the plot's sidebar by its tooltip, and returns it, so a picture of the panel it opened can show the button too."""
    # the recording shows around the panels, and playing it differs from one picture to the next
    hold_video(page)
    button = page.locator(f'button[title="{title}"]').first
    button.click()
    page.wait_for_timeout(500)
    return button


def hold_video(page: Page) -> None:
    """Waits for the trial's recording and leaves it paused one second in, so a picture that shows it has the same frame every time."""
    # the recording is a video once its WebM is ready, which takes a few seconds the first time it is asked for
    page.wait_for_function(
        "() => { const v = document.getElementById('media-video-player'); return !!v && v.offsetParent !== null && v.readyState >= 2; }",
        timeout=90_000,
    )
    page.evaluate(
        "() => new Promise((resolve) => { const v = document.getElementById('media-video-player'); v.pause(); v.addEventListener('seeked', () => resolve(true), { once: true }); v.currentTime = 1.0; })"
    )
    page.wait_for_timeout(900)


def section(page: Page, heading: str) -> Locator:
    """The section of a trial page named `heading` (Animation, Distributions, Trial Execution or Logs): its header and what it holds, found by the name the table of contents lists it under."""
    return page.locator(f'div[data-toc="{heading}"]')


def reset_saved_state(home: Path) -> None:
    """Deletes what a shot saved on the server, which keeps profiles, labs, deleted labs and SensAI chats under the home. Without it a second try at a shot finds the profile the first one saved, and saving it again asks whether to overwrite it: the dialog, and the blur behind it, is then what the picture shows."""
    # the empty home holds only Mojo's folders, wherever this platform puts them
    for folder in home.rglob(APP_NAME):
        for saved in (PROFILES_DIR, LAB_DIR, LAB_TRASH_DIR, SENSAI_DIR):
            shutil.rmtree(folder / saved.name, ignore_errors=True)


# ----- what the trial page's plot shows --------------------------------------


KE_SIGNALS = ("Bodies/box1:ke_trans", "Bodies/box1:ke_rot")
"""The two kinetic energy signals of the first box that every plot in the docs shows."""

PLOT_Y_AXES: dict[str, dict[str, object]] = {
    "Bodies/box1:ke_trans": {
        "color": "#00b8db",
        "label": "",
        "width": 3,
        "opacity": 1,
        "filters": [],
        "dash": "solid",
        "marker": "none",
    },
    "Bodies/box1:ke_rot": {
        "color": "#00bc7d",
        "label": "",
        "width": 3,
        "opacity": 1,
        "filters": [],
        "dash": "solid",
        "marker": "none",
    },
}

PLOT: dict[str, object] = {
    "xAxis": {"col": "time", "filters": []},
    "yAxes": PLOT_Y_AXES,
    "refFrame": [None, None],
    "grid": "all",
    "lineMode": "lines+markers",
    "interp": "linear",
    "hover": "closest",
    "title": "Box 1 Energy",
    "xAxisTitle": "",
    "yAxisTitle": "Energy Value",
    "showSpike": True,
    "legendPos": "bottom",
    "rangeX": None,
    "rangeY": None,
    "xScale": "linear",
    "yScale": "linear",
    "xLogBase": None,
    "yLogBase": None,
    "plotType": "cartesian",
    "annotations": [],
    "shapes": [],
    "displayUnitSystem": None,
    "maxPoints": None,
}
"""The plot every trial page in the docs opens with, as the Dojo's own JSON for it. It holds no note, no shape and no filter: a shot changes only the field it is about (`plot_config`), so nothing else is on the plot to distract from it."""

POLAR_PLOT: dict[str, object] = {
    "plotType": "polar",
    # the angle is read in degrees, so the two seconds of a run go once around
    "xAxis": {
        "col": "time",
        "filters": [{"type": "scale", "factor": 180.0, "offset": 0.0}],
    },
    "yAxes": {
        f"Sites/{end}_spring_tip_site/xvelp:m": {**style, "label": label}
        for (end, label), style in zip(
            (("pz", "+Z spring tip"), ("mz", "-Z spring tip")),
            PLOT_Y_AXES.values(),
            strict=True,
        )
    },
    "lineMode": "lines",
    "title": "Spring Tip Speeds",
    "yAxisTitle": "Speed (m/s)",
}
"""What the polar shot puts over `PLOT`: each spring tip's speed winds outward while its spring pushes, then holds a circle."""

NOTES: list[dict[str, object]] = [
    {"x": 0.6859661552121233, "y": 672.1653013037195, "text": "+Z Spring LOC"},
    {"x": 0.8640013262173208, "y": 816.6442835917725, "text": "-Z Spring LOC"},
]
"""The notes of the Notes Editor shot, the only plot that has any."""

SHAPES: list[dict[str, object]] = [
    {
        "type": "vline",
        "x0": 1.276223278920515,
        "color": "#fe9a00",
        "dash": "solid",
        "label": "vertical line",
    },
    {
        "type": "hline",
        "y0": 695.3969926384658,
        "color": "#ff2056",
        "dash": "dash",
        "label": "horizontal line",
    },
    {
        "type": "rect",
        "x0": 0.9390673156177811,
        "x1": 1.239526031214095,
        "y0": 306.38354739481895,
        "y1": 459.7173141331907,
        "color": "#8e51ff",
        "dash": "dashdot",
        "label": "rectangle",
    },
]
"""The shapes of the Shapes Editor shot, the only plot that has any."""


def plot_config(changes: dict[str, object] | None = None) -> dict[str, str]:
    """The saved plot a trial page opens with: `PLOT`, with `changes` (top-level fields) put over it. A shot passes only what it is about, such as `{"shapes": SHAPES}` for the Shapes Editor."""
    config = copy.deepcopy(PLOT)
    config.update(changes or {})
    return {"mojo_mosaic_config": json.dumps(config), "mojo:media:mini": "0"}


def plot_tabs_storage() -> dict[str, str]:
    """`plot_config` with three plot tabs open, the first one showing, and a fourth that was closed, so the strip has its Reopen button."""

    def tab(number: int, title: str) -> dict[str, object]:
        config = copy.deepcopy(PLOT)
        config["title"] = title
        return {
            "id": f"tab-{number}",
            "config": config,
            "data": None,
            "filterFingerprints": {},
            "xAxisFilterFingerprint": "[]",
            "historyStack": [],
            "historyIndex": -1,
            # written as the browser writes JSON, so the tab does not show as unsaved
            "savedSnapshot": json.dumps(config, separators=(",", ":")),
        }

    tabs = [tab(1, "Box 1 Energy"), tab(2, "Box 2 Energy"), tab(3, "Spring Forces")]
    return {
        **plot_config(),
        "mojo:plot:tabs": json.dumps(tabs),
        "mojo:plot:activeTab": "tab-1",
        "mojo:plot:closedTabs": json.dumps([tab(4, "Box Positions")]),
    }


def plot_card(page: Page) -> Locator:
    """The plot's own card: the chart, without the sidebar of buttons beside it."""
    return page.locator("#plot-area").locator("xpath=..")


LAB_NAME = "box1-speed"
"""The name of the lab the Signal Lab shot has open: the docs' example, the speed of `box1` in centimeters per second."""

LabNode = dict[str, object]
LabGraph = dict[str, object]


def lab_node(
    node_id: int,
    kind: str,
    pos: tuple[int, int],
    size: tuple[int, int],
    *,
    properties: dict[str, object] | None = None,
    inputs: tuple[str, ...] = (),
    outputs: tuple[str, ...] = (),
) -> LabNode:
    """One node as a lab saves it. The wires are filled in by `lab_graph`, and the Lab draws each setting from `properties` when it loads the graph."""
    node: LabNode = {
        "id": node_id,
        "type": kind,
        "pos": list(pos),
        "size": list(size),
        "flags": {},
        "order": node_id - 1,
        "mode": 0,
        "properties": properties or {},
    }
    if inputs:
        node["inputs"] = [{"name": n, "type": "series", "link": None} for n in inputs]
    if outputs:
        node["outputs"] = [
            {"name": n, "type": "series", "links": [], "slot_index": i}
            for i, n in enumerate(outputs)
        ]
    return node


def signal_in(node_id: int, pos: tuple[int, int], column: str) -> LabNode:
    """A Signal In node that reads the column."""
    return lab_node(
        node_id,
        "Signal/signal_in",
        pos,
        (240, 78),
        properties={"column": column},
        outputs=("signal",),
    )


def signal_out(
    node_id: int, pos: tuple[int, int], label: str, unit: str = ""
) -> LabNode:
    """A Signal Out node with the given label and unit."""
    return lab_node(
        node_id,
        "Signal/signal_out",
        pos,
        (200, 175),
        properties={
            "label": label,
            "unit": unit,
            "dimension": "",
            "quantity": "",
            "transform_type": "",
            "enumeration_map": "",
        },
        inputs=("signal",),
    )


def filter_node(
    node_id: int,
    kind: str,
    pos: tuple[int, int],
    properties: dict[str, object],
    height: int = 80,
) -> LabNode:
    """A one-in, one-out node such as `Arithmetic/scale` or `Smoothing/gaussian`."""
    return lab_node(
        node_id,
        kind,
        pos,
        (200, height),
        properties=properties,
        inputs=("signal",),
        outputs=("signal",),
    )


def inspector(node_id: int, pos: tuple[int, int], signals: int = 1) -> LabNode:
    """An Inspector with `x` and then one input for each signal it plots."""
    names = tuple("signal" if i == 0 else f"signal{i + 1}" for i in range(signals))
    return lab_node(
        node_id,
        "Display/inspector",
        pos,
        (380, 270 + 20 * (signals - 1)),
        properties={
            "title": "",
            "show_legend": True,
            "style": "lines",
            "x_min": None,
            "x_max": None,
            "y_min": None,
            "y_max": None,
            "log_x": False,
            "log_y": False,
        },
        inputs=("x", *names),
    )


def note(node_id: int, pos: tuple[int, int], text: str) -> LabNode:
    """A Note node holding the text."""
    return lab_node(node_id, "Display/note", pos, (260, 120), properties={"text": text})


def lab_graph(nodes: list[LabNode], wires: list[tuple[int, int, int, int]]) -> LabGraph:
    """A graph from `nodes` and `wires`, each `(from node, its output, to node, its input)`, numbering the links and putting each on the two slots it joins."""
    by_id = {int(str(node["id"])): node for node in nodes}
    links: list[list[object]] = []
    for link_id, (start, out_slot, end, in_slot) in enumerate(wires, 1):
        links.append([link_id, start, out_slot, end, in_slot, "series"])
        outputs = by_id[start]["outputs"]
        inputs = by_id[end]["inputs"]
        if not isinstance(outputs, list) or not isinstance(inputs, list):
            raise TypeError("A node's ports are not lists")
        outputs[out_slot]["links"].append(link_id)
        inputs[in_slot]["link"] = link_id
    return {
        "last_node_id": max(by_id),
        "last_link_id": len(links),
        "nodes": nodes,
        "links": links,
        "groups": [],
        "config": {},
        "extra": {},
        "version": 0.4,
    }


SPEED = "Bodies/box1/xvelp:m"
ACCELERATION = "Sites/box1_rot_site/xaccp:x"
ROTATION_ENERGY = "Bodies/box1:ke_rot"

LAB_GRAPH: LabGraph = lab_graph(
    [
        signal_in(1, (40, 60), SPEED),
        filter_node(2, "Arithmetic/scale", (330, 60), {"factor": 100, "offset": 0}),
        signal_out(3, (600, 40), "speed_cm_s", "cm/s"),
        inspector(4, (330, 230)),
        note(
            5,
            (40, 230),
            "Meters per second are too small to read next to the other plots, so this scales the speed to $\\mathrm{cm/s}$.",
        ),
    ],
    [(1, 0, 2, 0), (2, 0, 3, 0), (2, 0, 4, 1)],
)
"""The graph of that lab, as it is saved: Signal In (`Bodies/box1/xvelp:m`, the speed in meters per second), Scale (a factor of 100) and Signal Out (labeled `speed_cm_s`), with an Inspector drawing the scaled speed and a Note saying why. A tab that holds it is what the Lab opens on."""

SMOOTHING_GRAPH: LabGraph = lab_graph(
    [
        signal_in(1, (40, 60), ACCELERATION),
        filter_node(2, "Smoothing/gaussian", (330, 60), {"width": 0.1}),
        signal_out(3, (600, 40), "accel_smooth", "m/s^2"),
        inspector(4, (330, 230), signals=2),
        note(
            5,
            (40, 230),
            "A Gaussian blur has no lag, so the smoothed line rounds each step without shifting it.",
        ),
    ],
    [(1, 0, 2, 0), (2, 0, 3, 0), (1, 0, 4, 1), (2, 0, 4, 2)],
)
"""A lab that smooths the acceleration of `box1`, with an Inspector drawing the raw and the smoothed signal over each other."""

SPECTRUM_GRAPH: LabGraph = lab_graph(
    [
        signal_in(1, (40, 60), ROTATION_ENERGY),
        lab_node(
            2,
            "Frequency/fft",
            (330, 60),
            (220, 100),
            properties={"window": "hann", "remove_mean": True},
            inputs=("signal",),
            outputs=("amplitude", "frequency"),
        ),
        inspector(3, (330, 230)),
        note(
            4,
            (40, 230),
            "The tallest peak is the frequency most of the signal is made of, which is where a filter's cutoff belongs.",
        ),
    ],
    [(1, 0, 2, 0), (2, 0, 3, 1)],
)
"""A lab that takes the spectrum of the rotational kinetic energy of `box1` and draws it against frequency in an Inspector."""

SPEED_LAB = LAB_NAME
CHECK_LAB = "checks/speed-limit"

CHECK_GRAPH: LabGraph = lab_graph(
    [
        signal_in(1, (40, 60), f"Lab/{SPEED_LAB}/speed_cm_s"),
        lab_node(
            2,
            "Arithmetic/expression",
            (330, 60),
            (240, 100),
            properties={"expression": "a / 100"},
            inputs=("a", "b"),
            outputs=("signal",),
        ),
        signal_out(3, (640, 40), "speed_m_s", "m/s"),
    ],
    [(1, 0, 2, 0), (2, 0, 3, 0)],
)
"""A lab that reads the output of `box1-speed`, so the lineage of that lab shows something that is built on it."""

BROKEN_GRAPH: LabGraph = lab_graph(
    [
        signal_in(1, (40, 60), "Bodies/box9/xvelp:m"),
        filter_node(2, "Arithmetic/scale", (330, 60), {"factor": 100, "offset": 0}),
        filter_node(3, "Smoothing/gaussian", (330, 200), {"width": 0.05}),
        signal_out(4, (600, 260), "speed_cm_s", "cm/s"),
    ],
    [(1, 0, 2, 0), (3, 0, 4, 0)],
)
"""A lab with three things the Lab marks: a signal the trial does not have, a node with nothing wired to its input, and the output of that node, which has nothing to show."""

SAVED_LABS: dict[str, LabGraph] = {
    SPEED_LAB: LAB_GRAPH,
    "boxes/box1-smoothed": SMOOTHING_GRAPH,
    "boxes/box1-spectrum": SPECTRUM_GRAPH,
    CHECK_LAB: CHECK_GRAPH,
}
"""The labs that the saved labs list shows. Each is made through the Dojo's own route, so the list, the lineage and the marks come from what a Dojo makes."""


def lab_tab(tab_id: str, name: str, graph: LabGraph) -> dict[str, object]:
    """A tab of the Lab holding `graph`. The tab has no saved baseline, so the Lab takes the graph as it loads it as the clean one and the tab does not show as changed. It is not marked as holding a saved lab (`savedAs`), since a tab that names one it never read is told the lab was changed somewhere else as soon as the list has it."""
    return {
        "id": tab_id,
        "name": name,
        "graph": graph,
        "savedState": None,
        "dirty": False,
        "viewport": None,
    }


def lab_storage(*tabs: dict[str, object], active: str | None = None) -> dict[str, str]:
    """The browser storage that opens the Signal Lab on `tabs`, the first one showing unless `active` names another. With none it opens on `LAB_GRAPH` in a tab named `SPEED_LAB`."""
    shown = list(tabs) or [lab_tab("screenshot-lab", SPEED_LAB, LAB_GRAPH)]
    return {
        "mojo:lab:open": "1",
        "mojo:lab:tabs": json.dumps(shown),
        "mojo:lab:activeTab": active or str(shown[0]["id"]),
    }


EXPORT_FOLDER = "dev-screenshot"
"""The folder of the user's own saved labs that `export_labs` writes to."""


def export_labs() -> list[Path]:
    """Writes the labs of the shots (the saved ones and the broken one) as saved labs of the user's own, under `EXPORT_FOLDER` in their lab folder, so they can be opened and edited in a Dojo. A lab that reads another's output is changed to read the copy in the folder. A lab that is there already is replaced. Nothing the shots take touches this folder: each shot's Dojo has an empty home of its own."""
    labs = {**SAVED_LABS, "box9-speed": BROKEN_GRAPH}
    written: list[Path] = []
    for name, graph in labs.items():
        text = json.dumps(graph)
        for other in SAVED_LABS:
            text = text.replace(f"Lab/{other}/", f"Lab/{EXPORT_FOLDER}/{other}/")
        path = LAB_DIR / EXPORT_FOLDER / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        written.append(path)
    return written


def seed_labs(page: Page, labs: dict[str, LabGraph] = SAVED_LABS) -> None:
    """Saves `labs` on the Dojo the page is on and has the Lab's list read them, as another browser tab would have saved them."""
    origin = "{0.scheme}://{0.netloc}".format(urllib.parse.urlsplit(page.url))
    for name, graph in labs.items():
        response = page.request.post(
            f"{origin}/mosaic/api/lab/{name}",
            params={"create": "true"},
            data=json.dumps(graph),
            headers={"Content-Type": "application/json"},
        )
        if not response.ok:
            raise RuntimeError(f"saving the lab {name} gave {response.status}")
    page.locator('button[title="Refresh saved labs"]').click()
    settle(page, 600)


# ----- the shots -------------------------------------------------------------


@dataclass(frozen=True)
class State:
    """A step that shots share: what it does to the page its parent `after` left. The states make a tree, and a shot replays the path from the root to its own state on a fresh page, so each starts from the same place."""

    name: str
    """The name of the state."""
    describe: str
    """What the state does."""
    reach: Callable[[Page], None]
    """Does it to the page."""
    after: str | None
    """The state it starts from, or none for a fresh page."""
    path: str | None
    """Where to start, when it differs from the parent's."""
    job: Job | None
    """The job it needs, when it differs from the parent's."""
    storage: dict[str, str]
    """What it adds to the browser's local storage."""
    frozen_clock: bool
    """Whether it needs the browser's clock frozen."""
    celebrates: bool
    """Whether the page is left to celebrate the finished job."""


STATES: dict[str, State] = {}


@dataclass(frozen=True)
class Shot:
    """A leaf of the tree: the states it goes through, and what it then does and saves. The rest is gathered from them, the nearest winning."""

    name: str
    """The name of the shot, which its picture is saved under."""
    job: Job
    """The job the Dojo serves for it."""
    describe: str
    """What the shot shows."""
    run: Runner
    """Takes the picture once the states are reached."""
    states: tuple[State, ...]
    """The states to go through, from the root."""
    storage: dict[str, str]
    """What the browser's local storage holds."""
    path: str
    """Where to start, once the Dojo's address is known. `{trial}` names a trial."""
    frozen_clock: bool
    """Whether the browser's clock is frozen (see `FROZEN_AFTER_JOB`)."""
    celebrates: bool
    """Whether the page is left to celebrate the finished job (see `CELEBRATED_SCRIPT`)."""
    frame: bool = False
    """Whether it is the report's picture of a state, not one the docs show."""


SHOTS: dict[str, Shot] = {}

FRAME_PREFIX = "@"
"""What the name of a state's picture starts with, which no shot's does."""


def state(
    name: str,
    *,
    after: str | None = None,
    path: str | None = None,
    job: Job | None = None,
    storage: dict[str, str] | None = None,
    frozen_clock: bool = False,
    celebrates: bool = False,
) -> Callable[[Callable[[Page], None]], Callable[[Page], None]]:
    """Registers a function as the state `name`, reached from the state `after`, which has to be registered first. A root has no `after` and says which `path` to open. What a state sets (`path`, `job`, `storage`) holds for everything below it unless set again."""

    def register(reach: Callable[[Page], None]) -> Callable[[Page], None]:
        if after is not None and after not in STATES:
            raise ValueError(f"the state {name} comes after {after}, which is not one")
        STATES[name] = State(
            name,
            (reach.__doc__ or "").strip(),
            reach,
            after,
            path,
            job,
            storage or {},
            frozen_clock,
            celebrates,
        )
        return reach

    return register


def path_to(name: str | None) -> tuple[State, ...]:
    """The states from the root down to `name`, in the order they are gone through."""
    found: list[State] = []
    while name is not None:
        found.append(STATES[name])
        name = found[-1].after
    return tuple(reversed(found))


def shot(
    name: str,
    *,
    after: str,
    path: str | None = None,
    storage: dict[str, str] | None = None,
    frozen_clock: bool = False,
) -> Callable[[Runner], Runner]:
    """Registers a function as the shot `name` (`<guide>/<stem>`, written to `<guide>/<theme>/<stem>.webp`), taken from the state `after`. Its docstring says what the shot shows. It is given the page as that state left it, and a `save` that takes a picture of a page or an element."""

    def register(run: Runner) -> Runner:
        states = path_to(after)
        merged: dict[str, str] = {}
        for step in states:
            merged.update(step.storage)
        merged.update(storage or {})
        start = path or next(s.path for s in reversed(states) if s.path)
        SHOTS[name] = Shot(
            name,
            next((s.job for s in reversed(states) if s.job), "monte-carlo"),
            (run.__doc__ or "").strip(),
            run,
            states,
            merged,
            start,
            frozen_clock or any(s.frozen_clock for s in states),
            any(s.celebrates for s in states),
        )
        return run

    return register


def monitor_ready(page: Page) -> None:
    """Waits for the Monitor page to be drawn, its timeline chart included."""
    wait_ready(page)
    page.wait_for_selector("#timeline-chart .main-svg", timeout=60_000)
    settle(page, 900)


def after_celebration(page: Page) -> None:
    """Lets a finished job's confetti end, then reloads, which does not celebrate it a second time. The reload keeps the notification the celebration added."""
    wait_ready(page)
    settle(page, int(CONFETTI_SECONDS * 1000))
    page.reload()
    monitor_ready(page)


# the states the shots are taken from


def versus_control(page: Page) -> Locator:
    """The versus control of the trial header: its switch, its range panel and Apply."""
    return page.locator(
        'div[class~="sm:w-70"]', has=page.locator("button.toggle")
    ).first


@state("monitor", path="/monitor")
def on_monitor(page: Page) -> None:
    """The Monitor page of the finished Monte Carlo job."""
    monitor_ready(page)


@state("celebrated", after="monitor", celebrates=True)
def celebrated(page: Page) -> None:
    """The finished job celebrated once, so its notification is in the history."""
    after_celebration(page)


@state("mosaic", path="/mosaic")
def on_mosaic(page: Page) -> None:
    """The Mosaic landing page of the Monte Carlo job."""
    wait_ready(page)


@state("study", path="/mosaic", job="optimize")
def on_study(page: Page) -> None:
    """The Mosaic landing page of the optimization job."""
    wait_ready(page)


@state("trial", path=f"/mosaic/{TRIAL_PLAIN}", storage=plot_config())
def on_trial(page: Page) -> None:
    """A trial's page with its plot drawn."""
    plot_ready(page)


@state("versus-on", after="trial")
def versus_on(page: Page) -> None:
    """Versus mode switched on and applied, so the plot holds the lines of the trials in its range."""
    control = versus_control(page)
    control.locator("button.toggle").click()
    settle(page, 400)
    # no line of another trial is drawn until the range is applied
    control.get_by_role("button", name="Apply").click()
    try:
        page.wait_for_function(
            "() => document.querySelectorAll('#plot-area .scatterlayer .trace').length > 2",
            timeout=30_000,
        )
    except PlaywrightTimeoutError as error:
        lines = page.evaluate(
            "document.querySelectorAll('#plot-area .scatterlayer .trace').length"
        )
        raise RuntimeError(
            f"the plot still holds {lines} line(s) 30 s after Apply, so none of the other trials' lines was drawn"
        ) from error
    settle(page, 900)


@state("lab", after="trial", storage=lab_storage())
def on_lab(page: Page) -> None:
    """The Signal Lab open on the lab of the docs' example."""
    lab_ready(page, SPEED_LAB)


@state(
    "lab-smoothed",
    after="trial",
    storage=lab_storage(
        lab_tab("screenshot-smoothed", "boxes/box1-smoothed", SMOOTHING_GRAPH)
    ),
)
def on_lab_smoothed(page: Page) -> None:
    """The Signal Lab open on the lab that smooths a signal."""
    lab_ready(page, "box1-smoothed")


@state(
    "lab-spectrum",
    after="trial",
    storage=lab_storage(
        lab_tab("screenshot-spectrum", "boxes/box1-spectrum", SPECTRUM_GRAPH)
    ),
)
def on_lab_spectrum(page: Page) -> None:
    """The Signal Lab open on the lab with an FFT."""
    lab_ready(page, "box1-spectrum")


@state(
    "lab-broken",
    after="trial",
    storage=lab_storage(lab_tab("screenshot-broken", "box9-speed", BROKEN_GRAPH)),
)
def on_lab_broken(page: Page) -> None:
    """The Signal Lab open on a lab with something wrong with it."""
    lab_ready(page, "box9-speed")


@state("morph-tab", path="/morph", job="optimize")
def on_morph(page: Page) -> None:
    """The Morph page with its dashboard frame loaded."""
    wait_ready(page)
    page.frame_locator("#optuna-iframe").locator("body").wait_for(timeout=60_000)
    settle(page, 4000)


# the shots


@shot("monitor/view", after="monitor")
def monitor_view(page: Page, save: Save) -> None:
    """The whole Monitor page for the finished job: progress bar, the six cards, the timeline and the trial lists."""
    save(page)


@shot("dojo/page-frame", after="monitor")
def page_frame(page: Page, save: Save) -> None:
    """The header every page shares: the tool tabs, the toolbar, and the job's owner and workdir."""
    save(page.locator("header"))


@shot("monitor/timeline", after="monitor")
def monitor_timeline(page: Page, save: Save) -> None:
    """The Progress Over Time chart: how many trials were pending, running and finished in each stretch of the job."""
    save(page.locator("section:has(#timeline-chart)"))


@shot("monitor/notifications", after="celebrated")
def notifications(page: Page, save: Save) -> None:
    """The notification history opened from the bell, holding the message the job's completion added, with the bell that opens it."""
    bell = page.locator('button[title="Notification history"]')
    bell.click()
    page.wait_for_timeout(500)
    panel = page.locator(
        "div.card.shadow-2xl", has=page.get_by_text("Notifications", exact=True)
    ).last
    save(bell, panel)


@shot("mosaic/trial-list", after="mosaic")
def trial_list(page: Page, save: Save) -> None:
    """The top of the Mosaic landing page: the header, and a tile for every trial, colored by how it ended."""
    page.wait_for_selector('a[href^="/mosaic/trial_"]')
    page.wait_for_timeout(500)
    # the statistics under the tiles have shots of their own
    save(page.locator("header"), page.locator('section[data-toc="Available Trials"]'))


def statistics_section(page: Page, name: str, *drawn: str) -> Locator:
    """A section of the Mosaic's statistics, by its name in the table of contents, once each of `drawn` (selectors within it) is on the page. The statistics are read from every trial after the page is ready."""
    panel = page.locator(f'section[data-toc="{name}"]')
    for selector in drawn:
        panel.locator(selector).first.wait_for(timeout=60_000)
    page.wait_for_timeout(900)
    return panel


@shot(
    "mosaic/optimization",
    after="study",
    # the job is short, so more trials are averaged than the thirtieth of them the page would take
    storage={
        "mojo:mosaic:optimization": json.dumps(
            {"column": None, "window": 5, "stretches": 3}
        )
    },
)
def optimization_scores(page: Page, save: Save) -> None:
    """The Mosaic's Optimization section: every trial's score with the best so far and a rolling average, how fast it changed over each stretch, and the histogram of the scores."""
    save(
        statistics_section(
            page,
            "Optimization",
            "#score-history-chart .main-svg",
            "tbody tr",
            "#score-histogram-chart .main-svg",
        )
    )


@shot(
    "mosaic/pareto-front",
    after="study",
    # the two metrics the objective trades against each other, not the score against one of them
    storage={
        "mojo:mosaic:pareto": json.dumps(
            {
                "x": "metric:relative_spin",
                "y": "metric:translational_ke",
                "directions": {},
            }
        )
    },
)
def pareto_front(page: Page, save: Save) -> None:
    """The Mosaic's Pareto Front section: every trial by two metrics, with the trials on the front marked."""
    save(statistics_section(page, "Pareto Front", "#pareto-chart .main-svg"))


@shot(
    "mosaic/input-distributions",
    after="mosaic",
    storage={"mojo:input-distribution": "input:pz_stiffness"},
)
def input_distributions(page: Page, save: Save) -> None:
    """The Mosaic's Input Distributions section: the histogram of what the trials drew of one input under its distribution, and the table of the trials with what each drew."""
    save(
        statistics_section(
            page, "Input Distributions", "#input-draws-chart .main-svg", "tbody tr"
        )
    )


@shot("mosaic/requirements", after="mosaic")
def requirements(page: Page, save: Save) -> None:
    """The Mosaic's Requirements section: how many are met, what meeting one takes of the trials counted, a verdict for each, and the choice to count the errored trial."""
    save(statistics_section(page, "Requirements", "tbody tr"))


@shot(
    "mosaic/correlations",
    after="mosaic",
    storage={
        "mojo:correlation-pair": json.dumps(
            {"input": "input:pz_stroke", "output": "metric:spin_rate"}
        ),
        "mojo:curve-fits": json.dumps({"kinds": ["linear"], "pins": {}}),
    },
)
def correlations(page: Page, save: Save) -> None:
    """The Mosaic's correlation matrix with one pair's plot open, its limit and failures marked, and a line fitted to it."""
    save(
        statistics_section(
            page, "Correlations", "#correlation-pair-chart .main-svg", "math"
        )
    )


@shot(
    "mosaic/rules-of-thumb",
    after="mosaic",
    storage={"mojo:rule-output": "metric:spin_rate"},
)
def rules_of_thumb(page: Page, save: Save) -> None:
    """The rule of thumb for a metric with a limit: its formula, when trials pass, what each input is worth, and the formula against what was measured."""
    save(statistics_section(page, "Rules of Thumb", "#rule-chart .main-svg", "math"))


@shot(
    "mosaic/input-pairs",
    after="mosaic",
    storage={
        "mojo:input-pairs": json.dumps(
            {
                "metric": "metric:spin_rate",
                "inputs": ["input:pz_stroke", "input:mz_stroke"],
                "targets": {},
                "size": 2,
            }
        )
    },
)
def input_pairs(page: Page, save: Save) -> None:
    """The pairs of inputs that explain most of a metric, and the map of how the leading two trade off against its limit."""
    save(statistics_section(page, "Input Pairs", "#trade-off-chart .main-svg", "math"))


@shot(
    "mosaic/metric-bounds",
    after="mosaic",
    storage={"mojo:metric-bounds": json.dumps({"metric": "metric:spin_rate"})},
)
def metric_bounds(page: Page, save: Save) -> None:
    """What nearly all trials stay under and over for each metric, and the histogram of one with its limit and bounds."""
    save(statistics_section(page, "Metric Bounds", "#metric-histogram-chart .main-svg"))


@shot("mosaic/view", after="trial")
def mosaic_view(page: Page, save: Save) -> None:
    """A trial's page: the header with the trial navigation and versus, the signal selectors, and the plot with its sidebar."""
    save(page)


@shot("mosaic/plot-tabs", after="trial", storage=plot_tabs_storage())
def plot_tabs(page: Page, save: Save) -> None:
    """The tab strip above the selectors, with three plots open and the button that reopens a closed one."""
    save(page.locator('div[data-toc="Plot"]'))


@shot("mosaic/selector-bar", after="trial")
def selector_bar(page: Page, save: Save) -> None:
    """The selector bar with the Y-axes dropdown open, and the signals that were chosen as chips in its ribbon."""
    ribbon = page.locator(
        "div.card.flex-col", has=page.get_by_text("Y-Axes", exact=True)
    ).last
    # the label is followed by its help icon and then the selector, whose button holds the count of signals
    page.get_by_text("Y-Axes", exact=True).first.locator(
        "xpath=following-sibling::div[2]//button"
    ).first.click()
    menu = ribbon.locator("div.top-full.shadow-2xl:visible").first
    menu.wait_for(state="visible")
    page.wait_for_timeout(700)
    save(ribbon, menu)


@shot("mosaic/signal-config", after="trial")
def signal_config(page: Page, save: Save) -> None:
    """A signal's own settings (label, width, style and its filter stack) opened from its chip in the ribbon, with the chip."""
    # the chip's name is the button that opens the signal's settings
    chip = page.locator("button", has_text=KE_SIGNALS[0]).first
    chip.click()
    page.wait_for_timeout(700)
    save(chip, popover(page, KE_SIGNALS[0]))


@shot("mosaic/versus", after="versus-on")
def versus(page: Page, save: Save) -> None:
    """Versus mode, with the lines of the trials in its range: the trial header that holds the versus control, its range panel open, and the plot."""
    control = versus_control(page)
    control.get_by_text("VS.", exact=False).first.click()
    panel = control.locator("div.panel:visible").first
    panel.wait_for(state="visible")
    page.wait_for_timeout(500)
    # from the trial header (Back to All, the Lab button, the trial selector and the versus control) down, without the page header above it
    trial_header = page.locator(
        "div.pb-4.border-b", has=page.locator('a[href="/mosaic"]')
    ).last
    save(trial_header, panel, plot_card(page))


@shot("mosaic/plot-editor", after="trial")
def plot_editor(page: Page, save: Save) -> None:
    """The Plot Editor panel with the sidebar button that opens it: gridlines, line mode, interpolation, hover, legend, plot type, point limit, units, scales, ranges and titles."""
    button = click_sidebar(page, "Edit Plot Configuration")
    save(button, popover(page, "Plot Editor"))


@shot("mosaic/notes-editor", after="trial", storage=plot_config({"annotations": NOTES}))
def notes_editor(page: Page, save: Save) -> None:
    """The Notes Editor listing two notes, with the plot that draws them at their coordinates and the sidebar button that opens the editor."""
    button = click_sidebar(page, "Manage Notes")
    save(plot_card(page), button, popover(page, "Notes Editor"))


@shot("mosaic/shapes-editor", after="trial", storage=plot_config({"shapes": SHAPES}))
def shapes_editor(page: Page, save: Save) -> None:
    """The Shapes Editor with the plot's three shapes (a vertical line, a horizontal line and a rectangle) drawn on the plot, and the sidebar button that opens the editor."""
    button = click_sidebar(page, "Manage Shapes")
    save(plot_card(page), button, popover(page, "Shapes Editor"))


@shot("mosaic/profiles", after="trial")
def profiles(page: Page, save: Save) -> None:
    """The Saved Profiles panel with one profile saved, in a folder, with the sidebar button that opens it."""
    button = click_sidebar(page, "Saved Profiles")
    panel = popover(page, "Saved Profiles")
    panel.get_by_placeholder("name or folder/name").fill("springs/kinetic-energy")
    panel.get_by_role("button", name="Save", exact=True).click()
    page.wait_for_timeout(900)
    save(button, panel)


@shot("mosaic/share", after="trial")
def share(page: Page, save: Save) -> None:
    """The Share panel: copy a link to the current tab, or add a tab from a link, with the sidebar button that opens it."""
    button = click_sidebar(page, "Share")
    save(button, popover(page, "Share"))


@shot("mosaic/export-options", after="trial")
def export_options(page: Page, save: Save) -> None:
    """The Export Options panel: the image formats, the filtered CSV, the config JSON, the column manifest and the chat history, with the sidebar button that opens it."""
    button = click_sidebar(page, "Download Data or Image")
    save(button, popover(page, "Export Options"))


@shot("mosaic/polar", after="trial", storage=plot_config(POLAR_PLOT))
def polar(page: Page, save: Save) -> None:
    """The plot drawn as a polar chart, with the x signal as the angle."""
    save(page.locator("#plot-area"))


@shot(
    "mosaic/trendify-script",
    after="trial",
    storage={"mojo:json-editor:tab": "python"},
)
def trendify_script(page: Page, save: Save) -> None:
    """The Configuration section under the plot on its Trendify (Python) tab: the plot written as a function, beside the JSON tab."""
    panel = page.locator('div[data-toc="Configuration"]')
    panel.scroll_into_view_if_needed()
    # the script is asked of the server once the tab shows, and the editor that holds it is loaded on first use
    panel.locator("#trendify-script-host .cm-line", has_text="def ").first.wait_for(
        timeout=30_000
    )
    page.wait_for_timeout(900)
    save(panel)


@shot(
    "trial-details/distributions",
    after="trial",
    path=f"/mosaic/{TRIAL_SAMPLED}",
    storage={"mojo:dists:open": "1"},
)
def distributions(page: Page, save: Save) -> None:
    """The Distributions table of a trial with sampled values, with the tooltip of one parameter's distribution and where this trial's draw falls in it."""
    panel = section(page, "Distributions")
    page.get_by_text("pz_stiffness", exact=True).first.wait_for()
    # the section at the top of the window, so it and the tooltip under a row are both on screen
    panel.evaluate("el => el.scrollIntoView({ block: 'start' })")
    page.wait_for_timeout(500)
    # the chart opens from the row's icon, not from its name
    panel.get_by_role("button", name="Distribution of pz_stiffness", exact=True).hover()
    tooltip = page.locator("#dist-pdf-tooltip")
    tooltip.wait_for(state="visible")
    page.wait_for_timeout(900)
    save(panel, tooltip, in_view=True)


@shot(
    "trial-details/animation",
    after="trial",
    storage={
        "mojo:media:show-line": "1",
        "mojo:media:show-frames": "1",
    },
)
def animation(page: Page, save: Save) -> None:
    """The Animation panel showing the trial's recording at a fixed time, with its playback line and frame markers on the plot above."""
    panel = section(page, "Animation")
    panel.scroll_into_view_if_needed()
    hold_video(page)
    plot = page.locator("#plot-area").locator("xpath=..")
    save(plot, panel)


@shot("trial-details/execution", after="trial", path=f"/mosaic/{TRIAL_FAILED}")
def trial_execution(page: Page, save: Save) -> None:
    """Trial Execution for a trial that failed a requirement: the time of each step and each requirement's verdict."""
    panel = section(page, "Trial Execution")
    page.get_by_text("peak_force_in_limits").first.wait_for()
    panel.scroll_into_view_if_needed()
    page.wait_for_timeout(600)
    save(panel)


@shot(
    "trial-details/logs",
    after="trial",
    path=f"/mosaic/{TRIAL_ERROR}",
    frozen_clock=True,
)
def trial_logs(page: Page, save: Save) -> None:
    """The Logs table of the trial that raised an error, with the error's entry."""
    panel = section(page, "Logs")
    page.get_by_text("simulated sensor fault").first.wait_for()
    panel.scroll_into_view_if_needed()
    page.wait_for_timeout(900)
    save(panel)


def lab_ready(page: Page, name: str, *, saved_labs: bool = True) -> None:
    """Waits for the Signal Lab to open on the tab `name`, with `saved_labs` (see `seed_labs`) in its list, and lays its nodes out with Format as a user would. Format leaves notes where they are, so each graph puts them where they fit the formatted layout."""
    page.wait_for_selector("text=Signal Lab", timeout=10_000)
    page.get_by_text(name, exact=True).first.wait_for()
    # the page's own scrollbar track would show as a band beside the overlay
    page.add_style_tag(content="html, body { scrollbar-width: none !important; }")
    if saved_labs:
        seed_labs(page)
    settle(page, 1000)
    page.locator('button[title^="Format"]').click()
    # off the button, which would stay drawn as pressed
    page.mouse.move(700, 850)
    settle(page, 800)
    # what Format laid out is the lab as shown, so its tab does not carry the mark of unsaved changes
    page.evaluate(
        "window.mojoLabRebaseline(); window.mojoLabOnDirtyChange(window.mojoLabHasUnsavedChanges())"
    )
    # an Inspector draws its plot once the server has run the lab
    settle(page, 2500)


@shot(
    "signal-lab/overview",
    after="lab",
    storage=lab_storage(
        lab_tab("screenshot-lab", SPEED_LAB, LAB_GRAPH),
        lab_tab("screenshot-smoothed", "boxes/box1-smoothed", SMOOTHING_GRAPH),
    ),
)
def signal_lab(page: Page, save: Save) -> None:
    """The Signal Lab open on a lab (the speed of `box1` in centimeters per second: Signal In, Scale and Signal Out, an Inspector drawing the result and a Note), with its toolbar, its two tabs and the list of saved labs."""
    save(page)


@shot("signal-lab/add-node", after="lab")
def signal_lab_add_node(page: Page, save: Save) -> None:
    """The list of nodes searched for `greater`, which finds Compare set to `gt`, with what that node does and what each of its choices means beside it."""
    page.locator('button[title^="Add node"]').click()
    page.get_by_placeholder("Search by name or by what it does").fill("greater")
    page.wait_for_timeout(900)
    save(page)


@shot("signal-lab/inspector", after="lab-smoothed")
def signal_lab_inspector(page: Page, save: Save) -> None:
    """A lab that smooths the acceleration of `box1`, with an Inspector drawing the raw and the smoothed signal over each other, and a Note beside it."""
    save(page)


@shot("signal-lab/spectrum", after="lab-spectrum")
def signal_lab_spectrum(page: Page, save: Save) -> None:
    """An FFT node whose amplitude is wired to an Inspector, which draws the spectrum of the rotational kinetic energy of `box1` against frequency."""
    save(page)


@shot("signal-lab/find", after="lab")
def signal_lab_find(page: Page, save: Save) -> None:
    """Find open over the nodes of the lab, with the nodes that match a word."""
    page.locator('button[title^="Find a node"]').click()
    # the box selects its text a moment after it opens, which has to happen before there is any
    page.wait_for_function(
        "() => document.activeElement?.getAttribute('placeholder') === 'Find a node...'"
    )
    page.get_by_placeholder("Find a node...").fill("speed")
    page.wait_for_timeout(700)
    save(page)


@shot("signal-lab/problems", after="lab-broken")
def signal_lab_problems(page: Page, save: Save) -> None:
    """A lab with a signal the trial does not have and a node with nothing wired to it, the marks on those nodes and the list of problems from the toolbar."""
    page.locator('button[title="Problems"]').click()
    page.wait_for_timeout(700)
    save(page)


@shot("signal-lab/lineage", after="lab")
def signal_lab_lineage(page: Page, save: Save) -> None:
    """The lineage of `box1-speed`: the signal it is built from and the saved lab that is built on it."""
    page.locator('button[title="Lineage"]').click()
    page.get_by_text("Used by").first.wait_for(timeout=10_000)
    page.wait_for_timeout(700)
    save(page)


SHOT_CHAT: dict[str, object] = {
    "title": "Which trials failed?",
    "autoTitled": True,
    "older": False,
    "messages": [
        {
            "number": 1,
            "role": "user",
            "content": "Which trials failed a requirement, and why?",
            "ts": JUST_NOW,
        },
        {
            "number": 2,
            "role": "assistant",
            "content": "Nine trials failed a requirement. Trials **3** and **8** failed `peak_force_in_limits` (peak force over the limit), and **8** trials failed `spin_rate` by spinning faster than 0.5 rad/s: 3, 22, 38, 54, 68, 75, 79 and 95. Another 90 passed everything, and trial 6 errored.",
            "routed_to": "job_status",
            "model": "gemini-3.5-flash-lite",
            "tool_calls": [
                {
                    "id": 1,
                    "name": "ask_job_status_agent",
                    "agent": "chat",
                    "args": "request='which trials failed a requirement'",
                    "status": "ok",
                    "result": "9 trials failed a requirement",
                },
                {
                    "id": 2,
                    "name": "get_requirement_results",
                    "agent": "job_status",
                    "args": "",
                    "status": "ok",
                    "result": "spin_rate: failed in 8 of 99 trials; peak_force_in_limits: failed in 2 of 99 trials",
                },
            ],
            "ts": JUST_NOW,
        },
    ],
}
"""The saved chat of the `sensai/chat` shot, as the Dojo's server sends one."""

SHOT_TABS = [
    {"id": "tshots", "title": SHOT_CHAT["title"], "autoTitled": True, "saved": True}
]
"""The browser's record of the chat open in that shot, which holds none of its messages."""


@shot(
    "sensai/chat",
    after="trial",
    storage={"sensai-open": "1", "sensai-pinned": "1"},
)
def sensai_chat(page: Page, save: Save) -> None:
    """The SensAI chat window open and pinned, with an answer and the tool calls behind it."""
    # only a model's answer writes a chat on the server, so the shot answers the request for one itself
    page.route("**/sensai/chats/tshots*", lambda route: route.fulfill(json=SHOT_CHAT))
    # opened for the reload: a tab the server has no chat for is closed
    page.add_init_script(
        f"localStorage.setItem('sensai-tabs', {json.dumps(json.dumps(SHOT_TABS))});"
        "localStorage.setItem('sensai-active-tab', 'tshots');"
    )
    # the placeholder types one example after another, unless the browser asks for less motion as the page loads
    page.emulate_media(reduced_motion="reduce")
    page.reload(wait_until="commit")
    plot_ready(page)
    page.wait_for_selector("text=Which trials failed a requirement", timeout=10_000)
    # every other shot hides the button (see `PAGE_CSS`), and here it is part of what is shown
    page.add_style_tag(
        content='button[title="SensAI"] { visibility: visible !important; }'
    )
    page.wait_for_timeout(900)
    save(page)


@shot("dojo/settings-panel", after="monitor")
def settings_panel(page: Page, save: Save) -> None:
    """The settings panel over the page it dims and blurs, on its first section, with the description of the field under the mouse in the bar at the bottom."""
    page.locator('button[title="Settings"]').click()
    page.wait_for_selector("text=Global MuJoCo Mojo configuration", timeout=10_000)
    page.get_by_text("Parallel Processes", exact=True).hover()
    page.wait_for_timeout(900)
    save(page)


@shot("morph/view", after="morph-tab")
def morph(page: Page, save: Save) -> None:
    """The Morph tab: Optuna Dashboard showing the study of the optimization job, from the header to the bottom of the dashboard, without the footer."""
    save(page.locator("header"), page.locator("#optuna-iframe"), in_view=True)


# ----- the run ---------------------------------------------------------------


def change_levels(new: ImageFile, old: ImageFile) -> Image.Image:
    """A gray picture, as large as the larger of the two images, of how many levels each pixel of `new` is from `old` in the color that moved the most. A pixel only one of the images has, when they are not the same size, is as far as it can be."""
    with Image.open(new) as a, Image.open(old) as b:
        first, second = a.convert("RGB"), b.convert("RGB")
        size = (max(first.width, second.width), max(first.height, second.height))
        # each image on a canvas of the larger size, with a mask of the pixels it covers
        covered: list[Image.Image] = []
        canvases: list[Image.Image] = []
        for image in (first, second):
            canvas = Image.new("RGB", size)
            canvas.paste(image)
            canvases.append(canvas)
            mask = Image.new("L", size)
            mask.paste(255, (0, 0, image.width, image.height))
            covered.append(mask)
        red, green, blue = ImageChops.difference(*canvases).split()
        biggest = ImageChops.lighter(ImageChops.lighter(red, green), blue)
        # a pixel only one image has was added or taken away
        one_sided = ImageChops.difference(*covered)
        return ImageChops.lighter(biggest, one_sided)


def change_mask(
    new: ImageFile, old: ImageFile, tolerance: int = PIXEL_TOLERANCE
) -> Image.Image:
    """A picture that is white where `new` shows something other than `old` and black where it does not: where their `change_levels` are more than `tolerance`."""
    return change_levels(new, old).point(lambda level: 255 if level > tolerance else 0)


def differs(new: Path, old: Path) -> bool:
    """Whether `new` shows something other than `old`: another size, or more than `CHANGED_PIXELS` pixels that changed (see `change_mask`)."""
    with Image.open(new) as a, Image.open(old) as b:
        if a.size != b.size:
            return True
    return change_mask(new, old).histogram()[255] > CHANGED_PIXELS


def change_picture(
    new: ImageFile, old: ImageFile, tolerance: int = PIXEL_TOLERANCE
) -> Image.Image:
    """A picture of what changed between `old` and `new`, on black: where `change_mask` says it changed, a pixel is `NEW_COLOR` when the new image has more on it (further from its background) than the old one, and `OLD_COLOR` when the old one has more."""
    mask = change_mask(new, old, tolerance)
    with Image.open(new) as a, Image.open(old) as b:
        first, second = a.convert("RGB"), b.convert("RGB")
        # how far each pixel is from its own image's background, which is its most common color
        distances: list[Image.Image] = []
        covered: list[Image.Image] = []
        for image in (first, second):
            background = max(
                image.getcolors(image.width * image.height) or [(0, (0, 0, 0))]
            )[1]
            canvas = Image.new("RGB", mask.size, background)
            canvas.paste(image)
            red, green, blue = ImageChops.difference(
                canvas, Image.new("RGB", mask.size, background)
            ).split()
            distances.append(ImageChops.lighter(ImageChops.lighter(red, green), blue))
            coverage = Image.new("L", mask.size)
            coverage.paste(255, (0, 0, image.width, image.height))
            covered.append(coverage)
    # a pixel is new where the new image has more on it than the old one, or only the new image has it
    added = ImageChops.subtract(distances[0], distances[1]).point(
        lambda level: 255 if level > 0 else 0
    )
    added = ImageChops.lighter(added, ImageChops.subtract(covered[0], covered[1]))
    added = ImageChops.subtract(added, ImageChops.subtract(covered[1], covered[0]))
    added = ImageChops.multiply(added, mask)
    removed = ImageChops.subtract(mask, added)
    picture = Image.new("RGB", mask.size)
    picture.paste(NEW_COLOR, mask=added)
    picture.paste(OLD_COLOR, mask=removed)
    return picture


def save_change_picture(new: Path, old: Path, target: Path) -> None:
    """Writes the `change_picture` of `old` and `new` to `target`. It is a PNG, which keeps the colors exact."""
    target.parent.mkdir(parents=True, exist_ok=True)
    change_picture(new, old).save(target)


def replace_changed(taken: Path, docs: Path) -> list[str]:
    """Copies each image in `taken` into `docs` when `docs` has none at that path or has one that `differs`, and returns the paths it copied, relative to `docs`. An image that did not change is not touched, so git sees nothing."""
    copied: list[str] = []
    for image in sorted(taken.rglob("*.webp")):
        name = image.relative_to(taken)
        target = docs / name
        if not target.exists() or differs(image, target):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(image, target)
            copied.append(name.as_posix())
    return copied


def committed(file: Path, rev: str = "HEAD") -> bytes | None:
    """What `file` holds in the commit `rev`, or None when the commit does not have it."""
    git = shutil.which("git")
    if git is None:
        return None
    # git would read such a name as an option
    if rev.startswith("-"):
        return None
    # the folder of a file that was since moved may be gone, so git is run in one that is there
    folder = next(parent for parent in file.parents if parent.is_dir())
    found = subprocess.run(  # noqa: S603, a read-only git query
        [git, "cat-file", "blob", f"{rev}:./{file.relative_to(folder).as_posix()}"],
        cwd=folder,
        capture_output=True,
        check=False,
    )
    return found.stdout if found.returncode == 0 else None


def compare_with_commit(
    docs: Path, changes: Path, names: list[str]
) -> tuple[list[str], list[str]]:
    """Compares the images `names` of `docs` with what the last commit holds, so a change stays in the report until it is committed, however often the script has run since. Returns the names that `differs`, then the ones the commit does not have. Each that differs gets its committed image under `changes/before/` and a picture of what changed (`save_change_picture`)."""
    changed: list[str] = []
    new: list[str] = []
    for name in names:
        image = docs / name
        old = committed(image)
        if old is None:
            new.append(name)
            continue
        kept = changes / BEFORE / name
        kept.parent.mkdir(parents=True, exist_ok=True)
        kept.write_bytes(old)
        if not differs(image, kept):
            kept.unlink()
            continue
        save_change_picture(image, kept, (changes / name).with_suffix(".png"))
        changed.append(name)
    return changed, new


@dataclass
class PageLog:
    """What a page reported while a shot ran: what its console and scripts complained of, the requests that failed, and the ones still waiting for an answer. A shot that fails has nothing else to say why."""

    console: list[str] = field(default_factory=list)
    """What the console complained of."""
    errors: list[str] = field(default_factory=list)
    """The errors the page's scripts raised."""
    failed: list[str] = field(default_factory=list)
    """The requests that failed."""
    refused: list[str] = field(default_factory=list)
    """The requests answered with an error status."""
    waiting: set[Request] = field(default_factory=set)
    """The requests not yet answered."""

    def attach(self, page: Page) -> None:
        """Starts listening to `page`."""
        # plain functions: Playwright marks each handler it is given with an attribute, which a method of a built-in type such as `set.add` cannot take
        page.on("console", lambda message: self._console(message))
        page.on("pageerror", lambda error: self.errors.append(str(error)))
        page.on("request", lambda request: self.waiting.add(request))
        page.on("requestfinished", lambda request: self.waiting.discard(request))
        page.on("requestfailed", lambda request: self._failed(request))
        page.on("response", lambda response: self._response(response))

    def problems(self) -> list[str]:
        """What fails a `--check`: a script error, an error in the console, and a request that failed or was answered with an error. A request the page itself cancelled, as one is by leaving the page, is not one."""
        found = [f"script error: {error}" for error in self.errors]
        found += [line for line in self.console if line.startswith("error:")]
        found += [
            f"request failed: {request}"
            for request in self.failed
            if "net::ERR_ABORTED" not in request
        ]
        found += [f"request refused: {answer}" for answer in self.refused]
        return list(dict.fromkeys(found))

    def _response(self, response: Response) -> None:
        if response.status >= 400:
            self.refused.append(f"{response.status} {response.url}")

    def _console(self, message: ConsoleMessage) -> None:
        if message.type in ("error", "warning"):
            self.console.append(f"{message.type}: {message.text}")

    def _failed(self, request: Request) -> None:
        self.waiting.discard(request)
        self.failed.append(f"{request.url} ({request.failure})")

    def report(self, page: Page, limit: int = 6) -> str:
        """The lines to add to the error of a failed shot, empty when the page reported nothing."""
        try:
            state = str(page.evaluate("document.readyState"))
        except Exception:
            state = "not readable"
        sections = {
            "console": self.console,
            "script errors": self.errors,
            "failed requests": self.failed,
            "refused requests": self.refused,
            "still waiting for": [request.url for request in self.waiting],
        }
        lines = [f"page {page.url} (document {state})"]
        for name, entries in sections.items():
            for entry in entries[:limit]:
                lines.append(f"{name}: {entry[:200]}")
            if len(entries) > limit:
                lines.append(f"{name}: and {len(entries) - limit} more")
        return "\n    " + "\n    ".join(lines)


@dataclass(frozen=True)
class Session:
    """What every shot of one job shares: the browser, the Dojo serving the job, and where the images and the Dojo's home are."""

    browser: Browser
    """The browser the shots are taken in."""
    base_url: str
    """The address of the Dojo serving the job."""
    out: Path
    """Where the pictures are written."""
    scale: float
    """The device scale factor of the pictures."""
    home: Path
    """The home folder the Dojo runs with."""
    now: datetime
    """The time a shot with a frozen clock sees (see `FROZEN_AFTER_JOB`)."""
    steps: Path | None
    """Where the pictures of the states go, for the report."""
    strict: bool = False
    """Whether a shot also fails when its page reported a problem (`PageLog.problems`)."""


def show_theme(page: Page, theme: Theme) -> None:
    """Puts the open page into `theme` as picking it in the header would, but without a click, which would close whatever is open. Does nothing when it already shows it."""
    if page.evaluate("document.documentElement.classList.contains('dark')") == (
        theme == "dark"
    ):
        return
    page.emulate_media(color_scheme=theme)
    page.evaluate("theme => Alpine.store('dojo').setTheme(theme)", theme)
    page.wait_for_function(
        "() => !document.documentElement.hasAttribute('data-theme-switching')"
    )
    # plots and canvases redraw on the change, and tell nobody when they have
    page.wait_for_timeout(THEME_SETTLE_MS)


def crop_area(
    boxes: list[FloatRect],
    offset: tuple[float, float],
    limit: tuple[float, float],
) -> FloatRect:
    """The area that holds `boxes`, with `CROP_PADDING` around it. `offset` is added to it (where the window is on the page, for a picture of the whole page, whose areas are on the page and not in the window), and it is kept inside `limit` (the size of what can be pictured), so a button at the edge of the page does not ask for pixels beyond it."""
    left = min(box["x"] for box in boxes) - CROP_PADDING + offset[0]
    top = min(box["y"] for box in boxes) - CROP_PADDING + offset[1]
    right = max(box["x"] + box["width"] for box in boxes) + CROP_PADDING + offset[0]
    bottom = max(box["y"] + box["height"] for box in boxes) + CROP_PADDING + offset[1]
    left, top = max(0.0, left), max(0.0, top)
    right, bottom = min(right, limit[0]), min(bottom, limit[1])
    return {"x": left, "y": top, "width": right - left, "height": bottom - top}


def box_of(item: Locator) -> FloatRect:
    """Where `item` is in the window, which it has to be on the page to have."""
    box = item.bounding_box()
    if box is None:
        raise RuntimeError(f"{item} is not on the page, so its area cannot be saved")
    return box


def write_webp(target: Path, png: bytes) -> None:
    """Writes the picture `png` to `target` as a WebP that keeps every pixel, at about half the size of a JPEG that does not."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(io.BytesIO(png)) as picture:
        picture.convert("RGB").save(
            target, "WEBP", lossless=True, quality=100, method=6
        )


def take_once(session: Session, chosen: Shot, themes: tuple[Theme, ...]) -> None:
    """Takes one shot, going through its states once and writing an image in each of `themes`, then closes the browser context. A shot that fails says what the page reported while it ran."""
    root = session.out
    if chosen.frame:
        if session.steps is None:
            raise ValueError(f"{chosen.name} is for the report, which is not written")
        root = session.steps
    name = chosen.name.removeprefix(FRAME_PREFIX)
    targets = {theme: root / picture_path(name, theme) for theme in themes}
    reset_saved_state(session.home)
    context, page = new_page(
        session.browser,
        themes[0],
        chosen.storage,
        session.scale,
        session.now if chosen.frozen_clock else None,
        chosen.celebrates,
    )
    log = PageLog()
    log.attach(page)

    def save(what: Page | Locator, *also: Locator, in_view: bool = False) -> None:
        for theme, target in targets.items():
            show_theme(page, theme)
            picture(target, what, also, in_view)

    def picture(
        target: Path,
        what: Page | Locator,
        also: tuple[Locator, ...],
        in_view: bool,
    ) -> None:
        taken = pixels(what, also, in_view)
        if session.strict:
            # a check keeps no image, and encoding one is most of this process's work. the picture is still taken, which needs its elements on the page
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch()
        else:
            write_webp(target, taken)

    def pixels(what: Page | Locator, also: tuple[Locator, ...], in_view: bool) -> bytes:
        if isinstance(what, Page):
            return what.screenshot(
                full_page=chosen.name in FULL_PAGE, animations="disabled"
            )
        if not also:
            return what.screenshot(animations="disabled")
        boxes = [box_of(item) for item in (what, *also)]
        if in_view:
            offset = (0.0, 0.0)
            limit = (float(VIEWPORT["width"]), float(VIEWPORT["height"]))
        else:
            # the boxes are where the elements are in the window now, and the clip of a whole-page picture is on the page
            scroll_x, scroll_y = page.evaluate("[window.scrollX, window.scrollY]")
            width, height = page.evaluate(
                "[document.documentElement.scrollWidth, document.documentElement.scrollHeight]"
            )
            offset = (float(scroll_x), float(scroll_y))
            limit = (float(width), float(height))
        return page.screenshot(
            clip=crop_area(boxes, offset, limit),
            full_page=not in_view,
            animations="disabled",
        )

    try:
        # `commit` is the answer arriving, and every shot then waits for what it needs (the page drawn, a plot, a panel) with a limit of its own, so a page whose load event is slow does not fail a shot that does not need it
        page.goto(session.base_url + chosen.path, wait_until="commit")
        for step in chosen.states:
            try:
                step.reach(page)
            except Exception as error:
                raise RuntimeError(f"at the state {step.name}: {error}") from error
        chosen.run(page, save)
        if not all(target.exists() for target in targets.values()):
            raise RuntimeError("the shot ran but saved nothing")
        problems = log.problems() if session.strict else []
    except Exception as error:
        raise RuntimeError(f"{error}{log.report(page)}") from error
    finally:
        context.close()
    if problems:
        raise RuntimeError("the page reported:\n    " + "\n    ".join(problems))


def take(session: Session, chosen: Shot, themes: tuple[Theme, ...]) -> None:
    """Takes one shot, again if it fails (see `ATTEMPTS`), and raises what the last try reported if it fails every time."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            take_once(session, chosen, themes)
            return
        except Exception as error:
            if attempt == ATTEMPTS:
                raise
            reason = str(error).strip().splitlines()[0] if str(error).strip() else ""
            print(
                f"retrying {chosen.name} (try {attempt} failed: {reason})",
                file=sys.stderr,
                flush=True,
            )


FULL_PAGE = {"monitor/view"}
"""The shots of a whole page, long enough to scroll. The rest are the window as it is."""


def default_workers() -> int:
    """How many worker processes to use when not told: half the processors, at most four, since each worker is a Dojo and a browser."""
    return max(1, min(4, (os.cpu_count() or 2) // 2))


def partition(shots: list[Shot], parts: int) -> list[list[Shot]]:
    """`shots` dealt out to at most `parts` groups in turn, none of them empty."""
    return [group for group in (shots[i::parts] for i in range(parts)) if group]


def shoot(
    args: argparse.Namespace,
    chosen_shots: list[Shot],
    themes: tuple[Theme, ...],
    taken: Path,
    steps: Path | None,
    scratch: Path,
    env: dict[str, str],
) -> list[str]:
    """Takes `chosen_shots` in this process: a browser, and a Dojo for each job they show. Returns what failed."""
    failures: list[str] = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            headless=not args.headed, args=CHROMIUM_ARGS
        )
        for job in ("monte-carlo", "optimize"):
            group = [s for s in chosen_shots if s.job == job]
            if not group:
                continue
            workdir = cached_job(job, args.cache_dir, env, refresh=args.refresh_jobs)
            finished = job_ended(workdir)
            with serve(workdir, env) as base_url:
                session = Session(
                    browser,
                    base_url,
                    taken,
                    args.scale,
                    scratch / "home",
                    finished + FROZEN_AFTER_JOB,
                    steps,
                    strict=args.check,
                )
                for chosen in group:
                    try:
                        take(session, chosen, themes)
                        print(f"wrote {chosen.name}", flush=True)
                    except Exception as error:
                        failures.append(f"{chosen.name}: {error}")
                        print(
                            f"FAILED {chosen.name}: {error}",
                            file=sys.stderr,
                            flush=True,
                        )
        browser.close()
    return failures


def frames() -> list[Shot]:
    """A picture of each state for the report, as a shot of the whole window that stops there."""
    found: list[Shot] = []
    for name, step in STATES.items():
        states = path_to(name)
        merged: dict[str, str] = {}
        for one in states:
            merged.update(one.storage)
        found.append(
            Shot(
                FRAME_PREFIX + name,
                next((s.job for s in reversed(states) if s.job), "monte-carlo"),
                step.describe,
                lambda page, save: save(page),
                states,
                merged,
                next(s.path for s in reversed(states) if s.path),
                any(s.frozen_clock for s in states),
                any(s.celebrates for s in states),
                frame=True,
            )
        )
    return found


def report_nodes(taken: list[Shot]) -> list[Node]:
    """The tree the report draws: the states that `taken` went through, and its shots."""
    reached = {step.name for one in taken for step in one.states}
    nodes = [
        Node(
            f"state:{f.states[-1].name}",
            "state",
            f.states[-1].name,
            f"state:{f.states[-2].name}" if len(f.states) > 1 else None,
            f.describe,
            f.path,
            f.job,
        )
        for f in frames()
        if f.states[-1].name in reached
    ]
    nodes += [
        Node(
            f"shot:{one.name}",
            "shot",
            one.name,
            f"state:{one.states[-1].name}",
            one.describe,
            one.path,
            one.job,
        )
        for one in taken
        if not one.frame
    ]
    return nodes


def failed_nodes(failures: list[str]) -> dict[str, str]:
    """Why each node of the report failed, from lines of `<shot>: <error>`."""
    found: dict[str, str] = {}
    for line in failures:
        name, _, error = line.partition(": ")
        kind = "state" if name.startswith(FRAME_PREFIX) else "shot"
        found[f"{kind}:{name.removeprefix(FRAME_PREFIX)}"] = error
    return found


def run_workers(
    args: argparse.Namespace,
    chosen_shots: list[Shot],
    taken: Path,
    steps: Path | None,
    scratch: Path,
    env: dict[str, str],
) -> list[str]:
    """Takes `chosen_shots` in `args.workers` processes of this script at once, each on its own share of them, and returns what failed. The jobs are made here first, since two workers making one at the same time would trip over each other."""
    for job in ("monte-carlo", "optimize"):
        if any(s.job == job for s in chosen_shots):
            cached_job(job, args.cache_dir, env, refresh=args.refresh_jobs)
    workers: list[tuple[int, Path, subprocess.Popen[bytes]]] = []
    try:
        for index, group in enumerate(partition(chosen_shots, args.workers)):
            report = scratch / f"failures-{index}.json"
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--workers",
                "1",
                "--only",
                *[s.name for s in group],
                "--out",
                str(taken),
                # the parent compares and writes the report, so a worker only takes pictures
                "--no-changed-only",
                *(["--steps-dir", str(steps)] if steps else []),
                "--scale",
                str(args.scale),
                "--cache-dir",
                str(args.cache_dir),
                "--failures-file",
                str(report),
            ]
            if args.theme:
                command += ["--theme", args.theme]
            if args.headed:
                command.append("--headed")
            if args.check:
                command.append("--check")
            workers.append((index, report, subprocess.Popen(command)))  # noqa: S603, this script's own workers
        failures: list[str] = []
        for index, report, process in workers:
            code = process.wait()
            if report.exists():
                failures += json.loads(report.read_text())
            elif code != 0:
                failures.append(
                    f"worker {index} stopped with exit code {code} before it reported"
                )
        return failures
    finally:
        # a stopped run (Ctrl+C reaches the workers too) leaves none of them behind
        for _, _, process in workers:
            if process.poll() is None:
                process.terminate()


def main(argv: list[str] | None = None) -> int:
    """Takes the screenshots named on the command line and returns the exit code."""
    parser = argparse.ArgumentParser(
        description="Take the Dojo screenshots for the docs."
    )
    parser.add_argument("--list", action="store_true", help="print the shots and exit")
    parser.add_argument(
        "--export-labs",
        action="store_true",
        help=f"write the labs the Signal Lab shots use into your own saved labs, under {EXPORT_FOLDER}, and exit",
    )
    parser.add_argument(
        "--only", nargs="+", metavar="NAME", help="take only these shots"
    )
    parser.add_argument("--theme", choices=THEMES, help="take one theme only")
    parser.add_argument(
        "--out", type=Path, default=ASSETS, help="where to write the images"
    )
    parser.add_argument("--headed", action="store_true", help="show the browser")
    parser.add_argument(
        "--check",
        action="store_true",
        help="test the Dojo in a browser and write no image into the docs: reach every state and take every shot, and exit 1 when one cannot be, or its page reports a script or console error or a failed request",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1,
        help="pixels of the image per pixel of the page; 2 is sharper and makes images about three times larger",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers(),
        help="processes to take the shots in at once, each with its own Dojo and browser (default: half the processors, at most 4)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=CACHE_DIR,
        help="where the finished jobs are kept between runs",
    )
    parser.add_argument(
        "--changed-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="replace an image only when it shows something different, and exit 1 when any was replaced (on by default; --no-changed-only rewrites every image)",
    )
    parser.add_argument(
        "--changes-dir",
        type=Path,
        default=CHANGES,
        help="with --changed-only, where to put the report: the tree of states and shots, and a picture of the pixels that changed in each image since the last commit, cyan for new and rose for old on black (emptied first)",
    )
    parser.add_argument("--steps-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--refresh-jobs",
        action="store_true",
        help="run the jobs again instead of using the cached ones",
    )
    parser.add_argument(
        "--failures-file",
        type=Path,
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args(argv)

    if args.list:
        for name, chosen in SHOTS.items():
            after = " > ".join(step.name for step in chosen.states)
            print(f"{name:20} {chosen.job:12} {after:28} {chosen.describe}")
        return 0
    if args.export_labs:
        for path in export_labs():
            print(path)
        return 0

    catalog = SHOTS | {f.name: f for f in frames()}
    unknown = sorted(set(args.only or []) - catalog.keys())
    if unknown:
        parser.error(f"unknown shot(s): {', '.join(unknown)} (see --list)")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    chosen_shots = [catalog[n] for n in (args.only or SHOTS)]
    themes: tuple[Theme, ...] = (args.theme,) if args.theme else THEMES
    if args.check:
        args.changed_only = False
        if not args.only:
            # a state that no shot goes through is reached by its own picture
            passed = {step.name for one in chosen_shots for step in one.states}
            chosen_shots += [f for f in frames() if f.states[-1].name not in passed]
    else:
        args.out.mkdir(parents=True, exist_ok=True)

    steps: Path | None = args.steps_dir
    if args.changed_only:
        clear_report(args.changes_dir, {*THEMES, *(n.split("/")[0] for n in SHOTS)})
        steps = args.changes_dir / STEPS
        reached = {step.name for s in chosen_shots for step in s.states}
        chosen_shots += [f for f in frames() if f.states[-1].name in reached]

    # the home holds nothing but what the Dojo saves while serving, so it is made fresh every run
    scratch = Path(tempfile.mkdtemp(prefix="dojo-shots-"))
    env = clean_environment(scratch / "home")
    (scratch / "home").mkdir()
    # with --changed-only every shot is taken into the scratch folder first, and only the ones that changed reach the docs. --check keeps none
    taken = scratch / "images" if args.changed_only or args.check else args.out
    taken.mkdir(parents=True, exist_ok=True)
    if args.check and steps is None:
        steps = scratch / "steps"
    failures: list[str] = []
    replaced: list[str] = []
    try:
        if args.workers > 1 and len(chosen_shots) > 1:
            failures = run_workers(args, chosen_shots, taken, steps, scratch, env)
        else:
            failures = shoot(args, chosen_shots, themes, taken, steps, scratch, env)
        if args.failures_file:
            args.failures_file.write_text(json.dumps(failures))
        if args.changed_only:
            replaced = replace_changed(taken, args.out)
            names = [
                picture_path(one.name, theme)
                for one in chosen_shots
                if not one.frame
                for theme in themes
                if (args.out / picture_path(one.name, theme)).exists()
            ]
            changed, new = compare_with_commit(args.out, args.changes_dir, names)
            report = write_report(
                args.changes_dir,
                report_nodes(chosen_shots),
                args.out,
                themes,
                failed_nodes(failures),
                changed,
                new,
            )
            print(f"report: {report}")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    if failures:
        print(f"\n{len(failures)} shot(s) failed:", file=sys.stderr)
        for line in failures:
            print(f"  {line}", file=sys.stderr)
    if replaced:
        print(f"\n{len(replaced)} image(s) changed and were replaced:", file=sys.stderr)
        for name in replaced:
            print(f"  {name}", file=sys.stderr)
        print("commit them and push again", file=sys.stderr)
    elif args.changed_only and not failures:
        print("no screenshot changed")
    elif args.check and not failures and not args.failures_file:
        # a worker, which has a file to report to, leaves the last word to the run it is part of
        print(f"all {len(chosen_shots)} were reached with nothing reported")
    return 1 if failures or replaced else 0


if __name__ == "__main__":
    raise SystemExit(main())
