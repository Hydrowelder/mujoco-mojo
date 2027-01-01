# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Reloaded's terminal interface."""

import asyncio
import io
import logging
import math
import os
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from contextlib import suppress
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import ClassVar, Literal

from rich.cells import cell_len
from rich.console import Console, Group, RenderableType
from rich.errors import MarkupError
from rich.logging import RichHandler
from rich.markdown import Markdown
from rich.segment import Segment
from rich.style import Style
from rich.table import Table
from rich.text import Text
from rich.theme import Theme
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.css.query import NoMatches
from textual.geometry import Region
from textual.markup import escape as escape_markup
from textual.message import Message
from textual.reactive import reactive
from textual.screen import ModalScreen
from textual.selection import Selection
from textual.strip import Strip
from textual.suggester import Suggester
from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import (
    Button,
    ContentSwitcher,
    Footer,
    Input,
    ProgressBar,
    RichLog,
    Select,
    Static,
)

from mujoco_mojo.meta import SEARCH_INDEX_LOG_FILE, home_relative
from mujoco_mojo.settings import SENSAI_DISCLOSURE, ReloadedKeySettings
from mujoco_mojo.utils.arguments import ValueKind, ValueToken
from mujoco_mojo.utils.index_progress import indexing_progress
from mujoco_mojo.utils.log import TerminalFilter
from mujoco_mojo.utils.search_offer import (
    IndexOffer,
    SearchStatus,
    accept_offer,
    index_if_stale,
    index_offer,
    search_status,
    stop_offering,
)
from mujoco_mojo.utils.statusing import MetricResult, limits_text

from .backends.base import ViewerBackend
from .controller import (
    COMMAND_SUGGESTIONS,
    ArgumentKey,
    ArgumentView,
    ControllerEvent,
    ControllerStatus,
    ExitEvent,
    FunctionRole,
    FunctionView,
    HelpEvent,
    LogEvent,
    NamedValueView,
    Outcome,
    Pane,
    ReloadedController,
    RequirementVerdict,
    RequirementView,
    RunState,
    SensAIBusyEvent,
    SensAIClearedEvent,
    SensAIContextEvent,
    SensAIEvent,
    SensAIReadEvent,
    SensAIProgressEvent,
    SensAIStreamEvent,
    ShowPaneEvent,
    StatusEvent,
    ValueOrigin,
    argument_label,
    control_states,
    function_role,
    key_options,
    speed_label,
    time_ago,
)
from .function_paths import check_function, function_candidates, path_candidates
from .rain import RainScreen
from .theme import (
    ACCENT,
    CODE_ATOM,
    CODE_NUMBER,
    CODE_PUNCT,
    CODE_STRING,
    DANGER,
    INFO,
    INK_BODY,
    INK_MUTED,
    INK_SECONDARY,
    INK_STRONG,
    LINK,
    MOJO_ANSI_THEME,
    MOJO_THEME,
    ON_ACCENT,
    SCRIM,
    SUCCESS,
    SURFACE_INSET,
    WARNING,
)

__all__ = ["ReloadedApp"]

APP_TITLE = "MuJoCo Mojo Reloaded"

LOG_FLUSH_SECONDS = 0.05
"""How often waiting lines are moved into the log pane. Anything that arrives in between is shown together."""
LOG_LINES_PER_FLUSH = 300
"""The most lines shown per flush, so a flood can never keep the UI from handling keys and clicks."""
LOG_BACKLOG = 5000
"""How many lines may wait to be shown. When a producer outruns the screen the oldest are skipped, with a notice, rather than growing without bound."""
VIEWER_CHECK_SECONDS = 0.5
"""How often to check that the viewer is still open, so closing its window ends the session."""
PROBLEM_SECONDS = 8.0
"""How long the command box shows that a command was not understood or not carried out, unless the next command clears it first."""
REQUIREMENTS_SECONDS = 0.25
"""How often the requirements pane is redrawn while a run goes and it shows, since every live check can change it and no event says so."""

INDEXING_SECONDS = 0.5
"""How often to look at how far indexing has got, which another process may be doing."""

SEARCH_STATUS_SECONDS = 5.0
"""How often to look at how SensAI searches the docs, which a setting or another process can change."""

FieldKind = Literal["edit", "toggle", "info"]

_STATE_STYLES = {
    RunState.IDLE: ("IDLE", f"bold {ON_ACCENT} on {SUCCESS}"),
    RunState.RUNNING: ("RUNNING", f"bold {ON_ACCENT} on {WARNING}"),
    RunState.PAUSED: ("PAUSED", f"bold {ON_ACCENT} on {LINK}"),
    RunState.STOPPING: ("STOPPING", f"bold {ON_ACCENT} on {DANGER}"),
}

_OUTCOME_STYLES = {
    Outcome.SUCCESS: str(SUCCESS),
    Outcome.SATISFIED: str(SUCCESS),
    Outcome.TERMINATED: str(WARNING),
    Outcome.STOPPED: str(WARNING),
    Outcome.FAILED: f"bold {DANGER}",
    Outcome.UNMET: f"bold {DANGER}",
}

# same meaning as the level colors in `mojo_theme`, which colors the plain terminal logs
_LEVEL_STYLES = {
    logging.DEBUG: f"bold {INFO}",
    logging.INFO: f"bold {SUCCESS}",
    logging.WARNING: f"bold {WARNING}",
    logging.ERROR: f"bold {DANGER}",
    logging.CRITICAL: f"bold {ON_ACCENT} on {DANGER}",
}

# what the footer's key bindings are not enough to teach
_EXTRA_KEY_HELP = [
    ("Enter", "Repeat the last command, when nothing is typed"),
    ("Click ?", "Show or hide the hint on what the typed command does"),
    (
        "Tab",
        "Complete the command being typed, or with nothing to complete, show the next pane",
    ),
    ("Up / Down", "Previous and next command"),
    ("Click seed, trial, speed", "Edit it. Enter applies and Esc cancels"),
    ("Click key", "Pick the key every run starts from"),
    ("Click watch, record", "Switch it on or off"),
    (
        "Click Log, SensAI, Functions, Args, Values, Requirements",
        "Show the log, the conversation with SensAI, the functions, the arguments, the named values, or the requirements",
    ),
    (
        "Click a value in Functions, Args or Values",
        "Edit the function's path or the argument, or pin the value. Enter applies and Esc cancels",
    ),
    ("Click ✕ in Functions or Args", "Remove the runtime, objective, or argument"),
    (
        "Click ○ pin or ● pinned in Values",
        "Hold the value where it is, or let it be drawn again",
    ),
    ("Click a category beside Values", "Go to its table"),
]


def render_markup(message: str) -> Text:
    """Rich markup to `Text`, falling back to the literal string if the markup is malformed (e.g. an array repr with square brackets)."""
    try:
        return Text.from_markup(message)
    except MarkupError:
        return Text(message)


def key_label(key: str) -> str:
    """Display form of a Textual key name, e.g. `ctrl+q` becomes `Ctrl+Q` and `f1` becomes `F1`."""
    return "+".join(part.capitalize() for part in key.split("+"))


def shortcut_bindings(keys: ReloadedKeySettings) -> list[Binding]:
    """One binding per configured key. The first key of an action is shown in the footer, and any others only work."""
    actions = (
        ("Generate", "submit('gen')", keys.generate),
        ("Run", "submit('run')", keys.run),
        ("Pause", "toggle_pause", keys.pause),
        ("Step", "submit('step')", keys.step),
        ("Watch", "submit('watch')", keys.watch),
        ("Record", "submit('record')", keys.record),
        ("Explain", "toggle_explain", keys.explain),
        ("Help", "help", keys.help),
        ("Stop", "submit('stop')", keys.stop),
        ("Quit", "quit", keys.quit),
    )
    return [
        Binding(
            key,
            action,
            description,
            show=position == 0,
            key_display="Esc" if key == "escape" else key_label(key),
        )
        for description, action, names in actions
        for position, key in enumerate(names)
    ]


@dataclass(frozen=True)
class FieldView:
    """How one value of the session appears in the status bar."""

    key: str
    """What identifies the field."""
    label: str
    """The field's caption."""
    value: str
    """The value shown."""
    style: str
    """The style the value is drawn in."""
    kind: FieldKind
    """How the field is edited."""
    raw: str = ""
    """What the editor starts with when an editable field is clicked."""


def render_badge(state: RunState) -> Text:
    label, style = _STATE_STYLES[state]
    return Text(f" {label} ", style=style)


def status_fields(status: ControllerStatus) -> list[FieldView]:
    """The values shown in the status bar, in order. Fields marked `edit` open an editor when clicked and `toggle` fields flip."""

    def on_off(on: bool) -> tuple[str, str]:
        return ("on", f"bold {LINK}") if on else ("off", str(INK_MUTED))

    watch, watch_style = on_off(status.watch)
    record, record_style = on_off(status.record)
    speed = f"{status.playback_speed:g}"
    speed_shown = speed_label(status.playback_speed)

    fields = [
        FieldView(
            "seed",
            "seed",
            "none" if status.seed is None else str(status.seed),
            str(INK_MUTED) if status.seed is None else str(INK_STRONG),
            "edit",
            raw="" if status.seed is None else str(status.seed),
        ),
        FieldView(
            "trial",
            "trial",
            str(status.trial_num),
            str(INK_STRONG),
            "edit",
            raw=str(status.trial_num),
        ),
        FieldView("speed", "speed", speed_shown, str(INK_STRONG), "edit", raw=speed),
        FieldView("watch", "watch", watch, watch_style, "toggle"),
        FieldView("record", "record", record, record_style, "toggle"),
        FieldView("last", "last", status.last_command, str(INK_STRONG), "info"),
    ]
    return fields


def run_summary(status: ControllerStatus) -> Text | None:
    """How the most recent run ended, or `None` before the first one. Shown on the log's bottom border, where it has room."""
    if status.last_duration is None or status.last_outcome is None:
        return None
    summary = Text.assemble(
        (" last run ", INK_SECONDARY),
        (
            f"{status.last_duration:.2f}s {status.last_outcome.value} ",
            _OUTCOME_STYLES[status.last_outcome],
        ),
    )
    if status.last_score is not None:
        summary.append_text(
            Text.assemble(
                ("· score ", INK_SECONDARY), (f"{status.last_score:.6g} ", INK_STRONG)
            )
        )
    return summary


def fit_title(title: str, subtitle: str, available: int) -> Text:
    """The app title for a status bar with `available` spare columns: with its subtitle if both fit, alone if only it fits, and nothing otherwise, so it is never cut in half."""
    brand = Text(title, style=f"bold {ACCENT}")
    full = Text.assemble(brand, (f"  {subtitle}", INK_MUTED)) if subtitle else brand
    if full.cell_len <= available:
        return full
    if brand.cell_len <= available:
        return brand
    return Text("")


class ControllerMessage(Message):
    """Carries a controller event onto the app's event loop. Posting is thread safe and never blocks the sender."""

    def __init__(self, event: ControllerEvent) -> None:
        super().__init__()
        self.event = event


LogItem = logging.LogRecord | LogEvent | Text
"""Anything that can wait to be shown in the log pane: a logging record, a controller message, or ready made text."""

_FORMATTER = logging.Formatter()


LOCATION_KEY = "location"
"""The key, in the style of a log line's `file:line`, that holds the text a click copies. That is the full path, while the line shows the shorter one."""

PADDING_KEY = "padding"
"""The key that marks, in its style, what only pushes a question to the right, which a copy leaves out."""


@lru_cache(maxsize=512)
def _path_for_editor(pathname: str, working_directory: str) -> str:
    """The file a record came from as it is best typed into an editor: relative to the working directory when it is inside it, and the full path otherwise."""
    try:
        return str(Path(pathname).relative_to(working_directory))
    except ValueError:
        return pathname


def record_location(record: logging.LogRecord) -> str:
    """Where a record was logged, as `path:line`. Pasted into an editor's quick open (Ctrl+P in VS Code) it jumps to that line."""
    return f"{_path_for_editor(record.pathname, os.getcwd())}:{record.lineno}"


_WRAP_CONSOLE = Console(file=io.StringIO())
"""Only used to ask Rich where it would break a line, never to print."""

_MARKDOWN_CONSOLE = Console(
    file=io.StringIO(),
    theme=Theme(
        {
            "markdown.code": f"bold {ACCENT}",
            "markdown.link": str(LINK),
            "markdown.link_url": f"underline {LINK}",
        }
    ),
)
"""Only used to lay markdown out as lines of styled text, never to print."""

MARKDOWN_WIDTH = 80
"""The width markdown is laid out at before the log pane has one."""


def render_markdown(text: str, width: int | None = None) -> Text:
    """Markdown, such as a SensAI answer, as text for the log pane: emphasis, lists, code and tables drawn the way Rich draws them, at the pane's `width`.

    A link is drawn as its text followed by its address in parentheses, not as a terminal hyperlink, so the terminal finds the address to open and a copied line keeps it.

    Returns:
        The text.

    """
    options = _MARKDOWN_CONSOLE.options.update_width(width or MARKDOWN_WIDTH)
    lines = _MARKDOWN_CONSOLE.render_lines(
        Markdown(text, hyperlinks=False, code_theme="ansi_dark"), options, pad=False
    )
    # as bright as a reply in the Dojo, under the colors markdown gives its parts
    out = Text(style=str(INK_STRONG))
    for number, line in enumerate(lines):
        row = Text()
        for segment in line:
            row.append(segment.text, segment.style)
        # Rich pads every line out to the width
        row.rstrip()
        if number:
            out.append("\n")
        out.append_text(row)
    return out


_answer_markdown = lru_cache(maxsize=512)(render_markdown)
"""`render_markdown`, kept for the answers that drawing a conversation again lays out over and over. What it returns is shared, so it is only to be copied from."""


def right_aligned(text: Text, tail: Text, width: int | None) -> Text:
    """`text` followed by `tail` flush with the right edge of a pane `width` cells wide: on the last row `text` takes up once it is wrapped if there is room, and on a row of its own if there is not. With no width to go by, `tail` just follows after two spaces."""
    if not width:
        return Text("  ").append_text(tail)
    rows = text.wrap(_WRAP_CONSOLE, width)
    used = rows[-1].cell_len if rows else 0
    room = width - used - tail.cell_len
    if room >= 2:
        return Text(" " * room).append_text(tail)
    return Text("\n" + " " * max(0, width - tail.cell_len)).append_text(tail)


def sensai_header(event: SensAIEvent) -> Text:
    """The line over a question or an answer: who said it, how long ago, and for an answer the model and whether it was stopped."""
    parts = ["You" if event.question else "SensAI"]
    if event.sent is not None:
        parts.append(time_ago(event.sent))
    if event.model:
        parts.append(event.model)
    if event.stopped:
        parts.append("stopped")
    # a span and not the text's own style, which would color what is appended too
    return Text.assemble((" · ".join(parts), str(INK_MUTED)))


def question_block(event: SensAIEvent, width: int | None) -> Text:
    """A question as the Dojo's chat shows one: its header, then the question in a bubble of the accent color, both against the right edge of a pane `width` cells wide. With no width to go by, both start at the left. What pushes them over is left out of a copy."""
    bubble = Style(color=str(ON_ACCENT), bgcolor=str(ACCENT), bold=True)
    header = sensai_header(event)
    if not width:
        return header.append("\n").append(event.message, style=bubble)
    padding = Style(meta={PADDING_KEY: True})
    # a cell of the bubble's color is left on each side of the text
    rows = Text(event.message).wrap(
        _WRAP_CONSOLE, max(1, int(width * QUESTION_SHARE) - 2)
    )
    for row in rows:
        row.rstrip()
    inner = max(row.cell_len for row in rows)
    block = Text().append(" " * max(0, width - header.cell_len), style=padding)
    block.append_text(header)
    for row in rows:
        block.append("\n")
        block.append(" " * max(0, width - inner - 2), style=padding)
        block.append(" ", style=bubble + padding)
        block.append(row.plain + " " * (inner - row.cell_len + 1), style=bubble)
    return block


def record_full_location(record: logging.LogRecord) -> str:
    """Where a record was logged, as `path:line` with the file's full path. This is what a click copies, so it works from any folder, while the log shows the shorter `record_location`."""
    return f"{os.path.abspath(record.pathname)}:{record.lineno}"


def format_record(record: logging.LogRecord, width: int | None = None) -> Text:
    """One logging record as a line for the log pane: time, level, the message, then where it was logged, flush right when the pane's `width` is known. Clicking the location copies it."""
    text = Text()
    text.append(
        time.strftime("%H:%M:%S ", time.localtime(record.created)), style=INK_MUTED
    )
    text.append(f"{record.levelname:<9}", style=_LEVEL_STYLES.get(record.levelno, ""))
    text.append_text(render_markup(record.getMessage()))
    location = record_location(record)
    where = Text(
        location,
        style=Style(
            color=str(INK_MUTED), meta={LOCATION_KEY: record_full_location(record)}
        ),
    )
    text.append_text(right_aligned(text, where, width))
    if record.exc_info:
        text.append(
            "\n" + _FORMATTER.formatException(record.exc_info), style=str(DANGER)
        )
    return text


PANES: tuple[tuple[Pane, str], ...] = (
    ("log", "Log"),
    ("sensai", "SensAI"),
    ("functions", "Functions"),
    ("args", "Args"),
    ("values", "Values"),
    ("requirements", "Requirements"),
)
"""What the one pane can show, in the order Tab goes through them, by the name its title gives each."""

PANE_IDS: dict[Pane, str] = {
    "log": "log",
    "sensai": "sensai-pane",
    "functions": "functions-pane",
    "args": "args-pane",
    "values": "values-pane",
    "requirements": "requirements-pane",
}
"""The widget that shows each pane's content, and carries its title."""

COMMAND_BOX_TITLES: dict[Pane, str] = {
    "log": "Command",
    "sensai": "Ask SensAI",
    "functions": "Set a function",
    "args": "Add argument",
    "values": "Pin a value",
    "requirements": "Command",
}
"""The command box's title beside each pane, which says what typing there does."""


def pane_named(name: str) -> Pane:
    """The pane called `name`, or the log for a name that is none of them."""
    return next((pane for pane, _ in PANES if pane == name), "log")


def next_pane(shown: Pane) -> Pane:
    """The pane Tab shows after `shown`, going back to the first after the last."""
    order = [pane for pane, _ in PANES]
    return order[(order.index(shown) + 1) % len(order)]


SENSAI_LOG = "sensai-log"
"""The conversation with SensAI, inside its pane."""

SENSAI_LIVE = "sensai-live"
"""Below the conversation, what SensAI is doing and the answer it is writing, until the answer is whole."""

SENSAI_CHAT = "sensai-chat"
CHAT_AGES_SECONDS = 60
"""How often what says how long ago a chat or a message was is brought up to date."""

QUESTION_SHARE = 0.85
"""The most of the pane's width a question's bubble takes, as in the Dojo's chat."""

REVEAL_SECONDS = 1 / 30
"""How often the answer SensAI is writing shows more of what has come of it."""

SENSAI_INDEX = "sensai-index"
"""At the foot of SensAI's pane, how far the indexing for search by meaning has got, while any goes on."""


def reveal_step(backlog: int) -> int:
    """How many more characters of the answer to show at the next tick, of the `backlog` that has come and is not shown yet: a tenth, and at least one, so a burst of text is written out over about a second, however big it is, and not shown in one jump."""
    return max(1, math.ceil(backlog / 10))


def requirements_mark(requirements: Iterable[RequirementView]) -> bool | None:
    """Whether the requirements failed, for the mark on their pane's name: `False` once any has failed, which a live check can decide before the run ends, `True` once every one has passed, and `None` while any is still to be decided or there are none."""
    verdicts = [requirement.verdict for requirement in requirements]
    if "failed" in verdicts:
        return False
    if verdicts and all(verdict == "passed" for verdict in verdicts):
        return True
    return None


def pane_title(
    shown: Pane, unread: bool = False, requirements: bool | None = None
) -> str:
    """The pane's border title, which is how to switch it: each pane's name, the shown one bold and bright and the others a click away, with a dot on SensAI while an answer it gave has not been seen, and a check or a cross on the requirements once they passed or failed (`requirements_mark`). A name with a mark takes the mark's color."""
    names = []
    for pane, name in PANES:
        label, color = name, INK_STRONG if pane == shown else INK_MUTED
        if pane == "sensai" and unread:
            label, color = f"{name} •", ACCENT
        elif pane == "requirements" and requirements is not None:
            label, color = (
                (f"{name} ✓", SUCCESS) if requirements else (f"{name} ✗", DANGER)
            )
        style = f"bold {color}" if pane == shown else str(color)
        # one style for the whole name, mark and all: a hover lights up the pieces that share a style, so a mark of its own color would light up apart from its name
        names.append(f"[@click=app.show_pane('{pane}')][{style}]{label}[/][/]")
    return f" [{INK_MUTED}]·[/] ".join(names)


def percent_label(fraction: float) -> str:
    """A share as the gauge writes it: a decimal below 10% so a short conversation does not read as nothing, whole percents above."""
    percent = fraction * 100
    if percent == 0:
        return "0%"
    return f"{percent:.1f}%" if percent < 10 else f"{percent:.0f}%"


def context_subtitle(
    fraction: float | None,
    estimated: bool = False,
    busy: bool = False,
    search: SearchStatus | None = None,
) -> str:
    """The bottom edge of SensAI's pane: how SensAI searches the docs (`search`), which a click explains, how full the context window is with the conversation, `~` when the window is a guess and nothing before SensAI has answered (no number has been measured), and a `compact` that summarizes it, or while SensAI works (`busy`) a `stop`."""
    parts: list[str] = []
    if search is not None:
        label, color = (
            ("RAG search", ACCENT) if search.by_meaning else ("basic search", INK_MUTED)
        )
        parts.append(f"[@click=app.explain_search][{color}]{label}[/][/]")
    if fraction is not None:
        approximately = "~" if estimated else ""
        parts.append(
            f"[{INK_MUTED}]context {approximately}{percent_label(fraction)}[/]"
        )
    parts.append(
        f"[@click=app.stop_sensai][{DANGER}]stop[/][/]"
        if busy
        else f"[@click=app.compact_sensai][{ACCENT}]compact[/][/]"
    )
    return f" [{INK_MUTED}]·[/] ".join(parts)


def sensai_intro(enabled: bool) -> Text:
    """What SensAI's pane says before anything is asked: how to use it, or that it is off."""
    if not enabled:
        return render_markup(
            "[dim]SensAI is off. Turn it on with [bold]mujoco-mojo settings set sensai.enabled true[/bold] and add a model, "
            "as the SensAI guide in the docs says. Type [bold]log[/bold], or click Log above, to go back.[/dim]"
        )
    return Text.assemble(
        render_markup(
            "[dim]Ask SensAI how to use Mojo and press Enter. It answers from the docs, not from your code or run. "
            "[bold]sensai clear[/bold] starts over, [bold]sensai chats[/bold] lists saved chats, and [bold]log[/bold] goes back.[/dim]\n"
        ),
        (SENSAI_DISCLOSURE, str(INK_MUTED)),
    )


ARGS_HELP = (
    "[dim]What the generator and the runtime are passed from the next gen or run, after what Mojo passes itself. "
    "Type [bold]name=value[/bold] to add a keyword argument, or a value alone to add a positional one, read as "
    "[bold]--kwarg[/bold] and [bold]--arg[/bold] read them, so [bold]'true'[/bold] is a string and [bold]true[/bold] a bool. "
    "Click a value to edit it, or [bold]✕[/bold] to remove it.[/dim]"
)
"""What the arguments pane says above its table."""


def argument_command(line: str) -> str:
    """The command a line typed while the arguments pane shows stands for: `name=value` sets a keyword argument, one of Reloaded's commands, or a typo of one (`ReloadedController.is_typo`), runs as it is, and anything else adds a positional argument."""
    name, equals, _ = line.partition("=")
    if equals and name.strip().isidentifier():
        return f"kwarg {line.strip()}"
    # a typo of a command is answered with what was meant, not kept as a value
    if ReloadedController.is_command(line) or ReloadedController.is_typo(line):
        return line
    return f"arg {line.strip()}"


FUNCTIONS_HELP = (
    "[dim]The functions the next gen or run calls. Type [bold]runtime=sim.runtime[/bold] to give one another import path, "
    "or click a path to edit it. A path is imported first, so one that does not load changes nothing. "
    "Click [bold]✕[/bold] to remove the runtime or the objective, which are optional. The generator cannot be removed.[/dim]"
)
"""What the functions pane says above its table."""

FUNCTION_ROLE_NOTES: dict[FunctionRole, str] = {
    "generator": "builds the model",
    "runtime": "runs the model",
    "objective": "scores each run",
}
"""What each function does, as the functions pane's last column says."""


def functions_command(line: str) -> str:
    """The command a line typed while the functions pane shows stands for: `runtime=sim.runtime` or `runtime sim.runtime` sets that function, one of Reloaded's commands, or a typo of one (`ReloadedController.is_typo`), runs as it is, and anything else goes to `function`, which says how it is written. A function's name alone is left to `function` too, unless it is also a command (`runtime` is the run command's other name)."""
    name, equals, path = line.partition("=")
    if equals and function_role(name) is not None:
        return f"function {name.strip()} {path.strip()}"
    word, _, rest = line.strip().partition(" ")
    if function_role(word) is not None and (
        rest.strip() or not ReloadedController.is_command(line)
    ):
        return f"function {line.strip()}"
    if ReloadedController.is_command(line) or ReloadedController.is_typo(line):
        return line
    return f"function {line.strip()}"


VALUES_HELP = (
    "[dim]The named values of the last model, in its base units. Click [bold]○ pin[/bold] to hold one where it is, "
    "or its value to type another: the next gen or run uses a pinned value in place of its draw and of an "
    "[bold]--overrides[/bold] file. [bold]● pinned[/bold] lets it be drawn again.[/dim]"
)
"""What the values pane says above its tables."""


def values_command(line: str) -> str:
    """The command a line typed while the values pane shows stands for: one of Reloaded's commands, or a typo of one without an `=` (`ReloadedController.is_typo`), runs as typed, and anything else pins a value, `name=value` at that value and a `name` alone at the value it has."""
    if ReloadedController.is_command(line):
        return line
    if "=" not in line and ReloadedController.is_typo(line):
        return line
    return f"pin {line.strip()}"


def render_log_item(item: LogItem, width: int | None = None) -> Text:
    """Turns whatever was waiting into text, on the UI side so the thread that logged never pays for it. `width` is how wide the log pane is, which lets a record's location sit flush right."""
    try:
        if isinstance(item, Text):
            return item
        if isinstance(item, LogEvent):
            return render_markup(item.message) if item.markup else Text(item.message)
        return format_record(item, width)
    except Exception as error:
        return Text(f"(a log line could not be shown: {error})", style=str(DANGER))


def selected_text(strip: Strip, start: int, end: int) -> str:
    """The text of `strip` from character `start` to `end` (to the end of the line if `end` is -1), the way it should be pasted.

    The log pads a record out so its location sits flush right, and SensAI's pane pads a question over to the right. That padding is for the eye, so a selection that takes in the location gets the message and the location with two spaces between them, a question comes without what pushed it over, and trailing spaces never come along.

    Returns:
        The text to paste.

    """
    text = strip.text
    end = len(text) if end < 0 else min(end, len(text))
    location_at: int | None = None
    offset = 0
    for segment in strip:
        meta = segment.style.meta if segment.style else {}
        if location_at is None and LOCATION_KEY in meta:
            location_at = offset
        # only what leads the line is marked
        if PADDING_KEY in meta:
            start = max(start, offset + len(segment.text))
        offset += len(segment.text)
    if location_at is None:
        return text[start:end].rstrip()
    body_end = len(text[:location_at].rstrip())
    body = text[start : min(end, body_end)] if start < body_end else ""
    location = text[max(start, location_at) : end] if end > location_at else ""
    return "  ".join(part for part in (body, location) if part).rstrip()


def highlighted(strip: Strip, style: Style) -> Strip:
    """`strip` with `style` laid over every segment. `Strip.apply_style` puts a style underneath what a segment already has, which would leave a line's own colors showing."""
    return Strip(
        [
            Segment(segment.text, segment.style + style if segment.style else style)
            for segment in strip
        ],
        strip.cell_length,
    )


class SelectableLog(RichLog):
    """A `RichLog` whose lines can be selected with the mouse and copied.

    Textual only selects text in widgets that say where each piece of text is, and a plain `RichLog` does not, so dragging across it just scrolled. This one marks every line with its position and highlights the lines a drag touched in full. A line is either selected or not, so what is highlighted is exactly what gets copied. Copying hands over the text cleaned up for pasting.
    """

    class Resized(Message):
        """The log has a new size."""

    class ReachedTop(Message):
        """The log was scrolled to its top, or further up while there."""

        def __init__(self, scrolled: "SelectableLog") -> None:
            super().__init__()
            self.scrolled = scrolled

    def on_resize(self, event: events.Resize) -> None:
        # Textual runs `RichLog`'s own handler as well
        self.post_message(self.Resized())

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        if new_value < old_value and new_value < 1:
            self.post_message(self.ReachedTop(self))

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        # the wheel moves nothing at the top, so the watcher does not see it
        if self.scroll_y < 1:
            self.post_message(self.ReachedTop(self))

    def render_line(self, y: int) -> Strip:
        strip = super().render_line(y)
        scroll_x, scroll_y = self.scroll_offset
        line_y = scroll_y + y
        if line_y >= len(self.lines):
            return strip
        selection = self.text_selection
        if selection is not None and selection.get_span(line_y) is not None:
            # only the background, so the text keeps its own colors and stays readable
            strip = highlighted(
                strip,
                self.screen.get_component_rich_style("screen--selection", partial=True),
            )
        return strip.apply_offsets(scroll_x, line_y)

    def get_selection(self, selection: Selection) -> tuple[str, str] | None:
        pieces = [
            selected_text(strip, 0, -1)
            for y, strip in enumerate(self.lines)
            if selection.get_span(y) is not None
        ]
        return "\n".join(pieces), "\n"


@dataclass(eq=False)
class LogBuffer:
    """Thread safe, bounded queue between everything that writes to the log pane and the UI.

    Any thread can `put`, and it never blocks and never grows past `capacity`. When it is full the oldest item is dropped and counted. The UI `take`s a few at a time.
    """

    capacity: int = LOG_BACKLOG
    """How many items may wait. Past this the oldest are dropped."""
    _items: deque[LogItem] = field(default_factory=deque, init=False, repr=False)
    _dropped: int = field(default=0, init=False, repr=False)
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )

    def __len__(self) -> int:
        return len(self._items)

    def put(self, item: LogItem) -> None:
        with self._lock:
            if len(self._items) >= self.capacity:
                self._items.popleft()
                self._dropped += 1
            self._items.append(item)

    def take(self, limit: int) -> tuple[list[LogItem], int]:
        """Up to `limit` of the oldest items, and how many were dropped since the last call."""
        with self._lock:
            count = min(limit, len(self._items))
            items = [self._items.popleft() for _ in range(count)]
            dropped, self._dropped = self._dropped, 0
        return items, dropped


class TuiLogHandler(logging.Handler):
    """Sends logging records to the log pane in place of the terminal handler, which would otherwise write over the screen.

    `emit` only stores the record. Formatting happens later on the UI side, so a runtime that logs on every physics step pays almost nothing for being watched.
    """

    def __init__(self, buffer: LogBuffer) -> None:
        super().__init__()
        self._buffer = buffer

    def emit(self, record: logging.LogRecord) -> None:
        self._buffer.put(record)


class FieldEditor(Input):
    """Inline editor that replaces a field's value while it is being edited."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "cancel", "Cancel", show=False)
    ]
    """The editor's key bindings."""

    class Cancelled(Message):
        """The user pressed Escape."""

    def action_cancel(self) -> None:
        self.post_message(self.Cancelled())


class ParamField(Horizontal):
    """One labeled value in the status bar.

    Clicking an `edit` field swaps its value for an editor, and clicking a `toggle` field flips it. The field only reports what the user did. The app passes it on to the controller, which decides whether the change is allowed.
    """

    class Edited(Message):
        """An edit was committed with Enter."""

        def __init__(self, key: str, text: str) -> None:
            super().__init__()
            self.key = key
            self.text = text

    class Toggled(Message):
        """A toggle field was clicked."""

        def __init__(self, key: str) -> None:
            super().__init__()
            self.key = key

    def __init__(self, key: str, kind: FieldKind) -> None:
        super().__init__(id=f"field-{key}", classes=f"-{kind}")
        self.key = key
        self.kind: FieldKind = kind
        self._raw = ""

    def compose(self) -> ComposeResult:
        yield Static(classes="label")
        yield Static(classes="value")
        yield FieldEditor(compact=True, select_on_focus=True, classes="editor")

    def on_mount(self) -> None:
        if self.kind == "edit":
            self.tooltip = "Click to edit"
        elif self.kind == "toggle":
            self.tooltip = "Click to switch on or off"

    def show(self, view: FieldView) -> None:
        self._raw = view.raw
        self.query_one(".label", Static).update(
            Text(f"{view.label} ", style=INK_SECONDARY)
        )
        self.query_one(".value", Static).update(Text(view.value, style=view.style))

    def on_click(self) -> None:
        if self.has_class("-editing"):
            return
        if self.kind == "toggle":
            self.post_message(self.Toggled(self.key))
        elif self.kind == "edit":
            editor = self.query_one(FieldEditor)
            editor.value = self._raw
            self.add_class("-editing")
            editor.focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self.post_message(self.Edited(self.key, event.value))
        self._finish_edit()

    def on_field_editor_cancelled(self, event: FieldEditor.Cancelled) -> None:
        event.stop()
        self._finish_edit()

    def on_descendant_blur(self) -> None:
        # clicking anywhere else abandons the edit
        self.remove_class("-editing")

    def _finish_edit(self) -> None:
        self.remove_class("-editing")
        self.app.query_one(CommandInput).focus()


class KeyField(Horizontal):
    """The status bar's picker of the key every run starts from: the model's initial key, or one of the keys of the last model built.

    Like `ParamField`, it only reports what was picked. The app passes it on to the controller, which refuses it during a run.
    """

    class Picked(Message):
        """A key was picked, given as what follows `key` in the command."""

        def __init__(self, value: str) -> None:
            super().__init__()
            self.value = value

    # a `Select` redraws the choice it shows only when its value changes, so one whose labels change under the same value would show a stale label, and each change builds it again instead
    choices: reactive[tuple[tuple[str, str], ...]] = reactive(
        (("default", "none"),), recompose=True
    )
    """The picker's choices, from `key_options`."""

    chosen: reactive[str] = reactive("none", recompose=True)
    """The value of the choice the session has, `none` for the initial key."""

    locked: reactive[bool] = reactive(False)
    """Whether the picker is disabled, which it is during a run."""

    def __init__(self) -> None:
        super().__init__(id="field-key")

    def watch_locked(self, locked: bool) -> None:
        # disabling needs no rebuild, and a rebuild at every run's start and end could close the app under a `Select` that is still mounting
        try:
            self.query_one(Select).disabled = locked
        except NoMatches:
            pass

    def compose(self) -> ComposeResult:
        yield Static(Text("key ", style=INK_SECONDARY), classes="label")
        yield Select(
            list(self.choices),
            value=self.chosen,
            allow_blank=False,
            compact=True,
            disabled=self.locked,
            tooltip="The key every run starts from",
        )

    def show(self, status: ControllerStatus) -> None:
        self.choices = tuple(key_options(status))
        self.chosen = "none" if status.key is None else status.key
        self.locked = status.state is not RunState.IDLE

    def on_select_changed(self, event: Select.Changed) -> None:
        event.stop()
        # a `Select` reports the value it is built with too, which is the session's and not a pick
        if not isinstance(event.value, str) or event.value == self.chosen:
            return
        self.post_message(self.Picked(event.value))
        self.app.query_one(CommandInput).focus()


class ChatPicker(Horizontal):
    """SensAI's pane's picker of the saved chat to go on with, or of a new one, with a button to rename the chosen one.

    Like `KeyField`, it only reports what was picked or typed.
    """

    class Picked(Message):
        """A chat was picked, by its id, which is empty for a new one."""

        def __init__(self, chat_id: str) -> None:
            super().__init__()
            self.chat_id = chat_id

    class RenameAsked(Message):
        """The rename button was pressed, for the chat of this id."""

        def __init__(self, chat_id: str) -> None:
            super().__init__()
            self.chat_id = chat_id

    class Renamed(Message):
        """A new title was typed for a chat."""

        def __init__(self, chat_id: str, title: str) -> None:
            super().__init__()
            self.chat_id = chat_id
            self.title = title

    locked: reactive[bool] = reactive(False)
    """Whether the picker is disabled, which it is while SensAI works."""

    def __init__(self) -> None:
        super().__init__(id=SENSAI_CHAT)
        self.choices: tuple[tuple[str, str], ...] = (("New chat", ""),)
        """The picker's choices, as (label, id) pairs."""
        self.chosen = ""
        """The id of the chat the conversation is."""

    def watch_locked(self, locked: bool) -> None:
        try:
            self.query_one(Select).disabled = locked
        except NoMatches:
            pass
        self._update_button()

    @property
    def is_open(self) -> bool:
        """Whether its list is showing, or a new title is being typed."""
        return self.has_class("-editing") or any(
            select.expanded for select in self.query(Select)
        )

    def _update_button(self) -> None:
        for button in self.query("Button.rename").results(Button):
            button.disabled = self.locked
            # there is nothing to rename before a chat has something said in it
            button.set_class(not self.chosen, "-no-chat")

    def edit(self, title: str) -> None:
        """Swaps the picker for a box that holds the chosen chat's title, to type another."""
        editor = self.query_one(FieldEditor)
        editor.value = title
        self.add_class("-editing")
        editor.focus()

    def compose(self) -> ComposeResult:
        yield Static(Text("chat ", style=INK_SECONDARY), classes="label")
        yield Select(
            self._options(),
            value=self.chosen,
            allow_blank=False,
            compact=True,
            disabled=self.locked,
            tooltip="The saved chat to go on with, the Dojo's included",
        )
        yield FieldEditor(compact=True, select_on_focus=True, classes="editor")
        yield Button(
            "rename",
            compact=True,
            classes="rename" if self.chosen else "rename -no-chat",
            disabled=self.locked,
        )

    def _options(self) -> list[tuple[Text, str]]:
        # a title is shown as typed, not read as markup
        return [(Text(label), chat_id) for label, chat_id in self.choices]

    def _fill(self) -> None:
        """Puts the choices and the chosen one in the `Select`."""
        select = self.query_one(Select)
        # filling it is not a pick
        with self.prevent(Select.Changed):
            select.set_options(self._options())
            select.value = self.chosen
        self._update_button()

    def on_mount(self) -> None:
        # `show` may have been called before the `Select` was there to fill
        self._fill()

    def show(self, choices: tuple[tuple[str, str], ...], chosen: str) -> None:
        if (choices, chosen) == (self.choices, self.chosen):
            return
        self.choices = choices
        self.chosen = chosen
        # the `Select` is filled, never rebuilt: one taken down while it mounts, as quitting just then would, brings the app down
        if self.is_mounted:
            self._fill()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(self.RenameAsked(self.chosen))

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        if title := event.value.strip():
            self.post_message(self.Renamed(self.chosen, title))
        self._finish_edit()

    def on_field_editor_cancelled(self, event: FieldEditor.Cancelled) -> None:
        event.stop()
        self._finish_edit()

    def on_descendant_blur(self, event: events.DescendantBlur) -> None:
        # clicking anywhere else abandons the edit, and the button's own blur is what starts one
        if isinstance(event.widget, FieldEditor):
            self.remove_class("-editing")

    def _finish_edit(self) -> None:
        self.remove_class("-editing")
        self.app.query_one(CommandInput).focus()

    def on_select_changed(self, event: Select.Changed) -> None:
        event.stop()
        if not isinstance(event.value, str) or event.value == self.chosen:
            return
        # the picker shows it already, so this only records it; `show` puts it right if it could not be opened
        self.chosen = event.value
        self._update_button()
        self.post_message(self.Picked(event.value))
        self.app.query_one(CommandInput).focus()


VALUE_STYLES: dict[ValueKind, str] = {
    "string": str(CODE_STRING),
    "number": str(CODE_NUMBER),
    "atom": str(CODE_ATOM),
    "punct": str(CODE_PUNCT),
    "other": str(INK_STRONG),
}
"""The color of each kind of piece of a value, so its parts read by type."""

ORIGIN_LOOKS: dict[ValueOrigin, tuple[str, str]] = {
    "pinned": ("pinned", f"bold {LINK}"),
    "file": ("overrides file", str(INK_SECONDARY)),
    "drawn": ("drawn", str(INK_MUTED)),
}
"""How the values pane words and colors where each named value came from."""

UNCATEGORIZED = "uncategorized"
"""The category a named value has when its author gave it none."""


def render_value(value: str, tokens: tuple[ValueToken, ...]) -> Text:
    """A value, each piece colored by the type it is, or all in one color when it has no pieces."""
    if not tokens:
        return Text(value, style=INK_STRONG)
    return Text.assemble(*((text, VALUE_STYLES[kind]) for text, kind in tokens))


def column_width(heading: str, entries: Iterable[str]) -> int:
    """How wide a table column is, padding included: as wide as its heading or longest entry, so the value column has the rest of the row. The stylesheet caps it at a share of the row, and a tooltip has what is cut short."""
    return max([cell_len(heading), *(cell_len(entry) for entry in entries)]) + 2


def table_cell(
    text: Text, column: str, width: int | None = None, tooltip: str | None = None
) -> Static:
    """A cell of a table pane, `width` wide when given, with a tooltip for what a narrow column cuts short."""
    cell = Static(text, classes=column)
    if width is not None:
        cell.styles.width = width
    if tooltip:
        cell.tooltip = tooltip
    return cell


class RemoveButton(Button):
    """Removes, or unpins, what is on its row. It never takes focus, so typing carries on."""

    can_focus = False
    """The button never takes focus."""

    def __init__(self, tooltip: str) -> None:
        super().__init__("✕", compact=True, classes="col-remove", tooltip=tooltip)


class EditableValue(Horizontal):
    """A value in a table pane, which a click swaps for an editor. Enter commits the edit through `commit`, and Esc or a click elsewhere drops it."""

    def __init__(self, value: str, tokens: tuple[ValueToken, ...]) -> None:
        """`value` is what the editor starts from, and `tokens` its pieces, for coloring it."""
        super().__init__(classes="col-value")
        self._raw = value
        self._tokens = tokens

    def compose(self) -> ComposeResult:
        yield Static(render_value(self._raw, self._tokens), classes="shown")
        yield FieldEditor(compact=True, select_on_focus=True, classes="editor")

    def on_mount(self) -> None:
        self.tooltip = "Click to edit"

    def commit(self, text: str) -> None:
        """Reports an edit committed with Enter, which each table's value does with a message of its own."""
        raise NotImplementedError

    def on_click(self) -> None:
        if self.has_class("-editing"):
            return
        editor = self.query_one(FieldEditor)
        editor.value = self._raw
        self.add_class("-editing")
        editor.focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self.commit(event.value)
        self._finish_edit()

    def on_field_editor_cancelled(self, event: FieldEditor.Cancelled) -> None:
        event.stop()
        self._finish_edit()

    def on_descendant_blur(self) -> None:
        # clicking anywhere else abandons the edit
        self.remove_class("-editing")

    def _finish_edit(self) -> None:
        self.remove_class("-editing")
        self.app.query_one(CommandInput).focus()


class ArgumentValue(EditableValue):
    """An argument's value, which an edit replaces."""

    class Edited(Message):
        """An edit was committed with Enter."""

        def __init__(self, key: ArgumentKey, text: str) -> None:
            super().__init__()
            self.key = key
            self.text = text

    def __init__(self, argument: ArgumentView) -> None:
        super().__init__(argument.value, argument.tokens)
        self.key = argument.key

    def commit(self, text: str) -> None:
        self.post_message(self.Edited(self.key, text))


class PinValue(EditableValue):
    """A named value, which an edit pins."""

    class Edited(Message):
        """An edit was committed with Enter."""

        def __init__(self, name: str, text: str) -> None:
            super().__init__()
            self.name = name
            self.text = text

    def __init__(self, named: NamedValueView) -> None:
        super().__init__(named.value, named.tokens)
        self.value_name = named.name

    def commit(self, text: str) -> None:
        self.post_message(self.Edited(self.value_name, text))


Completer = Callable[[str, Path], list[str]]
"""What a path box can be completed to: the text so far and the folder relative paths are read from, giving each whole completion, best first."""


class PathSuggester(Suggester):
    """Completes a path as it is typed, with the first of the completions `completer` offers. Case matters, since a path does."""

    def __init__(self, completer: Completer) -> None:
        super().__init__(case_sensitive=True)
        self._completer = completer

    async def get_suggestion(self, value: str) -> str | None:
        return self.suggest(value)

    def suggest(self, value: str) -> str | None:
        """The completion of `value`, or None when there is nothing to add to it."""
        if not value:
            return None
        return next(
            (c for c in self._completer(value, Path.cwd()) if c.startswith(value)),
            None,
        )


class CompletingEditor(FieldEditor):
    """An editor whose Tab accepts the shown completion, which Right does too, so Tab does not leave the box and drop the edit."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("tab", "complete", "Complete", show=False)
    ]
    """The editor's key bindings."""

    def action_complete(self) -> None:
        self.action_end()
        self.action_cursor_right()

    def on_resize(self) -> None:
        # the note beside the box changes width as it is typed, and an Input only scrolls to its cursor when the cursor moves
        self.call_after_refresh(self._show_cursor)

    def _show_cursor(self) -> None:
        self.scroll_to_region(
            Region(cell_len(self.value[: self.cursor_position]), 0, 1, 1),
            force=True,
            animate=False,
        )


NO_FUNCTION = ("", "none", "null")
"""What typed in place of a function's path takes the runtime or the objective away."""


def function_check(role: FunctionRole, text: str) -> Text:
    """Says whether the function `text` names is there, for a function's path as it is typed, read from the files without importing them. It is a hint: Enter still imports the function, which is what decides. A path that is not there says what could come next."""
    text = text.strip()
    if text.lower() in NO_FUNCTION:
        if role == "generator":
            return Text("✗ a generator is needed", style=str(DANGER))
        return Text(f"removes the {role}", style=INK_MUTED)
    root = Path.cwd()
    check = check_function(text, root)
    if check.ok:
        return Text(f"✓ {check.message}", style=str(SUCCESS))
    note = Text(f"✗ {check.message}", style=str(DANGER))
    # only the part after the last separator differs between the options
    cut = max(text.rfind(c) for c in "/:.") + 1
    options = [c[cut:] for c in function_candidates(text, root)[:3]]
    if options:
        note.append(f"  Tab: {', '.join(options)}", style=INK_MUTED)
    return note


class FunctionPath(EditableValue):
    """A function's import path, which an edit replaces. A function the session has none of reads `none`, and an edit gives it a path. While it is typed, a note beside it says whether the file and the function are there, and Tab completes the path."""

    class Edited(Message):
        """An edit was committed with Enter."""

        def __init__(self, role: FunctionRole, text: str) -> None:
            super().__init__()
            self.role = role
            self.text = text

    def __init__(self, function: FunctionView) -> None:
        super().__init__(function.path or "", ())
        self.role = function.role
        self._unset = function.path is None

    def compose(self) -> ComposeResult:
        shown = (
            Text("none", style=INK_MUTED)
            if self._unset
            else Text(self._raw, style=INK_STRONG)
        )
        yield Static(shown, classes="shown")
        yield CompletingEditor(
            suggester=PathSuggester(function_candidates),
            compact=True,
            select_on_focus=True,
            classes="editor",
        )
        yield Static(classes="path-check")

    def on_input_changed(self, event: Input.Changed) -> None:
        event.stop()
        self.query_one(".path-check", Static).update(
            function_check(self.role, event.value)
        )

    def commit(self, text: str) -> None:
        self.post_message(self.Edited(self.role, text))


def path_check(text: str) -> Text:
    """Says whether the file `text` names is there, for the overrides path as it is typed. Nothing, `none`, and `null` mean no file is used."""
    text = text.strip()
    if text.lower() in ("", "none", "null"):
        return Text("no file", style=INK_MUTED)
    path = Path(text).expanduser()
    if path.is_file():
        return Text("✓ found", style=str(SUCCESS))
    if path.is_dir():
        return Text("✗ a folder", style=str(DANGER))
    return Text("✗ not found", style=str(DANGER))


class OverridesPath(EditableValue):
    """The file of named values the next gen or run uses, which an edit replaces. While it is typed, a note beside it says whether the file is there, and the path shows the same note when the file has gone missing."""

    class Edited(Message):
        """An edit was committed with Enter."""

        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    def __init__(self, path: str | None) -> None:
        super().__init__(path or "", ())
        self._unset = path is None

    def compose(self) -> ComposeResult:
        if self._unset:
            shown = Text("none", style=INK_MUTED)
        else:
            shown = Text(self._raw, style=INK_STRONG)
            check = path_check(self._raw)
            if not check.plain.startswith("✓"):
                shown.append(f"  {check.plain}", style=check.style)
        yield Static(shown, classes="shown")
        yield CompletingEditor(
            suggester=PathSuggester(path_candidates),
            compact=True,
            select_on_focus=True,
            classes="editor",
        )
        yield Static(classes="path-check")

    def on_mount(self) -> None:
        self.tooltip = "Click to edit. A relative path is read from the folder Reloaded was started in."

    def on_input_changed(self, event: Input.Changed) -> None:
        event.stop()
        self.query_one(".path-check", Static).update(path_check(event.value))

    def commit(self, text: str) -> None:
        self.post_message(self.Edited(text))


class TableRow(Horizontal):
    """A row of a table pane, one cell per column. Like `ParamField`, it only reports what was done to it, and the app passes that on to the controller."""


class ArgumentRow(TableRow):
    """One argument in the arguments pane: the button that removes it, its name, its value, and the type its value was read as."""

    class Removed(Message):
        """The argument's remove button was clicked."""

        def __init__(self, key: ArgumentKey) -> None:
            super().__init__()
            self.key = key

    def __init__(self, argument: ArgumentView, widths: tuple[int, int]) -> None:
        """`widths` are the name and type columns' widths."""
        super().__init__()
        self.argument = argument
        self.widths = widths

    def compose(self) -> ComposeResult:
        label = argument_label(self.argument.key)
        yield RemoveButton(f"Remove {label}")
        # a positional argument's label is only its place, so it is quieter than a keyword's name
        style = (
            str(INK_MUTED)
            if isinstance(self.argument.key, int)
            else f"bold {INK_STRONG}"
        )
        yield table_cell(Text(label, style=style), "col-name", self.widths[0], label)
        yield ArgumentValue(self.argument)
        kind = self.argument.type_name
        yield table_cell(
            Text(kind, style=INK_SECONDARY), "col-type", self.widths[1], kind
        )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(self.Removed(self.argument.key))


class FunctionRow(TableRow):
    """One function in the functions pane: the button that removes it, when it can be removed, its name, its import path, and what it does."""

    class Removed(Message):
        """The function's remove button was clicked."""

        def __init__(self, role: FunctionRole) -> None:
            super().__init__()
            self.role = role

    def __init__(self, function: FunctionView, widths: tuple[int, int]) -> None:
        """`widths` are the name and note columns' widths."""
        super().__init__()
        self.function = function
        self.widths = widths

    def compose(self) -> ComposeResult:
        function = self.function
        if function.removable:
            yield RemoveButton(f"Remove the {function.role}")
        else:
            # keeps the name under its heading when there is nothing to remove
            yield Static(classes="col-remove")
        yield table_cell(
            Text(function.role, style=f"bold {INK_STRONG}"),
            "col-name",
            self.widths[0],
            function.role,
        )
        if function.editable:
            yield FunctionPath(function)
        else:
            yield table_cell(
                Text("loaded from a saved config", style=INK_MUTED), "col-value"
            )
        note = FUNCTION_ROLE_NOTES[function.role]
        yield table_cell(
            Text(note, style=INK_SECONDARY), "col-type", self.widths[1], note
        )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(self.Removed(self.function.role))


class PinToggle(Button):
    """A named value's pin, which a click turns on, holding the value where it is, or off. It never takes focus, so typing carries on."""

    can_focus = False
    """The toggle never takes focus."""

    def __init__(self, named: NamedValueView) -> None:
        pinned = named.origin == "pinned"
        super().__init__(
            "● pinned" if pinned else "○ pin",
            compact=True,
            classes="col-pin",
            tooltip=(
                f"Unpin {named.name}, so the next run draws it again"
                if pinned
                else f"Pin {named.name} at {named.value}"
            ),
        )
        self.set_class(pinned, "-pinned")


def value_details(named: NamedValueView) -> Text | None:
    """The line under a named value: the display name, source, and comment its author gave it, those it has, or `None` for none."""
    parts: list[Text] = []
    if named.display_name:
        parts.append(Text(named.display_name, style=INK_BODY))
    if named.source:
        parts.append(
            Text.assemble(("source ", INK_MUTED), (named.source, INK_SECONDARY))
        )
    if named.comment:
        parts.append(Text(named.comment, style=INK_SECONDARY))
    return Text(" · ", style=INK_MUTED).join(parts) if parts else None


class NamedValueRow(Vertical):
    """One named value in the values pane: its pin, name, value, unit, and where it came from, with a line under them for the details its author gave it. A pinned row is tinted. Like `ParamField`, it only reports what was done to it."""

    class PinToggled(Message):
        """The value's pin was clicked."""

        def __init__(self, name: str) -> None:
            super().__init__()
            self.name = name

    def __init__(self, named: NamedValueView, widths: tuple[int, int, int]) -> None:
        """`widths` are the name, unit, and origin columns' widths, the same in every category's table so they line up."""
        super().__init__(classes="-pinned" if named.origin == "pinned" else None)
        self.named = named
        self.widths = widths

    def compose(self) -> ComposeResult:
        named = self.named
        with Horizontal(classes="value-cells"):
            yield PinToggle(named)
            yield table_cell(
                Text(named.name, style=f"bold {INK_STRONG}"),
                "col-name",
                self.widths[0],
                named.name,
            )
            yield PinValue(named)
            yield table_cell(
                Text(named.unit, style=INK_SECONDARY), "col-unit", self.widths[1]
            )
            word, style = ORIGIN_LOOKS[named.origin]
            yield table_cell(Text(word, style=style), "col-origin", self.widths[2])
        if (details := value_details(named)) is not None:
            yield table_cell(details, "value-details", tooltip=details.plain)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(self.PinToggled(self.named.name))


def by_category(
    values: Iterable[NamedValueView],
) -> list[tuple[str, list[NamedValueView]]]:
    """The named values grouped by category, in the order each category first appears, with the uncategorized ones last."""
    groups: dict[str, list[NamedValueView]] = {}
    for value in values:
        groups.setdefault(value.category, []).append(value)
    # a stable sort, so only the uncategorized group moves
    return sorted(groups.items(), key=lambda group: group[0] == UNCATEGORIZED)


def category_title(category: str) -> str:
    return "Uncategorized" if category == UNCATEGORIZED else category


def category_heading(category: str, members: list[NamedValueView]) -> Text:
    """The heading over a category's table: its name, how many values it has, and how many of them are pinned."""
    count = len(members)
    pinned = sum(member.origin == "pinned" for member in members)
    heading = Text.assemble(
        (category_title(category), f"bold {ACCENT}"),
        (f"  {count} value{'s' if count != 1 else ''}", INK_MUTED),
    )
    if pinned:
        heading.append(f" · {pinned} pinned", style=str(LINK))
    return heading


class CategoryLink(Static):
    """A category in the values pane's list of them, which a click scrolls its table to the top of."""

    class Chosen(Message):
        """The category was clicked."""

        def __init__(self, index: int) -> None:
            super().__init__()
            self.index = index

    def __init__(
        self, index: int, category: str, members: list[NamedValueView]
    ) -> None:
        label = Text.assemble(
            (category_title(category), INK_BODY), (f" {len(members)}", INK_MUTED)
        )
        # a mark on a category that holds a pin, so the pins can be found from the list
        if any(member.origin == "pinned" for member in members):
            label.append(" ●", style=str(LINK))
        super().__init__(label, classes="category-link")
        self.index = index
        self.tooltip = f"Go to {category_title(category)}"

    def on_click(self) -> None:
        self.post_message(self.Chosen(self.index))


type Column = tuple[str, str, int | None]
"""A table column's heading, its cell class, and its width, or `None` for the value column, which takes the rest."""


class ScrollingPane(Vertical):
    """A pane whose content scrolls as one, the paragraph on what it is for included, so a user who knows the pane can scroll that away. It stays where it was scrolled to when its rows are rebuilt."""

    async def recompose(self) -> None:
        # a change rebuilds the rows, which would otherwise put a long list back at its top
        before = self._scroll()
        y = before.scroll_y if before is not None else 0.0
        await super().recompose()
        after = self._scroll()
        if after is not None:
            after.call_after_refresh(after.scroll_to, y=y, animate=False)

    def _scroll(self) -> VerticalScroll | None:
        try:
            return self.query_one(".pane-scroll", VerticalScroll)
        except NoMatches:
            return None


class TablePane(ScrollingPane):
    """A pane that lists rows under a heading row, below a paragraph on what it is for. It is locked, its rows disabled, while they cannot change."""

    locked: reactive[bool] = reactive(False, recompose=True)
    """Whether the rows are disabled."""

    INTRO: ClassVar[str] = ""
    """What the pane is for, as rich markup."""
    EMPTY: ClassVar[str] = ""
    """What the pane says while it has no rows."""

    def table(self) -> tuple[list[Column], list[TableRow]]:
        """The columns after the remove button's, and the rows."""
        raise NotImplementedError

    def compose(self) -> ComposeResult:
        # a focusable list would take the focus from the command line on a click, and lose it to the key picker when the rows are rebuilt
        with VerticalScroll(classes="pane-scroll", can_focus=False):
            yield Static(render_markup(self.INTRO), classes="table-help")
            columns, rows = self.table()
            if not rows:
                yield Static(Text(self.EMPTY, style=INK_MUTED), classes="table-empty")
                return
            with Horizontal(classes="table-header"):
                yield Static(classes="col-remove")
                for heading, column, width in columns:
                    yield table_cell(Text(heading, style=INK_MUTED), column, width)
            for row in rows:
                row.disabled = self.locked
                yield row


class ArgumentsPane(TablePane):
    """The pane that lists the arguments the generator and the runtime are passed, locked during a run."""

    INTRO = ARGS_HELP
    """The text at the top of the pane."""
    EMPTY = "No arguments yet."
    """The text shown when there is nothing to list."""

    # each change builds the rows again, which is simple, and there are only ever a few
    arguments: reactive[tuple[ArgumentView, ...]] = reactive((), recompose=True)
    """The arguments listed, from the session's status."""

    def table(self) -> tuple[list[Column], list[TableRow]]:
        widths = (
            column_width("name", (argument_label(a.key) for a in self.arguments)),
            column_width("type", (a.type_name for a in self.arguments)),
        )
        columns: list[Column] = [
            ("name", "col-name", widths[0]),
            ("value", "col-value", None),
            ("type", "col-type", widths[1]),
        ]
        return columns, [ArgumentRow(a, widths) for a in self.arguments]

    def show(self, status: ControllerStatus) -> None:
        self.arguments = status.arguments
        self.locked = status.state is not RunState.IDLE
        self.border_subtitle = "locked until the run ends" if self.locked else None


class FunctionsPane(TablePane):
    """The pane that lists the generator, the runtime, and the objective, locked during a run."""

    INTRO = FUNCTIONS_HELP
    """The text at the top of the pane."""

    functions: reactive[tuple[FunctionView, ...]] = reactive((), recompose=True)
    """The functions listed, from the session's status."""

    def table(self) -> tuple[list[Column], list[TableRow]]:
        widths = (
            column_width("function", (f.role for f in self.functions)),
            column_width("what it does", FUNCTION_ROLE_NOTES.values()),
        )
        columns: list[Column] = [
            ("function", "col-name", widths[0]),
            ("import path", "col-value", None),
            ("what it does", "col-type", widths[1]),
        ]
        return columns, [FunctionRow(f, widths) for f in self.functions]

    def show(self, status: ControllerStatus) -> None:
        self.functions = status.functions
        self.locked = status.state is not RunState.IDLE
        self.border_subtitle = "locked until the run ends" if self.locked else None


class ValuesPane(ScrollingPane):
    """The pane that lists the named values of the last model in a table for each category, with a list of the categories beside them to go to. It is locked during a run and for a model loaded from a saved config."""

    named_values: reactive[tuple[NamedValueView, ...]] = reactive((), recompose=True)
    """The named values listed, from the session's status."""

    locked: reactive[bool] = reactive(False, recompose=True)
    """Whether the rows are disabled."""

    overrides_path: reactive[str | None] = reactive(None, recompose=True)
    """The file of named values used in place of draws, from the session's status."""

    def compose(self) -> ComposeResult:
        values = self.named_values
        groups = by_category(values)
        with Horizontal(classes="values-body"):
            # a focusable list would take the focus from the command line on a click, and lose it to the key picker when the rows are rebuilt
            with VerticalScroll(classes="pane-scroll", can_focus=False):
                yield Static(render_markup(VALUES_HELP), classes="table-help")
                overrides = Horizontal(classes="overrides-row")
                overrides.disabled = self.locked
                with overrides:
                    yield Static(
                        Text("overrides file", style=INK_SECONDARY),
                        classes="overrides-label",
                    )
                    yield OverridesPath(self.overrides_path)
                if not values:
                    yield Static(
                        Text(
                            "No named values yet. They show after a generation that draws any.",
                            style=INK_MUTED,
                        ),
                        classes="table-empty",
                    )
                    return
                widths = (
                    column_width("name", (v.name for v in values)),
                    column_width("unit", (v.unit for v in values)),
                    column_width("from", (ORIGIN_LOOKS[v.origin][0] for v in values)),
                )
                # one heading row for every table, which share their widths
                with Horizontal(classes="table-header"):
                    yield Static(classes="col-pin")
                    for heading, column, width in (
                        ("name", "col-name", widths[0]),
                        ("value", "col-value", None),
                        ("unit", "col-unit", widths[1]),
                        ("from", "col-origin", widths[2]),
                    ):
                        yield table_cell(Text(heading, style=INK_MUTED), column, width)
                for index, (category, members) in enumerate(groups):
                    yield Static(
                        category_heading(category, members),
                        id=f"values-category-{index}",
                        classes="category-heading -first"
                        if index == 0
                        else "category-heading",
                    )
                    for member in members:
                        row = NamedValueRow(member, widths)
                        row.disabled = self.locked
                        yield row
            if len(groups) > 1:
                with VerticalScroll(classes="values-nav", can_focus=False):
                    yield Static(
                        Text("Categories", style=f"bold {INK_SECONDARY}"),
                        classes="values-nav-title",
                    )
                    for index, (category, members) in enumerate(groups):
                        yield CategoryLink(index, category, members)

    def on_category_link_chosen(self, message: CategoryLink.Chosen) -> None:
        message.stop()
        scroll = self._scroll()
        try:
            heading = self.query_one(f"#values-category-{message.index}")
        except NoMatches:
            return
        if scroll is not None:
            scroll.scroll_to_widget(heading, top=True, animate=False)

    def show(self, status: ControllerStatus) -> None:
        self.named_values = status.named_values
        self.overrides_path = status.overrides_path
        running = status.state is not RunState.IDLE
        self.locked = running or not status.pinnable
        pinned = sum(v.origin == "pinned" for v in status.named_values)
        if running:
            self.border_subtitle = "locked until the run ends"
        elif not status.pinnable:
            self.border_subtitle = "a saved config's values are fixed"
        elif pinned:
            self.border_subtitle = f"{pinned} of {len(status.named_values)} pinned"
        else:
            self.border_subtitle = None


REQUIREMENTS_INTRO = (
    "[dim]The requirements the runtime registers: where each stands while a run goes, updated as it is checked, "
    "and its verdict once the run ends. A live check that fails once fails the run. "
    "Metrics are measured as the run ends, and are listed below. "
    "The log also says how they went after each run.[/dim]"
)
"""What the requirements pane says above its tables."""

VERDICT_LOOKS: dict[RequirementVerdict, tuple[str, str]] = {
    "passed": ("✓", f"bold {SUCCESS}"),
    "passing": ("✓", str(SUCCESS)),
    "failed": ("✗", f"bold {DANGER}"),
    "undecided": ("·", str(INK_MUTED)),
    "waiting": ("·", str(INK_MUTED)),
    "at end": ("·", str(INK_MUTED)),
}
"""The mark and color of each verdict in the requirements pane."""


def render_requirements(requirements: tuple[RequirementView, ...]) -> RenderableType:
    """The requirements pane's table: a mark, the name, the verdict, when it is checked, the simulation time of the verdict, and what the check said."""
    if not requirements:
        return Text(
            "No requirements yet. They show once a run registers any.", style=INK_MUTED
        )
    table = Table(box=None, expand=True, pad_edge=False, header_style=str(INK_MUTED))
    table.add_column("", no_wrap=True)
    table.add_column("name", no_wrap=True, max_width=40)
    table.add_column("verdict", no_wrap=True)
    table.add_column("check", no_wrap=True)
    table.add_column("at", no_wrap=True, justify="right")
    table.add_column("message", ratio=1)
    for requirement in requirements:
        mark, style = VERDICT_LOOKS[requirement.verdict]
        at = "" if requirement.at is None else f"t={requirement.at:.3f}"
        # Text and not str, so a name or message with brackets is not read as markup
        table.add_row(
            Text(mark, style=style),
            Text(requirement.name, style=f"bold {INK_STRONG}"),
            Text(requirement.verdict, style=style),
            Text(requirement.check, style=INK_SECONDARY),
            Text(at, style=INK_SECONDARY),
            Text(requirement.message, style=INK_BODY),
        )
    return table


def render_metrics(metrics: tuple[MetricResult, ...]) -> RenderableType:
    """The requirements pane's table of metrics: a mark for one with limits, the name, the value, the limits, and what the metric said."""
    table = Table(box=None, expand=True, pad_edge=False, header_style=str(INK_MUTED))
    table.add_column("", no_wrap=True)
    table.add_column("metric", no_wrap=True, max_width=40)
    table.add_column("value", no_wrap=True, justify="right")
    table.add_column("limits", no_wrap=True)
    table.add_column("message", ratio=1)
    for metric in metrics:
        verdict: RequirementVerdict = "passed" if metric.passed else "failed"
        mark, style = VERDICT_LOOKS["at end" if metric.passed is None else verdict]
        table.add_row(
            Text(mark, style=style),
            Text(metric.name, style=f"bold {INK_STRONG}"),
            Text(metric.value_text, style=INK_BODY),
            Text(
                limits_text(metric.lower, metric.upper, metric.unit_suffix),
                style=INK_SECONDARY,
            ),
            Text(metric.message, style=INK_BODY),
        )
    return table


class RequirementsPane(Vertical):
    """The pane that lists the requirements of the run in progress as they stand, and the last run's verdicts and metrics. It has nothing to click, so its tables are redrawn in place."""

    def compose(self) -> ComposeResult:
        with VerticalScroll(classes="pane-scroll", can_focus=False):
            yield Static(render_markup(REQUIREMENTS_INTRO), classes="table-help")
            yield Static(render_requirements(()), id="requirements-table")
            metrics = Static(id="metrics-table")
            metrics.display = False
            yield metrics

    def show(self, status: ControllerStatus) -> None:
        try:
            table = self.query_one("#requirements-table", Static)
            metrics = self.query_one("#metrics-table", Static)
        except NoMatches:
            return
        table.update(render_requirements(status.requirements))
        # metrics alone do not need to be told there are no requirements
        table.display = bool(status.requirements) or not status.metrics
        metrics.display = bool(status.metrics)
        metrics.set_class(table.display, "below-requirements")
        if status.metrics:
            metrics.update(render_metrics(status.metrics))
        live = status.state is not RunState.IDLE and bool(status.requirements)
        self.border_subtitle = "live" if live else None


SENSAI_ICON = "✦"
"""The mark at the right end of the status bar while SensAI is on, whose tooltip is `SENSAI_DISCLOSURE`. A sparkle, as on the Dojo's SensAI button."""


class StatusBar(Horizontal):
    """State badge and the session's parameters, with the editable ones a click away."""

    LAYOUT: ClassVar[tuple[tuple[str, FieldKind], ...]] = (
        ("seed", "edit"),
        ("trial", "edit"),
        ("speed", "edit"),
        ("watch", "toggle"),
        ("record", "toggle"),
        ("last", "info"),
    )
    """The fields of the bar, in order."""

    def __init__(
        self,
        status: ControllerStatus,
        *,
        title: str,
        subtitle: str = "",
        sensai: bool = False,
        id: str | None = None,
    ) -> None:
        """`sensai` is whether SensAI is on, which puts its icon and disclosure at the right end."""
        super().__init__(id=id)
        self._status = status
        self._title = title
        self._subtitle = subtitle
        self._sensai = sensai

    def compose(self) -> ComposeResult:
        yield Static(id="badge")
        for key, kind in self.LAYOUT:
            yield ParamField(key, kind)
            # beside the other settings that choose what a run starts from
            if key == "trial":
                yield KeyField()
        yield Static(id="title")
        if self._sensai:
            icon = Static(SENSAI_ICON, id="sensai")
            icon.tooltip = SENSAI_DISCLOSURE
            yield icon

    def on_mount(self) -> None:
        self.show(self._status)

    def on_resize(self) -> None:
        self._fit_title()

    def show(self, status: ControllerStatus) -> None:
        self._status = status
        self.query_one("#badge", Static).update(render_badge(status.state))
        views = {view.key: view for view in status_fields(status)}
        for param in self.query(ParamField):
            param.show(views[param.key])
        self.query_one(KeyField).show(status)
        # the fields just changed width, which changes how much room the title has
        self.call_after_refresh(self._fit_title)

    def _fit_title(self) -> None:
        # the title takes whatever width the fields leave over
        try:
            title = self.query_one("#title", Static)
        except NoMatches:
            return
        title.update(fit_title(self._title, self._subtitle, title.size.width))


class ExplainButton(Button):
    """Shows and hides the short hint, on the command line, that says what the command being typed will do. It never takes focus, so typing carries on."""

    can_focus = False
    """The button never takes focus."""

    def __init__(self) -> None:
        super().__init__("?", id="explain-button")
        self.tooltip = "Say what the command you have typed will do"


CONTROL_ICONS: dict[str, str] = {
    "gen": "↻",
    "run": "▶",
    "pause": "‖",
    "step": "⇥",
    "stop": "■",
}
"""The symbol on each control button, by the command it types. Each must be one cell wide in a monospace font, or the row stops lining up. Plain geometric and arrow characters are used because they exist in nearly every font, unlike the emoji style media symbols."""


class ControlButton(Button):
    """One of the buttons that control a run. Pressing it types its `command`. It never takes focus, so typing carries on."""

    can_focus = False
    """The button never takes focus."""

    def __init__(
        self, command: str, label: str, tooltip: str, *, disabled: bool
    ) -> None:
        super().__init__(
            label, id=f"control-{command}", compact=True, disabled=disabled
        )
        self.command = command
        self.tooltip = tooltip


class ControlBar(Horizontal):
    """The row of buttons that start, hold, step, and stop a run, each showing its key and lit only when it applies."""

    BUTTONS: ClassVar[tuple[tuple[str, str, str, str], ...]] = (
        # the command it types, its label, the action its key is bound to, and its tooltip
        ("gen", "Gen", "submit('gen')", "Generate the model without running it"),
        (
            "run",
            "Run",
            "submit('run')",
            "Generate and run the runtime, or carry a paused run on",
        ),
        ("pause", "Pause", "toggle_pause", "Hold the run where it is"),
        ("step", "Step", "submit('step')", "Advance the run by one step"),
        ("stop", "Stop", "submit('stop')", "Abort the run"),
    )
    """The buttons of the bar, in order."""

    def __init__(
        self,
        shortcuts: list[Binding],
        state: RunState,
        has_runtime: bool,
        *,
        id: str | None = None,
    ) -> None:
        super().__init__(id=id)
        self._shortcuts = shortcuts
        self._enabled = control_states(state, has_runtime)

    def compose(self) -> ComposeResult:
        for command, label, action, tooltip in self.BUTTONS:
            key = next(
                (
                    b.key_display
                    for b in self._shortcuts
                    if b.action == action and b.show
                ),
                None,
            )
            text = f"{CONTROL_ICONS[command]} {label}"
            if key is not None:
                text += f" [dim]{escape_markup(key)}[/dim]"
            yield ControlButton(
                command, text, tooltip, disabled=not self._enabled[command]
            )

    def show(self, state: RunState, has_runtime: bool) -> None:
        enabled = control_states(state, has_runtime)
        for button in self.query(ControlButton):
            button.disabled = not enabled[button.command]


class CommandSuggester(Suggester):
    """Completes the command being typed, and also the command after `explain`, so `explain hel` becomes `explain help`."""

    EXPLAIN = "explain "
    """The prefix of a command that asks what another does."""

    def __init__(self, commands: Iterable[str]) -> None:
        super().__init__(case_sensitive=False)
        self._commands = tuple(commands)

    async def get_suggestion(self, value: str) -> str | None:
        return self.suggest(value)

    def suggest(self, value: str) -> str | None:
        """The command `value` is the start of, or None. Case does not matter, as in the suggestion the command line shows."""
        value = value.casefold()
        if value.startswith(self.EXPLAIN):
            rest = value.removeprefix(self.EXPLAIN)
            if not rest:
                return None
            return next(
                (
                    self.EXPLAIN + command
                    for command in self._commands
                    if command != self.EXPLAIN and command.startswith(rest)
                ),
                None,
            )
        return next(
            (command for command in self._commands if command.startswith(value)), None
        )


class CommandInput(Input):
    """Command line with Up and Down history, and Tab completion that switches the pane when there is nothing to complete."""

    class SwitchPane(Message):
        """Tab was pressed with nothing to complete, which switches the pane between the log and SensAI."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("up", "history_previous", "Previous command", show=False),
        Binding("down", "history_next", "Next command", show=False),
        Binding("tab", "complete", "Complete", show=False),
    ]
    """The command box's key bindings."""

    PLACEHOLDER = "Type a command, enter to repeat previous, or help"
    """The hint shown in an empty command box."""

    def __init__(self, suggestions: Iterable[str], *, id: str | None = None) -> None:
        self._commands = CommandSuggester(suggestions)
        super().__init__(
            placeholder=self.PLACEHOLDER,
            suggester=self._commands,
            id=id,
        )
        # a blink redraws the screen twice a second, and a terminal drops the underline of the link under the mouse on every redraw, so ctrl+click on a link in the log missed
        self.set_reactive(CommandInput.cursor_blink, False)
        self._history: list[str] = []
        self._cursor: int | None = None
        self._draft = ""

    def remember(self, value: str) -> None:
        if value and (not self._history or self._history[-1] != value):
            self._history.append(value)
        self._cursor = None
        self._draft = ""

    def action_complete(self) -> None:
        """Accepts the suggested completion, the same as pressing Right at the end of the line. With nothing to complete (an empty line, a question, a whole command), asks for the other pane instead."""
        completion = self._commands.suggest(self.value) if self.value else None
        if completion is None or len(completion) <= len(self.value):
            self.post_message(self.SwitchPane())
            return
        self.action_end()
        self.action_cursor_right()

    def action_history_previous(self) -> None:
        if not self._history:
            return
        if self._cursor is None:
            self._draft = self.value
            self._cursor = len(self._history) - 1
        elif self._cursor > 0:
            self._cursor -= 1
        self._show_history()

    def action_history_next(self) -> None:
        if self._cursor is None:
            return
        if self._cursor < len(self._history) - 1:
            self._cursor += 1
        else:
            self._cursor = None
        self._show_history()

    def _show_history(self) -> None:
        self.value = (
            self._draft if self._cursor is None else self._history[self._cursor]
        )
        self.cursor_position = len(self.value)


class HelpScreen(ModalScreen[None]):
    """Lists the commands and key bindings."""

    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape,q", "dismiss", "Close")]
    """The screen's key bindings."""

    def __init__(
        self,
        commands: list[tuple[str, str]],
        keys: list[tuple[str, str]],
        close_keys: list[str],
    ) -> None:
        """`close_keys` are the keys that opened the help, which close it too. A modal screen does not pass keys on to the app, so it has to bind them itself."""
        super().__init__()
        self._commands = commands
        self._keys = keys
        self._close_keys = close_keys

    def on_key(self, event: events.Key) -> None:
        if event.key in self._close_keys:
            event.stop()
            self.dismiss()

    def compose(self) -> ComposeResult:
        body = VerticalScroll(Static(self._render_body()), id="help-body")
        body.border_subtitle = "Esc to close"
        yield body

    def _render_body(self) -> RenderableType:
        def grid(rows: list[tuple[str, str]]) -> Table:
            table = Table.grid(padding=(0, 2))
            table.add_column(style=f"bold {LINK}", no_wrap=True)
            table.add_column(style=INK_BODY)
            for left, right in rows:
                table.add_row(left, right)
            return table

        return Group(
            Text("Commands", style=f"bold {INK_STRONG}"),
            grid(self._commands),
            Text(""),
            Text("Keys and mouse", style=f"bold {INK_STRONG}"),
            grid(self._keys),
        )


OfferAnswer = Literal["yes", "later", "never"]


class IndexOfferScreen(ModalScreen[OfferAnswer]):
    """Asks whether to get search by meaning ready."""

    # so that Enter, or whatever was being typed, starts nothing
    AUTO_FOCUS = "#later"
    """The button that has focus when the screen opens."""
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "dismiss('later')", "Not now")
    ]
    """The screen's key bindings."""

    def __init__(self, offer: IndexOffer) -> None:
        super().__init__()
        self._offer = offer

    def compose(self) -> ComposeResult:
        with Vertical(id="offer-body") as body:
            body.border_title = self._offer.title
            body.border_subtitle = "Esc: not now"
            yield Static(self._offer.message)
            with Horizontal(id="offer-buttons"):
                yield Button("Not now", id="later")
                yield Button("Index now", id="yes", variant="primary")
                yield Button("Don't ask again", id="never")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        match event.button.id:
            case "yes":
                self.dismiss("yes")
            case "never":
                self.dismiss("never")
            case _:
                self.dismiss("later")


class ReloadedApp(App[None]):
    """Terminal UI for a Reloaded session.

    It owns no session logic. Everything the user types or clicks goes to the `ReloadedController`, and everything the controller reports comes back as events.
    """

    TITLE = APP_TITLE
    """The app's title."""
    AUTO_FOCUS = "#command"
    """What has focus when the app starts."""
    CSS_PATH = "tui.tcss"
    """The app's stylesheet."""
    # Ctrl+P is Quick Open in VS Code, and the palette has nothing of ours in it
    ENABLE_COMMAND_PALETTE = False
    """Whether Textual's command palette is offered."""

    def __init__(
        self,
        controller: ReloadedController,
        backend: ViewerBackend,
        *,
        keys: ReloadedKeySettings | None = None,
        subtitle: str = "",
        watch_css: bool = False,
        explain: bool = True,
        rain_seconds: float = 1.5,
        logs: LogBuffer | None = None,
        sensai: bool = False,
        search_index: bool = False,
    ) -> None:
        """`keys` are the keyboard shortcuts, `watch_css` re-applies `tui.tcss` the moment it is saved, for working on the layout, `explain` sets whether the hint on what the typed command does starts out showing, `rain_seconds` is how long the digital rain plays on the way out, where 0 skips it, `logs` is a buffer that already holds what was logged before the app started, which the log pane shows first and the app goes on filling, `sensai` is whether SensAI is on, which shows its icon and disclosure in the status bar and decides what SensAI's pane says first, and `search_index` is whether to look after search by meaning: indexing or offering a model once started, showing in SensAI's pane how far any indexing has got, and saying on its bottom edge, while SensAI is on, whether searches use it."""
        super().__init__(watch_css=watch_css)
        self._search_index = search_index
        self.shortcuts = shortcut_bindings(keys or ReloadedKeySettings())
        """The keys bound to actions, in the order the footer shows them."""
        for binding in self.shortcuts:
            self.bind(
                binding.key,
                binding.action,
                description=binding.description,
                show=binding.show,
                key_display=binding.key_display,
            )
        self._explain_at_start = explain
        self._rain_seconds = rain_seconds
        self._controller = controller
        self._backend = backend
        self.sub_title = subtitle
        self._saved_handlers: list[logging.Handler] = []
        self._log_handler: TuiLogHandler | None = None
        self._logs = logs if logs is not None else LogBuffer()
        self._quitting = False
        self._sensai = sensai
        self._sensai_unread = False
        # whether SensAI is working, and how full its context window is, which the bottom edge of its pane shows
        self._sensai_working = False
        self._sensai_context: tuple[float | None, bool] = (None, False)
        self._search_status: SearchStatus | None = None
        self._requirements_mark: bool | None = None
        self._problem_timer: Timer | None = None
        # what SensAI has done and written of the answer it is working on, how much
        # of that is shown, and the timer that shows more
        self._sensai_progress: list[str] = []
        self._sensai_written = ""
        self._sensai_shown = 0
        self._sensai_reveal: Timer | None = None
        # what has gone into SensAI's conversation, to draw it again from, and the
        # width and ages it was last drawn with
        self._sensai_said: list[SensAIEvent] = []
        self._sensai_drawn: tuple[int, list[str]] = (0, [])
        controller.sink = self._deliver

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Whether a binding's action can be used now."""
        # the Run key has nothing to do without a runtime function, so grey it out
        if (
            action == "submit"
            and parameters == ("run",)
            and not self._controller.has_runtime
        ):
            return None
        # and Pause and Step have nothing to hold unless a run is going or paused
        if action == "toggle_pause" or (action == "submit" and parameters == ("step",)):
            running = self._controller.status().state in (
                RunState.RUNNING,
                RunState.PAUSED,
            )
            return True if running else None
        return True

    def get_theme_variable_defaults(self) -> dict[str, str]:
        """The defaults of the stylesheet's own variables."""
        # the stylesheet is parsed before the mojo theme is selected, so it needs a value for each custom variable it uses
        return {"surface-inset": str(SURFACE_INSET), "scrim": str(SCRIM)}

    def compose(self) -> ComposeResult:
        """Lays out the app."""
        yield StatusBar(
            self._controller.status(),
            title=APP_TITLE,
            subtitle=self.sub_title,
            sensai=self._sensai,
            id="status",
        )
        yield ControlBar(
            self.shortcuts,
            self._controller.status().state,
            self._controller.has_runtime,
            id="controls",
        )
        # one pane, which shows the log, the conversation with SensAI, the functions, the arguments, the named values, or the requirements; its title switches it
        with ContentSwitcher(initial=PANE_IDS["log"], id="panes"):
            yield SelectableLog(
                id=PANE_IDS["log"], wrap=True, highlight=False, max_lines=10_000
            )
            # the log only adds lines, so the answer being written grows below it and joins it once whole
            with Vertical(id=PANE_IDS["sensai"]):
                yield ChatPicker()
                # no line limit, which would drop the earlier messages that scrolling up brings in
                yield SelectableLog(id=SENSAI_LOG, wrap=True, highlight=False)
                with VerticalScroll(id=SENSAI_LIVE):
                    yield Static(id=f"{SENSAI_LIVE}-text")
                with Horizontal(id=SENSAI_INDEX):
                    yield Static(id=f"{SENSAI_INDEX}-label")
                    yield ProgressBar(id=f"{SENSAI_INDEX}-bar", show_eta=False)
                    # whoever is indexing says how long is left, since this app may have opened partway
                    yield Static(id=f"{SENSAI_INDEX}-left")
            yield FunctionsPane(id=PANE_IDS["functions"])
            yield ArgumentsPane(id=PANE_IDS["args"])
            yield ValuesPane(id=PANE_IDS["values"])
            yield RequirementsPane(id=PANE_IDS["requirements"])
        with Horizontal(id="command-row"):
            with Horizontal(id="command-box") as command_box:
                command_box.border_title = COMMAND_BOX_TITLES["log"]
                yield CommandInput(COMMAND_SUGGESTIONS, id="command")
                yield Static(id="hint")
            yield ExplainButton()
        yield Footer(compact=True)

    def on_mount(self) -> None:
        """Sets the theme and starts collecting output."""
        self.register_theme(MOJO_THEME)
        self.theme = MOJO_THEME.name
        self.ansi_theme_dark = MOJO_ANSI_THEME
        self.begin_capture_print(self)
        self._install_log_handler()
        self.set_interval(LOG_FLUSH_SECONDS, self._flush_logs)
        self.set_interval(VIEWER_CHECK_SECONDS, self._check_viewer)
        self.set_interval(REQUIREMENTS_SECONDS, self._refresh_requirements)
        self._set_explain(self._explain_at_start)
        self._refresh_pane_titles()
        self.query_one(f"#{SENSAI_LOG}", SelectableLog).write(
            sensai_intro(self._sensai)
        )
        self.query_one(f"#{PANE_IDS['sensai']}").border_subtitle = context_subtitle(
            None
        )
        self.query_one(ChatPicker).display = self._sensai
        # how long ago each chat and message was moves on
        self.set_interval(CHAT_AGES_SECONDS, self._refresh_chat_picker)
        self.set_interval(CHAT_AGES_SECONDS, self._redraw_sensai)

        self._controller.start()
        if self._search_index:
            self._in_background(self._start_search)
            self.set_interval(INDEXING_SECONDS, self._refresh_indexing)
            if self._sensai:
                self.set_interval(SEARCH_STATUS_SECONDS, self._check_search)

    def _in_background(self, work: Callable[[], object]) -> None:
        # not a Textual worker, which quitting would wait for
        threading.Thread(target=work, daemon=True, name="reloaded-index").start()

    def _from_background(self, work: Callable[[], object]) -> None:
        # the app may have closed meanwhile, leaving nobody to tell
        with suppress(RuntimeError):
            self.call_from_thread(work)

    def _start_search(self) -> None:
        # one after the other, so that they do not each load SensAI at once
        self._index_if_stale()
        self._look_for_offer()
        if self._sensai:
            self._look_at_search()

    def _index_if_stale(self) -> None:
        try:
            process = index_if_stale()
        except (OSError, ValueError) as exc:
            self._report_error(str(exc))
            return
        # success says nothing, as the progress bar and search label already show it
        if process is not None:
            self._in_background(lambda: self._wait_for_index(process))

    def _wait_for_index(self, process: subprocess.Popen[bytes]) -> bool:
        if process.wait() == 0:
            return True
        self._report_error(
            f"Indexing failed. See {home_relative(SEARCH_INDEX_LOG_FILE)}"
        )
        return False

    def _report_error(self, message: str) -> None:
        self._from_background(
            lambda: self.notify(message, severity="error", markup=False)
        )

    def _check_search(self) -> None:
        self._in_background(self._look_at_search)

    def _look_at_search(self) -> None:
        try:
            status = search_status()
        except (OSError, ValueError):
            # such as a settings file saved halfway, which leaves what was shown
            return
        self._from_background(lambda: self._show_search(status))

    def _show_search(self, status: SearchStatus | None) -> None:
        self._search_status = status
        self._refresh_sensai_subtitle()

    def action_explain_search(self) -> None:
        """Says what the search label at the bottom of SensAI's pane means."""
        if self._search_status is not None:
            self.notify(self._search_status.detail, markup=False)

    def _look_for_offer(self) -> None:
        offer = index_offer()
        if offer is not None:
            self._from_background(
                lambda: self.push_screen(
                    IndexOfferScreen(offer),
                    lambda answer: self._answer_offer(offer, answer),
                )
            )

    def _answer_offer(self, offer: IndexOffer, answer: OfferAnswer | None) -> None:
        if answer == "yes":
            self._in_background(lambda: self._index(offer))
        elif answer == "never":
            stop_offering()
            self.notify("Turn it back on with the sensai.prompt_to_index setting.")

    def _index(self, offer: IndexOffer) -> None:
        try:
            process = accept_offer(offer)
        except (OSError, ValueError) as exc:
            self._report_error(str(exc))
            return
        self._from_background(lambda: self.notify("Indexing in the background."))
        if self._wait_for_index(process):
            self._from_background(lambda: self.notify("The search index is ready."))

    def on_unmount(self) -> None:
        """Stops collecting output and shuts the controller down."""
        self.end_capture_print(self)
        self._remove_log_handler()
        self._controller.shutdown()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Runs the command that was entered."""
        if not isinstance(event.input, CommandInput):
            return
        value = event.value
        event.input.clear()
        event.input.remember(value.strip())
        self._clear_problem()
        text = self._routed(value)
        if text is None:
            return
        # a question shows up in SensAI's pane once it is asked
        if text.strip() and ReloadedController.sensai_question(text) is None:
            self._logs.put(
                Text.assemble(
                    ("> ", f"bold {ACCENT}"), (text.strip(), f"bold {INK_STRONG}")
                )
            )
        self._controller.submit(text)

    def on_input_changed(self, event: Input.Changed) -> None:
        """Updates the explanation as the command is typed."""
        if isinstance(event.input, CommandInput):
            self._refresh_explain()

    def on_text_selected(self, event: events.TextSelected) -> None:
        """Copies selected text to the clipboard."""
        # letting go of a drag over the log copies what it selected, so copying is not a separate step
        text = self.screen.get_selected_text()
        if text:
            self.copy_to_clipboard(text)
            count = text.count("\n") + 1
            self.notify(
                f"{count} line{'s' if count != 1 else ''}",
                title="Copied to the clipboard",
            )

    def on_click(self, event: events.Click) -> None:
        """Copies a clicked file location."""
        # a drag that ends over a location is a selection, not a click on the location
        if self.screen.get_selected_text():
            return
        # a log line's file and line copy themselves, ready to paste into an editor's quick open
        location = event.style.meta.get(LOCATION_KEY)
        if isinstance(location, str):
            event.stop()
            self.copy_to_clipboard(location)
            self.notify(location, title="Copied to the clipboard")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Runs the pressed button's command."""
        if isinstance(event.button, ExplainButton):
            event.stop()
            self.action_toggle_explain()
        elif isinstance(event.button, ControlButton):
            event.stop()
            self._controller.submit(event.button.command)

    def on_param_field_edited(self, message: ParamField.Edited) -> None:
        """Applies an edited setting."""
        match message.key:
            case "seed":
                self._controller.set_seed(message.text)
            case "trial":
                self._controller.set_trial(message.text)
            case "speed":
                self._controller.set_speed(message.text)

    def on_key_field_picked(self, message: KeyField.Picked) -> None:
        """Applies the picked keyframe."""
        self._controller.set_key(message.value)

    def on_argument_value_edited(self, message: ArgumentValue.Edited) -> None:
        """Applies an edited argument."""
        self._controller.edit_argument(message.key, message.text)

    def on_argument_row_removed(self, message: ArgumentRow.Removed) -> None:
        """Removes an argument."""
        self._controller.remove_argument(message.key)

    def on_function_path_edited(self, message: FunctionPath.Edited) -> None:
        """Applies an edited function path."""
        self._controller.set_function(message.role, message.text)

    def on_function_row_removed(self, message: FunctionRow.Removed) -> None:
        """Removes a function."""
        self._controller.remove_function(message.role)

    def on_overrides_path_edited(self, message: OverridesPath.Edited) -> None:
        """Applies an edited overrides file."""
        self._controller.set_overrides(message.text)

    def on_pin_value_edited(self, message: PinValue.Edited) -> None:
        """Applies an edited pinned value."""
        self._controller.edit_named_value(message.name, message.text)

    def on_named_value_row_pin_toggled(self, message: NamedValueRow.PinToggled) -> None:
        """Pins or unpins a named value."""
        self._controller.toggle_pin(message.name)

    def on_param_field_toggled(self, message: ParamField.Toggled) -> None:
        """Flips a switch."""
        match message.key:
            case "watch":
                self._controller.toggle_watch()
            case "record":
                self._controller.toggle_record()

    async def on_controller_message(self, message: ControllerMessage) -> None:
        """Shows what the controller reports."""
        match message.event:
            case StatusEvent(status=status):
                self._apply_status(status)
            case LogEvent(message=text, problem=True):
                self._show_problem(text)
            case HelpEvent():
                self.action_help()
            case ExitEvent():
                await self.action_quit()
            case ShowPaneEvent(pane=pane):
                self.action_show_pane(pane)
            case SensAIEvent():
                self._write_sensai(message.event)
            case SensAIProgressEvent(label=label):
                self._sensai_progress.append(label)
                self._draw_sensai_live()
            case SensAIStreamEvent(text=None):
                self._end_sensai_live()
            case SensAIStreamEvent(text=str() as text):
                self._sensai_written += text
                if self._sensai_reveal is None:
                    self._sensai_reveal = self.set_interval(
                        REVEAL_SECONDS, self._reveal_sensai
                    )
            case SensAIReadEvent(messages=messages):
                self._sensai_said = list(messages)
                # drawn again now if the pane is seen, and when it next is if not
                self._sensai_drawn = (0, [])
                self._redraw_sensai()
            case SensAIClearedEvent():
                sensai = self._find(SelectableLog, f"#{SENSAI_LOG}")
                if sensai is not None:
                    sensai.clear()
                    sensai.write(
                        sensai_intro(self._sensai), width=self._pane_width() or None
                    )
                self._sensai_said.clear()
                # a chat was opened, or left
                self._refresh_chat_picker()
            case SensAIContextEvent(fraction=fraction, estimated=estimated):
                self._sensai_context = (fraction, estimated)
                self._refresh_sensai_subtitle()
            case SensAIBusyEvent(busy=busy):
                self._sensai_working = busy
                self._refresh_sensai_subtitle()
                picker = self._find(ChatPicker)
                if picker is not None:
                    picker.locked = busy
                if not busy:
                    # the answer may have started a chat
                    self._refresh_chat_picker()
                # what the typed line would do depends on whether SensAI is free
                self._refresh_explain()

    def on_print(self, event: events.Print) -> None:
        """Logs printed output."""
        text = event.text.rstrip("\n")
        if text:
            self._logs.put(Text(text, style=str(DANGER) if event.stderr else INK_BODY))

    def action_help(self) -> None:
        """Shows the help screen."""
        labels: dict[str, list[str]] = {}
        for binding in self.shortcuts:
            labels.setdefault(binding.description, []).append(key_label(binding.key))
        keys = [(" / ".join(names), action) for action, names in labels.items()]
        self.push_screen(
            HelpScreen(
                self._controller.help_entries(),
                keys + _EXTRA_KEY_HELP,
                close_keys=[b.key for b in self.shortcuts if b.action == "help"],
            )
        )

    def action_submit(self, command: str) -> None:
        """Runs a command."""
        # the stop key stops what is in front: SensAI while its pane shows and it is working, and the run otherwise
        if (
            command == "stop"
            and self._shown_pane() == "sensai"
            and self._controller.sensai_busy
        ):
            self._controller.stop_sensai()
            return
        self._controller.submit(command)

    def action_stop_sensai(self) -> None:
        """Stops what SensAI is working on, which the `stop` at the bottom of its pane asks for."""
        self._controller.stop_sensai()
        command = self._find(CommandInput)
        if command is not None:
            command.focus()

    def action_toggle_pause(self) -> None:
        """Pauses or resumes the run."""
        self._controller.toggle_pause()

    def on_command_input_switch_pane(self, _message: CommandInput.SwitchPane) -> None:
        """Shows the next pane."""
        self.action_show_pane(next_pane(self._shown_pane()))

    def action_compact_sensai(self) -> None:
        """Summarizes the conversation with SensAI so far, which the `compact` at the bottom of its pane asks for."""
        self._controller.submit("sensai compact")
        command = self._find(CommandInput)
        if command is not None:
            command.focus()

    def action_show_pane(self, pane: str) -> None:
        """Shows the log, SensAI's conversation, the functions, the arguments, the named values, or the requirements in the pane, which the pane's title and the `log`, `sensai`, `functions`, `args`, `values`, and `requirements` commands ask for."""
        switcher = self._find(ContentSwitcher, "#panes")
        if switcher is None:
            return
        shown = pane_named(pane)
        switcher.current = PANE_IDS[shown]
        if shown == "sensai":
            self._sensai_unread = False
            self._refresh_chat_picker()
            self.call_after_refresh(self._redraw_sensai)
        # what typing does changes with the pane, so the box says which it is
        box = self._find(Horizontal, "#command-box")
        if box is not None:
            box.border_title = COMMAND_BOX_TITLES[shown]
        self._refresh_pane_titles()
        self._refresh_placeholder()
        self._refresh_explain()
        # a click on the title would leave the focus on the pane, where typing goes nowhere
        command = self._find(CommandInput)
        if command is not None:
            command.focus()

    def on_chat_picker_picked(self, message: ChatPicker.Picked) -> None:
        """Goes on with the picked chat, or starts a new one."""
        if message.chat_id:
            self._controller.open_sensai_chat(message.chat_id)
        else:
            self._controller.submit("sensai clear")
        self._refresh_chat_picker()

    def on_chat_picker_rename_asked(self, message: ChatPicker.RenameAsked) -> None:
        """Starts the rename from the chat's whole title, which its choice cuts short."""
        if title := self._controller.sensai_chat_title(message.chat_id):
            self.query_one(ChatPicker).edit(title)

    def on_chat_picker_renamed(self, message: ChatPicker.Renamed) -> None:
        """Renames the chat."""
        self._controller.rename_sensai_chat(message.chat_id, message.title)
        self._refresh_chat_picker()

    def on_app_focus(self, _event: events.AppFocus) -> None:
        """Reads the saved chats again, since the Dojo may have changed them while this was out of focus."""
        self._refresh_chat_picker()
        self._redraw_sensai()

    def on_selectable_log_resized(self, _message: SelectableLog.Resized) -> None:
        """Draws SensAI's conversation again once its pane has a new width, or is shown again after one."""
        self._redraw_sensai()

    def on_selectable_log_reached_top(self, message: SelectableLog.ReachedTop) -> None:
        """Puts the saved chat's earlier messages above those shown once SensAI's conversation is scrolled to its top."""
        sensai = message.scrolled
        if (
            sensai.id != SENSAI_LOG
            # it may have moved on since, and drawing it again would move a selection
            or sensai.scroll_y >= 1
            or sensai.text_selection is not None
        ):
            return
        if older := self._controller.older_sensai_messages():
            self._sensai_said[:0] = older
            self._redraw_sensai(prepended=True)

    def _refresh_chat_picker(self) -> None:
        # read only while it is seen, and left alone while SensAI works
        picker = self._find(ChatPicker)
        if (
            picker is None
            or not self._sensai
            or self._sensai_working
            or self._shown_pane() != "sensai"
        ):
            return
        # the open chat may have been spoken in elsewhere too
        self._controller.refresh_sensai_chat()
        # rebuilding it would close its list under the user
        if not picker.is_open:
            picker.show(*self._controller.sensai_chat_choices())

    def action_toggle_explain(self) -> None:
        """Shows or hides the explanation."""
        self._set_explain(not self.query_one("#hint", Static).display)
        self.query_one(CommandInput).focus()

    def action_help_quit(self) -> None:
        """Ctrl+C is left for copying text, so say how to quit rather than let Textual name Ctrl+Q, which some terminals never pass along."""
        quit_key = next(
            (
                binding.key_display or key_label(binding.key)
                for binding in self.shortcuts
                if binding.action == "quit" and binding.show
            ),
            None,
        )
        message = (
            "Type [b]quit[/b] to quit."
            if quit_key is None
            else f"Press [b]{quit_key}[/b], or type [b]quit[/b], to quit."
        )
        self.notify(
            message,
            title="Do you want to quit?",
        )

    async def action_quit(self) -> None:
        """Stops the run and quits."""
        if self._quitting:
            return
        self._quitting = True
        # stopping a run can take a moment, so keep the event loop free while it winds down
        await asyncio.to_thread(self._controller.shutdown)
        if self._rain_seconds > 0:
            self.push_screen(RainScreen(self._rain_seconds), self._leave)
        else:
            self.exit()

    def _leave(self, _result: None) -> None:
        self.exit()

    def _show_problem(self, message: str) -> None:
        """Puts on the command box's lower edge that the last command was not understood or not carried out, for `PROBLEM_SECONDS`."""
        box = self._find(Horizontal, "#command-box")
        if box is None:
            return
        line = Text.assemble(("✗ ", f"bold {DANGER}"), render_markup(message))
        # the edge has one row
        line = Text(" ").join(line.split("\n"))
        box.border_subtitle = Content.from_rich_text(line)
        if self._problem_timer is not None:
            self._problem_timer.stop()
        self._problem_timer = self.set_timer(PROBLEM_SECONDS, self._clear_problem)

    def _clear_problem(self) -> None:
        if self._problem_timer is not None:
            self._problem_timer.stop()
            self._problem_timer = None
        box = self._find(Horizontal, "#command-box")
        if box is not None:
            box.border_subtitle = None

    def _refresh_indexing(self) -> None:
        row = self._find(Horizontal, f"#{SENSAI_INDEX}")
        label = self._find(Static, f"#{SENSAI_INDEX}-label")
        bar = self._find(ProgressBar, f"#{SENSAI_INDEX}-bar")
        left = self._find(Static, f"#{SENSAI_INDEX}-left")
        if row is None or label is None or bar is None or left is None:
            return
        progress = indexing_progress()
        appeared = progress is not None and not row.display
        # indexing starting or ending changes how searches work
        if self._sensai and row.display != (progress is not None):
            self._check_search()
        row.display = progress is not None
        if progress is None:
            return
        label.update(Text(progress.stage, style=INK_SECONDARY))
        bar.update(total=progress.total or None, progress=progress.done)
        left.update(Text(progress.left, style=INK_SECONDARY))
        # the conversation gives up a line, and its end must stay in view
        if appeared and (sensai := self._find(SelectableLog, f"#{SENSAI_LOG}")):
            self.call_after_refresh(sensai.scroll_end, animate=False)

    def _refresh_requirements(self) -> None:
        # a live check can decide a requirement mid-run without an event, which the title's mark shows from any pane
        status = self._controller.status()
        if status.state is RunState.IDLE:
            return
        self._mark_requirements(status)
        pane = self._find(RequirementsPane)
        if pane is not None and self._shown_pane() == "requirements":
            pane.show(status)

    def _mark_requirements(self, status: ControllerStatus) -> None:
        mark = requirements_mark(status.requirements)
        if mark != self._requirements_mark:
            self._requirements_mark = mark
            self._refresh_pane_titles()

    async def _check_viewer(self) -> None:
        if not self._backend.is_running():
            await self.action_quit()

    def _set_explain(self, shown: bool) -> None:
        self.query_one("#hint", Static).display = shown
        self.query_one(ExplainButton).set_class(shown, "-open")
        self._refresh_explain()
        self._refresh_placeholder()

    def _find[W: Widget](
        self, widget_type: type[W], selector: str | None = None
    ) -> W | None:
        """The widget, or `None` once the screen is being torn down. Late messages and timer ticks can still arrive then, and must not crash the app on its way out."""
        try:
            if selector is None:
                return self.query_one(widget_type)
            return self.query_one(selector, widget_type)
        except NoMatches:
            return None

    def _shown_pane(self) -> Pane:
        switcher = self._find(ContentSwitcher, "#panes")
        current = None if switcher is None else switcher.current
        return next(
            (pane for pane, widget in PANE_IDS.items() if widget == current), "log"
        )

    def _routed(self, value: str) -> str | None:
        """Reads a line typed into the command box.

        While SensAI's pane shows, a line that is not one of Reloaded's commands is a question for it, so `sensai` need not be typed. While the functions show, `name=path` sets a function (`functions_command`), while the arguments show, a line adds an argument (`argument_command`), and while the named values show, `name=value` pins one (`values_command`). In any of them, an empty line does nothing rather than run the last command again.

        Returns:
            What the line is for the controller, or `None` when it is nothing.

        """
        shown = self._shown_pane()
        # the requirements are watched while a run goes, so typing there is as in the log
        if shown in ("log", "requirements"):
            return value
        if not value.strip():
            return None
        if shown == "functions":
            return functions_command(value)
        if shown == "args":
            return argument_command(value)
        if shown == "values":
            return values_command(value)
        if ReloadedController.is_command(value):
            return value
        return f"sensai {value.strip()}"

    def _refresh_explain(self) -> None:
        hint = self._find(Static, "#hint")
        command = self._find(CommandInput)
        if hint is None or command is None or not hint.display:
            return
        text = self._routed(command.value)
        if text is not None:
            sentence = self._controller.describe(text)
        elif self._shown_pane() == "functions":
            sentence = "Type runtime=sim.runtime to set a function."
        elif self._shown_pane() == "args":
            sentence = "Type name=value, or a value, to add it."
        elif self._shown_pane() == "values":
            sentence = "Type name=value to pin it."
        else:
            sentence = "Type a question, or a command."
        hint.update(Text(sentence, style=INK_SECONDARY))

    def _refresh_pane_titles(self) -> None:
        title = pane_title(
            self._shown_pane(), self._sensai_unread, self._requirements_mark
        )
        for pane, _name in PANES:
            widget = self._find(Widget, f"#{PANE_IDS[pane]}")
            if widget is not None:
                widget.border_title = title

    def _refresh_sensai_subtitle(self) -> None:
        pane = self._find(Widget, f"#{PANE_IDS['sensai']}")
        if pane is not None:
            fraction, estimated = self._sensai_context
            pane.border_subtitle = context_subtitle(
                fraction, estimated, self._sensai_working, self._search_status
            )

    def _pane_width(self) -> int:
        """How wide the pane's text is: its log's, inside the border and beside the scrollbar. Both logs share the place, so the shown one is asked first, since a hidden one has no width or the one from before a resize."""
        widths = {
            log: widget.scrollable_content_region.width
            for log in (PANE_IDS["log"], SENSAI_LOG)
            if (widget := self._find(SelectableLog, f"#{log}")) is not None
        }
        shown = SENSAI_LOG if self._shown_pane() == "sensai" else PANE_IDS["log"]
        return widths.get(shown) or max(widths.values(), default=0)

    def _reveal_sensai(self) -> None:
        backlog = len(self._sensai_written) - self._sensai_shown
        if backlog <= 0:
            self._stop_sensai_reveal()
            return
        self._sensai_shown += reveal_step(backlog)
        self._draw_sensai_live()

    def _stop_sensai_reveal(self) -> None:
        if self._sensai_reveal is not None:
            self._sensai_reveal.stop()
            self._sensai_reveal = None

    def _draw_sensai_live(self) -> None:
        """Shows below SensAI's conversation what it has done for the answer it is working on, a line each, and as much of the answer as is revealed."""
        live = self._find(VerticalScroll, f"#{SENSAI_LIVE}")
        shown = self._find(Static, f"#{SENSAI_LIVE}-text")
        if live is None or shown is None:
            return
        if not live.display:
            live.display = True
            # the conversation gives up room to the answer, and the question must stay in view
            sensai = self._find(SelectableLog, f"#{SENSAI_LOG}")
            if sensai is not None:
                self.call_after_refresh(sensai.scroll_end, animate=False)
        lines = [Text(label, style=INK_SECONDARY) for label in self._sensai_progress]
        if written := self._sensai_written[: self._sensai_shown]:
            if lines:
                lines.append(Text(""))
            width = live.scrollable_content_region.width or self._pane_width()
            lines.append(render_markdown(written, width))
        shown.update(Text("\n").join(lines))
        # the newest of it stays in view while it is longer than the space for it
        self.call_after_refresh(live.scroll_end, animate=False)

    def _end_sensai_live(self) -> None:
        """Clears what was shown of the answer SensAI was working on, which gives way to the whole answer at once, or to why there is none, however much of it was still to be revealed."""
        self._stop_sensai_reveal()
        self._sensai_progress = []
        self._sensai_written = ""
        self._sensai_shown = 0
        live = self._find(VerticalScroll, f"#{SENSAI_LIVE}")
        shown = self._find(Static, f"#{SENSAI_LIVE}-text")
        if live is None or shown is None:
            return
        shown.update("")
        live.display = False

    def _write_sensai(self, event: SensAIEvent) -> None:
        sensai = self._find(SelectableLog, f"#{SENSAI_LOG}")
        if sensai is None:
            return
        self._sensai_said.append(event)
        self._draw_sensai_event(sensai, event, self._pane_width())
        if event.markdown and self._shown_pane() == "log":
            self._sensai_unread = True
            self._refresh_pane_titles()

    def _draw_sensai_event(
        self,
        sensai: SelectableLog,
        event: SensAIEvent,
        width: int,
        scroll_end: bool | None = None,
    ) -> None:
        """Writes a question against the right edge, and an answer or a note against the left."""
        # a blank line between one message and the next
        if event.question or event.markdown:
            sensai.write(Text(""), scroll_end=scroll_end)
        if event.question:
            text = question_block(event, width)
        elif event.markdown:
            text = sensai_header(event).append("\n")
            text.append_text(_answer_markdown(event.message, width))
        else:
            text = render_markup(event.message)
        sensai.write(text, width=width or None, scroll_end=scroll_end)

    def _redraw_sensai(self, prepended: bool = False) -> None:
        """Draws SensAI's conversation again when the pane's width, or how long ago something was said, has changed, or earlier messages were `prepended`, since a line of a log stays as it was written."""
        sensai = self._find(SelectableLog, f"#{SENSAI_LOG}")
        if (
            sensai is None
            or self._shown_pane() != "sensai"
            # drawing it again would move a selection to other text
            or sensai.text_selection is not None
        ):
            return
        width = self._pane_width()
        drawn = (
            width,
            [time_ago(e.sent) for e in self._sensai_said if e.sent is not None],
        )
        if drawn == self._sensai_drawn and not prepended:
            return
        self._sensai_drawn = drawn
        at_end = sensai.is_vertical_scroll_end and not prepended
        place, below = sensai.scroll_y, len(sensai.lines) - sensai.scroll_y
        sensai.clear()
        sensai.write(sensai_intro(self._sensai), width=width or None, scroll_end=False)
        for event in self._sensai_said:
            self._draw_sensai_event(sensai, event, width, scroll_end=False)
        # at once, or the log would seem to be at its top until it was next drawn
        if at_end:
            sensai.scroll_end(animate=False, force=True, immediate=True, x_axis=False)
        else:
            # what is prepended goes in above, so the place is then counted from the end
            if prepended:
                place = len(sensai.lines) - below
            sensai.scroll_to(y=place, animate=False, force=True, immediate=True)

    def _refresh_placeholder(self) -> None:
        # with the hint showing, it already says what Enter does
        command = self._find(CommandInput)
        hint = self._find(Static, "#hint")
        if command is None or hint is None:
            return
        if self._shown_pane() == "sensai":
            command.placeholder = "Ask SensAI a question, or type a command"
        elif self._shown_pane() == "functions":
            command.placeholder = (
                "Type runtime=sim.runtime to set a function, or type a command"
            )
        elif self._shown_pane() == "args":
            command.placeholder = (
                "Type name=value or a value to add an argument, or type a command"
            )
        elif self._shown_pane() == "values":
            command.placeholder = "Type name=value to pin a value, or type a command"
        elif hint.display:
            command.placeholder = CommandInput.PLACEHOLDER
        elif self._controller.status().state is RunState.PAUSED:
            command.placeholder = "Press Enter to step, or type a command"
        else:
            last = self._controller.status().last_command
            command.placeholder = f"Press Enter to repeat '{last}', or type a command"

    def _apply_status(self, status: ControllerStatus) -> None:
        bar = self._find(StatusBar)
        if bar is not None:
            bar.show(status)
        self._refresh_placeholder()
        self._refresh_explain()
        self.refresh_bindings()
        controls = self._find(ControlBar)
        if controls is not None:
            controls.show(status.state, self._controller.has_runtime)
        functions = self._find(FunctionsPane)
        if functions is not None:
            functions.show(status)
        arguments = self._find(ArgumentsPane)
        if arguments is not None:
            arguments.show(status)
        values = self._find(ValuesPane)
        if values is not None:
            values.show(status)
        requirements = self._find(RequirementsPane)
        if requirements is not None:
            requirements.show(status)
        self._mark_requirements(status)
        # SensAI's pane has its context gauge on that edge instead
        log = self._find(SelectableLog, f"#{PANE_IDS['log']}")
        if log is not None:
            summary = run_summary(status)
            log.border_subtitle = (
                None if summary is None else Content.from_rich_text(summary)
            )

    def _deliver(self, event: ControllerEvent) -> None:
        # log lines share one ordered buffer with the logging records, so they cannot overtake each other
        if isinstance(event, LogEvent):
            self._logs.put(event)
            # the log may not be in view, so a problem is shown by the command line too
            if event.problem:
                self.post_message(ControllerMessage(event))
        else:
            self.post_message(ControllerMessage(event))

    def _flush_logs(self) -> None:
        log = self._find(SelectableLog, f"#{PANE_IDS['log']}")
        if log is None:
            return
        items, dropped = self._logs.take(LOG_LINES_PER_FLUSH)
        width = log.scrollable_content_region.width
        lines = [render_log_item(item, width) for item in items]
        if dropped:
            lines.insert(
                0,
                Text(
                    f"{dropped} log lines were skipped because they arrived too fast to show.",
                    style=str(WARNING),
                ),
            )
        if lines:
            # at the pane's own width, so a location flush right is flush with the edge and long lines wrap there
            log.write(Text("\n").join(lines), width=width or None)

    def _install_log_handler(self) -> None:
        root = logging.getLogger()
        self._saved_handlers = [h for h in root.handlers if isinstance(h, RichHandler)]
        for handler in self._saved_handlers:
            root.removeHandler(handler)
        handler = TuiLogHandler(self._logs)
        handler.addFilter(TerminalFilter())
        root.addHandler(handler)
        self._log_handler = handler

    def _remove_log_handler(self) -> None:
        root = logging.getLogger()
        if self._log_handler is not None:
            root.removeHandler(self._log_handler)
            self._log_handler = None
        for handler in self._saved_handlers:
            root.addHandler(handler)
        self._saved_handlers = []
