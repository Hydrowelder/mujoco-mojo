# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The commands of a Reloaded session and the state behind them."""

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, assert_never
from uuid import uuid4

from rich.markup import escape

import mujoco_mojo.runtime as rt
from mujoco_mojo.mj_state import MjState
from mujoco_mojo.utils import chat_store
from mujoco_mojo.utils.arguments import (
    ValueToken,
    smart_parse,
    split_keyword,
    type_name,
    value_tokens,
)
from mujoco_mojo.utils.log import get_logger

from .backends.base import ConnectionInfo, OnReloadCallback, ViewerBackend
from .named_values import overrides_in, pinned_value, shown_value
from .watcher import FileWatcher

if TYPE_CHECKING:
    from numpydantic import NDArray

    # pydantic-ai is the optional `sensai` extra, which the controller only loads when asked
    from pydantic_ai.messages import ModelMessage

    from mujoco_mojo.stochas import NamedValue
    from mujoco_mojo.utils.sensai.compaction import ContextGauge
    from mujoco_mojo.utils.statusing import MetricResult, RequirementResult

logger = get_logger(__name__)

__all__ = [
    "COMMAND_SUGGESTIONS",
    "FUNCTION_ROLES",
    "ArgumentKey",
    "ArgumentView",
    "ControllerEvent",
    "ControllerStatus",
    "EventSink",
    "ExitEvent",
    "FunctionRole",
    "FunctionView",
    "HelpEvent",
    "LogEvent",
    "NamedValueView",
    "Outcome",
    "Pane",
    "ReloadedController",
    "ReloadedSession",
    "RequirementView",
    "RunState",
    "SensAIBusyEvent",
    "SensAIClearedEvent",
    "SensAIContextEvent",
    "SensAIEvent",
    "SensAIProgressEvent",
    "SensAIReadEvent",
    "SensAIStreamEvent",
    "ShowPaneEvent",
    "StatusEvent",
    "ValueOrigin",
    "argument_label",
    "connection_lines",
    "control_states",
    "function_role",
    "read_run_target",
    "speed_label",
]

COMMAND_SUGGESTIONS = (
    "gen",
    "run",
    "seed ",
    "trial ",
    "key ",
    "watch",
    "record",
    "dojo",
    "stop",
    "help",
    "explain ",
    "sensai ",
    "log",
    "generate",
    "quit",
    "runtime",
    "run until time ",
    "run until step ",
    "pause",
    "step ",
    "speed ",
    "arg ",
    "args",
    "kwarg ",
    "function ",
    "functions",
    "pin ",
    "unpin ",
    "overrides ",
    "values",
    "requirements",
)
"""Command names offered as completions by the terminal UI."""

_HOLD_HELP = (
    "Type [bold]run[/bold] to carry on, [bold]step[/bold] or press Enter to advance, "
    "or [bold]stop[/bold] to end the run."
)
_MANUAL_HELP = (
    "Speed is 0, so the run steps only when you press Enter. "
    "Give a speed, as in [bold]run 1[/bold], to let it run."
)
_INVALID_TARGET = (
    "[bold red]Invalid target.[/bold red] Use: run until time <N> or run until step <N>"
)
_EXPLAIN_IS_NOT_AI = "[dim][cyan]✦[/cyan] explain only says what a command does. For an answer from AI, ask [bold]sensai <question>[/bold].[/dim]"
_CHATS_LISTED = 10
_DAMAGED_CHAT = "[bold red]SensAI:[/bold red] This chat's file could not be read. [bold]sensai clear[/bold] starts a new one."
_SENSAI_MISSING = '[bold red]SensAI is not installed.[/bold red] Install it with [bold]pip install "mujoco-mojo\\[sensai]"[/bold].'
_BUSY_HINT = (
    "[dim]A run is in progress - type [bold]stop[/bold] to cancel it, or "
    "[bold]pause[/bold], [bold]step[/bold], [bold]speed[/bold], or [bold]run[/bold] to control it.[/dim]"
)
_COMMAND_WORDS = (
    "gen",
    "generate",
    "run",
    "seed",
    "trial",
    "key",
    "watch",
    "record",
    "dojo",
    "stop",
    "halt",
    "pause",
    "step",
    "speed",
    "help",
    "quit",
    "explain",
    "sensai",
    "log",
    "arg",
    "args",
    "kwarg",
    "function",
    "functions",
    "pin",
    "unpin",
    "overrides",
    "values",
    "requirements",
)
_TAKES_ARGUMENT = (
    "run",
    "step",
    "speed",
    "seed",
    "trial",
    "key",
    "arg",
    "kwarg",
    "function",
    "pin",
    "unpin",
    "overrides",
)
"""The commands that read what follows them. Any other command is only itself."""
_ALIASES = {
    "gen": ("g", "generate"),
    "run": ("r", "runtime"),
    "watch": ("w",),
    "record": ("rec",),
    "stop": ("halt", "abort"),
    "help": ("h", "?"),
    "pause": ("p",),
}
"""Other words for each command that takes no argument."""
_CANONICAL = {
    alias: command for command, aliases in _ALIASES.items() for alias in aliases
}


def _shortened(title: str) -> str:
    """A chat's title, short enough for a line of a list."""
    return title if len(title) <= 50 else f"{title[:49].rstrip()}..."


def time_ago(ms: int) -> str:
    """How long ago a time was, in the words of the Dojo's chat."""
    seconds = max(0, chat_store.now_ms() - ms) // 1000
    if seconds < 60:
        return "Just now"
    if seconds < 3600:
        return f"{seconds // 60}m ago"
    if seconds < 86400:
        return f"{seconds // 3600}h ago"
    return f"{seconds // 86400}d ago"


def speed_label(speed: float) -> str:
    """A speed as it is written in the status bar and the log: `manual` for 0, which steps only on Enter, `inf` for as fast as the machine goes, and otherwise a multiple of real time such as `0.5x`."""
    if speed == 0:
        return "manual"
    if math.isinf(speed):
        return "inf"
    return f"{speed:g}x"


def _canonical(word: str) -> str:
    """The command a word stands for, so `g` and `generate` both read as `gen`. Anything that is not an alias comes back unchanged."""
    return _CANONICAL.get(word, word)


def _edit_distance(a: str, b: str) -> int:
    """How many letters must be changed, added, or removed, or pairs of neighbors swapped, to turn `a` into `b`."""
    # rows of the distance table: the one two rows up is what a swap of neighbors reads
    above_previous: list[int] = []
    previous: list[int] = list(range(len(b) + 1))
    for i, letter in enumerate(a, 1):
        current: list[int] = [i]
        for j, other in enumerate(b, 1):
            cost: int = min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + int(letter != other),
            )
            if i > 1 and j > 1 and letter == b[j - 2] and a[i - 2] == other:
                cost = min(cost, above_previous[j - 2] + 1)
            current.append(cost)
        above_previous, previous = previous, current
    distance: int = previous[-1]
    return distance


def closest_command(word: str) -> str | None:
    """The command `word` is most likely a typo of, as `trial` for `trail`: one a letter away, or two for a word of seven letters or more. `None` for a command, a word of fewer than three letters, or one that is not that close to any command."""
    word = word.lower()
    if len(word) < 3 or _canonical(word) in _COMMAND_WORDS:
        return None
    allowed = 1 if len(word) < 7 else 2
    distance, command = min((_edit_distance(word, c), c) for c in _COMMAND_WORDS)
    # a tie goes to the first by name
    return command if distance <= allowed else None


def _words(command: str) -> str:
    """A command and its aliases, as shown in the help."""
    return " / ".join((command, *_ALIASES[command]))


class RunState(StrEnum):
    """Whether a run is going."""

    IDLE = "idle"
    """No run is going."""
    RUNNING = "running"
    """A run is stepping."""
    PAUSED = "paused"
    """A run is paused."""
    STOPPING = "stopping"
    """A run has been asked to stop."""


class Outcome(StrEnum):
    """How the most recent job ended."""

    SUCCESS = "success"
    """The run ended normally."""
    SATISFIED = "satisfied"
    """The run ended because its requirements were met."""
    TERMINATED = "terminated"
    """A requirement ended the run."""
    STOPPED = "stopped"
    """The user stopped the run."""
    FAILED = "failed"
    """The run raised an error."""
    UNMET = "requirements failed"
    """The run finished, or a requirement ended it early, but a requirement failed."""


type ArgumentKey = int | str
"""Which argument passed to the generator and the runtime: a positional one by its position, or a keyword one by its name."""


def argument_label(key: ArgumentKey) -> str:
    """An argument's name as the log and the arguments pane write it: `args[0]` for the first positional one, and the name of a keyword one."""
    return f"args[{key}]" if isinstance(key, int) else key


def _assignment(key: ArgumentKey, value: Any) -> str:
    """An argument and its value as the log and the hint write it, such as `mode = 'fast' (str)`."""
    return f"{argument_label(key)} = {value!r} ({type_name(value)})"


@dataclass(frozen=True)
class ArgumentView:
    """One argument passed to the generator and the runtime, as the arguments pane lists it."""

    key: ArgumentKey
    """Which argument it is."""
    value: str
    """The value's `repr`, which editing starts from. A literal's reads back as the same value."""
    type_name: str
    """The type the value was read as, from `type_name`."""
    tokens: tuple[ValueToken, ...] = ()
    """The pieces of `value`, each with the kind of value it writes, for coloring it by type."""

    @classmethod
    def of(cls, key: ArgumentKey, value: Any) -> "ArgumentView":
        """The view of an argument's value."""
        return cls(key, repr(value), type_name(value), tuple(value_tokens(value)))


type FunctionRole = Literal["generator", "runtime", "objective"]
"""Which of the session's functions: the one that builds the model, the one that runs it, or the one that scores each run."""

FUNCTION_ROLES: tuple[FunctionRole, ...] = ("generator", "runtime", "objective")
"""The functions in the order the functions pane lists them."""


def function_role(word: str) -> FunctionRole | None:
    """The function `word` names, in any case, or `None` when it names none."""
    return next((role for role in FUNCTION_ROLES if role == word.strip().lower()), None)


@dataclass(frozen=True)
class FunctionView:
    """One of the session's functions, as the functions pane lists it."""

    role: FunctionRole
    """Which of the session's functions it is."""
    path: str | None
    """The function's import path. `None` for a runtime or objective the session has none of, and for the generator of a session loaded from a saved config."""
    editable: bool
    """Whether it can be given a path. The generator of a session loaded from a saved config cannot."""

    @property
    def removable(self) -> bool:
        """Whether it can be taken away: the runtime and the objective when set, and never the generator."""
        return self.role != "generator" and self.path is not None


type ValueOrigin = Literal["drawn", "file", "pinned"]
"""Where a named value of the last model came from: drawn by the generator, set by the overrides file, or pinned during the session."""


@dataclass(frozen=True)
class NamedValueView:
    """One named value of the last model, as the values pane lists it, with the details its author gave it."""

    name: str
    """The value's name."""
    value: str
    """The value as it is typed, which editing starts from: one number as itself, and an array as a list."""
    tokens: tuple[ValueToken, ...]
    """The pieces of `value`, each with the kind of value it writes, for coloring it by type."""
    unit: str
    """The unit the value is in, the model's base unit for its quantity, or empty for none."""
    origin: ValueOrigin
    """Where the value came from."""
    category: str
    """The group it was given, such as `Mass Property`, which the values pane makes a table of."""
    display_name: str | None = None
    """The name shown in place of `name`."""
    source: str | None = None
    """Where the value comes from, such as a paper or a datasheet."""
    comment: str = ""
    """The comment on the value."""

    @classmethod
    def of(cls, named: "NamedValue[NDArray]", origin: ValueOrigin) -> "NamedValueView":
        """The view of a named value."""
        value = shown_value(named.stored_value)
        return cls(
            name=str(named.name),
            value=repr(value),
            tokens=tuple(value_tokens(value)),
            unit="" if named.unit is None else str(named.unit),
            origin=origin,
            category=named.category,
            display_name=named.display_name,
            source=named.source,
            comment=named.comment,
        )


type RequirementVerdict = Literal[
    "waiting", "undecided", "passing", "passed", "failed", "at end"
]
"""Where a requirement stands: not checked yet, checked without a verdict, passing its live checks so far, passed or failed for the run, or checked only once the run ends."""


@dataclass(frozen=True)
class RequirementView:
    """One requirement, as the requirements pane lists it: where it stands while a run goes on, and its verdict once the run ends."""

    name: str
    """The requirement's name."""
    check: str
    """When it is checked, such as `every 10 steps` or `end of run`."""
    verdict: RequirementVerdict
    """Where the requirement stands."""
    at: float | None
    """The simulation time the verdict is from, or `None` without one."""
    message: str
    """The message of its latest check."""

    @staticmethod
    def check_label(every: int | None) -> str:
        """How often the requirement is checked, in words."""
        if every is None:
            return "end of run"
        return "every step" if every == 1 else f"every {every} steps"

    @classmethod
    def live(cls, state: rt.RequirementState) -> "RequirementView":
        """A requirement partway through a run. A live check that failed once fails it for the run, even if it passes now."""
        check = cls.check_label(state.every)
        if state.every is None:
            return cls(state.name, check, "at end", None, "")
        if state.latched:
            verdict: RequirementVerdict = "passed" if state.verdict else "failed"
            return cls(state.name, check, verdict, state.checked_at, state.message)
        if state.failed_at is not None:
            return cls(state.name, check, "failed", state.failed_at, state.message)
        if state.checked_at is None:
            return cls(state.name, check, "waiting", None, "")
        verdict = "passing" if state.verdict else "undecided"
        return cls(state.name, check, verdict, state.checked_at, state.message)

    @classmethod
    def final(cls, result: "RequirementResult") -> "RequirementView":
        """A requirement's verdict for a run that ended."""
        verdict: RequirementVerdict = "passed" if result.passed else "failed"
        return cls(
            result.name,
            cls.check_label(result.every),
            verdict,
            result.decided_at,
            result.message,
        )


@dataclass(frozen=True)
class ControllerStatus:
    """Snapshot of everything the terminal UI shows about the session."""

    state: RunState
    """Whether a run is going."""
    last_command: str
    """The command an empty line repeats."""
    seed: int | None
    """The seed of the random draws."""
    trial_num: int
    """The trial number."""
    playback_speed: float
    """How fast a run plays."""
    watch: bool
    """Whether files are watched for changes."""
    record: bool
    """Whether runs are recorded."""
    last_duration: float | None
    """How long the last run took."""
    last_outcome: Outcome | None
    """How the last run ended."""
    last_detail: str | None = None
    """What the most recent run's outcome was about: the error that failed it, or the requirement that ended it early."""
    key: str | None = None
    """The key every run starts from, by name (or by index for a key without one), or `None` for the model's initial key."""
    key_names: tuple[str, ...] = ()
    """The name of each key of the last model built, in order, with an empty string for a key without one."""
    initial_key: str | None = None
    """The name of the last model's key marked `initial`, or `None` if no key is."""
    arguments: tuple[ArgumentView, ...] = ()
    """The positional arguments in order, then the keyword ones, that the next gen or run passes to the generator and the runtime."""
    functions: tuple[FunctionView, ...] = ()
    """The generator, the runtime, and the objective, in that order, that the next gen or run calls."""
    last_score: float | None = None
    """What the objective gave the most recent run, or `None` when it was not scored."""
    named_values: tuple[NamedValueView, ...] = ()
    """The named values of the last model in the order they were drawn, then any pin it did not draw, each pin showing the value the next gen or run uses."""
    overrides_path: str | None = None
    """The JSON file of named values the next gen or run uses in place of draws, or `None` for no file."""
    pinnable: bool = True
    """Whether named values can be pinned, which they cannot for a model loaded from a saved config."""
    requirements: tuple[RequirementView, ...] = ()
    """The requirements of the run in progress as they stand, or the verdicts of the last run."""
    metrics: "tuple[MetricResult, ...]" = ()
    """The metrics of the last run, which are measured as it ends."""


def requirement_lines(results: "list[RequirementResult]") -> list[str]:
    """What the log says about a run's requirements, as rich markup: that they all passed, or which failed and why. Nothing for a run that registered none."""
    if not results:
        return []
    total = len(results)
    noun = "requirement" if total == 1 else "requirements"
    failed = [result for result in results if not result.passed]
    if not failed:
        return [f"[green]✓ {total} of {total} {noun} passed.[/green]"]
    return [
        f"[bold red]✗ {len(failed)} of {total} {noun} failed:[/bold red]",
        *(
            f"  [red]{escape(result.name)}[/red]: {escape(result.message)}"
            for result in failed
        ),
    ]


def metric_lines(results: "list[MetricResult]") -> list[str]:
    """What the log says about a run's metrics, as rich markup: each one's value and what was said about it. Nothing for a run that registered none."""
    if not results:
        return []
    return [
        "[bold]Metrics[/bold]",
        *(
            f"  {escape(result.name)}: {escape(result.value_text)}"
            + (f" [dim]({escape(result.message)})[/dim]" if result.message else "")
            for result in results
        ),
    ]


def score_line(score: float, prior: float | None) -> str:
    """What the log says about a run's objective score, as rich markup, with the score before it to compare."""
    was = "" if prior is None else f" [dim](was {prior:.6g})[/dim]"
    return f"[bold]Score[/bold] {score:.6g}{was}"


def key_options(status: ControllerStatus) -> list[tuple[str, str]]:
    """The choices of a key picker, as (label, value) pairs whose value is what follows `key` in the command.

    `none` comes first, for the model's initial key (or its default state when no key is initial), then each key of the last model built, labeled with its number. The chosen key is added at the end when that model does not have it, so a picker can always show what is chosen.

    Returns:
        The choices.

    """

    def numbered(index: int, name: str) -> str:
        return f"{index}: {name or '(no name)'}"

    names = status.key_names
    initial = status.initial_key
    if initial is not None and initial in names:
        first = f"initial ({numbered(names.index(initial), initial)})"
    else:
        first = "default"
    options = [(first, "none")]
    for index, name in enumerate(names):
        options.append((numbered(index, name), name or str(index)))
    if status.key is not None and all(value != status.key for _, value in options):
        options.append((f"{status.key} (not in the model)", status.key))
    return options


def control_states(state: RunState, has_runtime: bool) -> dict[str, bool]:
    """Which control buttons apply in `state`, by the command each one types. A button that does not apply is greyed out."""
    idle = state is RunState.IDLE
    running = state is RunState.RUNNING
    paused = state is RunState.PAUSED
    return {
        "gen": idle,
        "run": has_runtime and (idle or paused),
        "pause": running,
        "step": running or paused,
        "stop": running or paused,
    }


def read_run_target(words: list[str]) -> rt.RunTarget | None:
    """The target `until time <N>` or `until step <N>` writes, as in `run until time 3`, or `None` if the words are anything else."""
    if len(words) != 3 or words[0] != "until":
        return None
    match words[1]:
        case "time":
            kind = rt.TargetKind.TIME
        case "step" | "steps":
            kind = rt.TargetKind.STEP
        case _:
            return None
    try:
        value = float(words[2])
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0:
        return None
    if kind is rt.TargetKind.STEP and value != int(value):
        return None
    return rt.RunTarget(kind, value)


@dataclass(frozen=True)
class LogEvent:
    """A line for the log pane."""

    message: str
    """The line to log."""
    markup: bool = True
    """Whether `message` is rich markup (the default) or plain text."""
    problem: bool = False
    """Whether it says a command was not understood or not carried out as asked, which the terminal UI also shows by the command line, since the log may not be in view."""


@dataclass(frozen=True)
class StatusEvent:
    """The controller's state changed."""

    status: ControllerStatus
    """The new state."""


Pane = Literal["log", "sensai", "functions", "args", "values", "requirements"]
"""What the terminal UI's one pane shows: the log, the conversation with SensAI, the functions, the arguments, the named values, or the requirements."""

_PANE_COMMANDS: dict[str, Pane] = {
    "log": "log",
    "functions": "functions",
    "args": "args",
    "values": "values",
    "requirements": "requirements",
}
"""The commands that show a pane, besides `sensai`, which also asks."""


@dataclass(frozen=True)
class ShowPaneEvent:
    """Show `pane` in the terminal UI's pane, in place of the other one."""

    pane: Pane
    """The pane to show."""


@dataclass(frozen=True)
class SensAIEvent:
    """A line of the conversation with SensAI, which the terminal UI shows in a pane of its own, apart from the log."""

    message: str
    """Rich markup, or markdown when `markdown` is set."""
    markdown: bool = False
    """Whether `message` is an answer, in markdown."""
    question: bool = False
    """Whether `message` is the question that was asked, as typed (plain text)."""
    sent: int | None = None
    """When a question or an answer was said, in milliseconds since the epoch."""
    model: str = ""
    """The model an answer came from."""
    stopped: bool = False
    """Whether an answer was stopped before it was whole."""


@dataclass(frozen=True)
class SensAIReadEvent:
    """The open chat was spoken in elsewhere, so its pane shows these messages in place of what it had."""

    messages: tuple[SensAIEvent, ...]
    """The saved chat from the earliest message the pane showed, oldest first."""


@dataclass(frozen=True)
class SensAIClearedEvent:
    """The conversation with SensAI was started over, so its pane empties."""


@dataclass(frozen=True)
class SensAIStreamEvent:
    """A piece of SensAI's answer as the model writes it, for the terminal UI to show before the answer is done, or None once it is over: what was shown of it and of SensAI's progress gives way to the whole answer, or to why there is none, which follows."""

    text: str | None
    """A piece of the answer, or none when it has ended."""


@dataclass(frozen=True)
class SensAIProgressEvent:
    """What SensAI is doing while it works out an answer, such as a search of the docs or a page it reads, for the terminal UI to show until the answer comes."""

    label: str
    """What the agent is doing."""


@dataclass(frozen=True)
class SensAIContextEvent:
    """How full the context window is with the conversation with SensAI, for the terminal UI to show beside its pane."""

    fraction: float | None
    """The share of the window the conversation takes up, or None before SensAI has answered, when nothing has been measured."""
    estimated: bool = False
    """Whether the window is a guess, for a model whose window is not known."""


@dataclass(frozen=True)
class SensAIBusyEvent:
    """SensAI started or finished working on an answer or a summary, for the terminal UI to offer to stop it meanwhile."""

    busy: bool
    """Whether SensAI is working."""


@dataclass(frozen=True)
class HelpEvent:
    """The user asked for the command list."""


@dataclass(frozen=True)
class ExitEvent:
    """The user asked to close Reloaded."""


ControllerEvent = (
    LogEvent
    | StatusEvent
    | HelpEvent
    | ExitEvent
    | ShowPaneEvent
    | SensAIEvent
    | SensAIReadEvent
    | SensAIClearedEvent
    | SensAIContextEvent
    | SensAIStreamEvent
    | SensAIProgressEvent
    | SensAIBusyEvent
)
EventSink = Callable[[ControllerEvent], None]


class ReloadedSession(Protocol):
    """The slice of `MojoReloaded` the controller reads, writes, and calls."""

    runtime: str | None
    """The path of the runtime function."""
    workdir: Path
    """The working directory."""
    seed: int | None
    """The seed of the random draws."""
    trial_num: int
    """The trial number."""
    watch: bool
    """Whether files are watched for changes."""
    record: bool
    """Whether runs are recorded."""
    playback_speed: float
    """How fast a run plays."""
    stop_event: threading.Event
    """Set to stop the run."""
    run_control: rt.RunControl
    """Pauses and steps the run."""
    output_sink: Callable[[str], None] | None
    """Where a run's output goes."""
    start_key: str | None
    """The keyframe a run starts from."""
    overrides_path: Path | None
    """The file of named values that override the model's."""
    key_names: tuple[str, ...]
    """The keyframes of the model."""
    initial_key: str | None
    """The keyframe the model starts from."""
    args: list[Any]
    """The positional arguments of the functions."""
    kwargs: dict[str, Any]
    """The keyword arguments of the functions."""
    generator: str | None
    """The path of the generator function."""
    objective: str | None
    """The path of the objective function."""
    pins: "dict[str, NamedValue[NDArray]]"
    """Named values pinned for the next build."""
    named_values: "dict[str, NamedValue[NDArray]]"
    """The named values of the last build."""
    file_overrides: frozenset[str]
    """The names that the overrides file set."""
    requirement_results: "list[RequirementResult]"
    """The requirement results of the last run."""
    metric_results: "list[MetricResult]"
    """The metric results of the last run."""
    objective_score: float | None
    """The score of the last run."""

    def requirement_states(self) -> list[rt.RequirementState]:
        """Where each requirement stands."""
        ...

    def set_function(self, role: FunctionRole, path: str | None) -> None:
        """Changes one of the session's functions."""
        ...

    def generate_construct(
        self, use_runtime: bool, on_reload_callback: OnReloadCallback | None
    ) -> MjState:
        """Builds the model and compiles it."""
        ...


def _discard(event: ControllerEvent) -> None:
    pass


def _said(message: dict[str, Any]) -> SensAIEvent:
    """A saved chat's message, as SensAI's pane shows it."""
    content = str(message.get("content", ""))
    sent = message.get("ts")
    if message.get("role") == "user":
        return SensAIEvent(content, question=True, sent=sent)
    return SensAIEvent(
        content,
        markdown=True,
        sent=sent,
        model=str(message.get("model") or ""),
        stopped=bool(message.get("stopped")),
    )


def connection_lines(info: ConnectionInfo) -> list[str]:
    """How to reach a browser viewer, as rich markup lines for the log: where to open it, how to forward its port from another machine, and the standing warning."""
    lines = [
        f"Open [bold underline]{escape(info.url)}[/bold underline] in a browser to see the model."
    ]
    if info.tunnel_command is not None:
        lines.append(
            f"From your computer, forward the port first: [bold]{escape(info.tunnel_command)}[/bold]"
        )
    if info.warning is not None:
        lines.append(f"[yellow]{escape(info.warning)}[/yellow]")
    return lines


@dataclass(eq=False)
class ReloadedController:
    """Holds the state of a Reloaded session and turns commands into jobs, without knowing how either is displayed.

    The terminal UI sends typed commands to `submit` and receives `ControllerEvent`s through the sink. The sink is called from whichever thread produced the event (the caller of `submit`, the job thread, or the file watcher), so it must be thread safe.
    """

    session: ReloadedSession
    """What the controller reads and changes, and whose `generate_construct` it runs."""
    backend: ViewerBackend
    """The viewer a generated model is shown in."""
    watch_path: Path = field(default_factory=Path.cwd, kw_only=True)
    """The directory watched for `*.py` changes when watching is on. Defaults to the current directory."""
    sink: EventSink = field(default=_discard, kw_only=True)
    """Receives every `ControllerEvent`, from whichever thread produced it."""

    _lock: threading.RLock = field(
        default_factory=threading.RLock, init=False, repr=False
    )
    _state: RunState = field(default=RunState.IDLE, init=False, repr=False)
    _last_command: str = field(init=False, repr=False)
    _last_duration: float | None = field(default=None, init=False, repr=False)
    _last_outcome: Outcome | None = field(default=None, init=False, repr=False)
    _last_detail: str | None = field(default=None, init=False, repr=False)
    _last_score: float | None = field(default=None, init=False, repr=False)
    _prior_score: float | None = field(default=None, init=False, repr=False)
    """The most recent score before the last run's, which the log compares the next score to."""
    _last_position: tuple[float, int] = field(default=(0.0, 0), init=False, repr=False)
    _job_thread: threading.Thread | None = field(default=None, init=False, repr=False)
    _watcher: FileWatcher | None = field(default=None, init=False, repr=False)
    _sensai_thread: threading.Thread | None = field(
        default=None, init=False, repr=False
    )
    _sensai_stop: threading.Event = field(
        default_factory=threading.Event, init=False, repr=False
    )
    """Stops the answer or summary SensAI is working on. Each has an event of its own."""
    _pointed_to_sensai: bool = field(default=False, init=False, repr=False)
    _sensai_history: "list[ModelMessage]" = field(
        default_factory=list, init=False, repr=False
    )
    _sensai_chat: str | None = field(default=None, init=False, repr=False)
    """The id of the saved chat the conversation is, or None until something is said in a new one."""
    _sensai_number: int = field(default=0, init=False, repr=False)
    """The number of the saved chat's last message that the conversation has. Another one means it was spoken in elsewhere."""
    _sensai_listed: list[str] = field(default_factory=list, init=False, repr=False)
    """The ids `sensai chats` listed, in its order, which `sensai open` counts by."""
    _sensai_first: int = field(default=0, init=False, repr=False)
    """The number of the saved chat's earliest message that SensAI's pane shows, or 0 for none."""
    _sensai_last: int = field(default=0, init=False, repr=False)
    """The number of the saved chat's latest message that SensAI's pane shows. The chat going past it means it was spoken in elsewhere."""

    def __post_init__(self) -> None:
        """Sets the command an empty line repeats."""
        self._last_command = "run" if self.session.runtime else "gen"

    @property
    def has_runtime(self) -> bool:
        """Whether the session was given a runtime function, i.e. whether `run` has anything to run."""
        return bool(self.session.runtime)

    @property
    def paused(self) -> bool:
        """Whether the run in progress is being held, which is what a viewer's pause button shows."""
        return self.status().state is RunState.PAUSED

    @property
    def speed(self) -> float:
        """The playback speed, which is what a viewer's speed slider shows."""
        return self.session.playback_speed

    @property
    def position(self) -> tuple[float, int]:
        """The simulation time and step count of the run in progress, read as `run until` reads them, or where the last run ended when none is going."""
        with self._lock:
            if self._state is RunState.IDLE:
                return self._last_position
        return self.session.run_control.position

    def rerun(self) -> None:
        """Runs the last command again, which is what a viewer's Reset and Reload buttons ask for. A run in progress has to be stopped first."""
        with self._lock:
            idle = self._state is RunState.IDLE
            last_command = self._last_command
        if idle:
            self._start(last_command)
        else:
            self._refuse(
                "[dim]A run is in progress - type [bold]stop[/bold] to end it, then run it again.[/dim]"
            )

    def status(self) -> ControllerStatus:
        """A snapshot of the controller's state."""
        with self._lock:
            return ControllerStatus(
                state=self._state,
                last_command=self._last_command,
                seed=self.session.seed,
                trial_num=self.session.trial_num,
                playback_speed=self.session.playback_speed,
                watch=self.session.watch,
                record=self.session.record,
                last_duration=self._last_duration,
                last_outcome=self._last_outcome,
                last_detail=self._last_detail,
                key=self.session.start_key,
                key_names=self.session.key_names,
                initial_key=self.session.initial_key,
                arguments=(
                    *(ArgumentView.of(i, v) for i, v in enumerate(self.session.args)),
                    *(ArgumentView.of(k, v) for k, v in self.session.kwargs.items()),
                ),
                functions=self._function_views(),
                last_score=self._last_score,
                named_values=self._named_value_views(),
                overrides_path=None
                if self.session.overrides_path is None
                else str(self.session.overrides_path),
                pinnable=bool(self.session.generator),
                requirements=self._requirement_views(),
                metrics=tuple(self.session.metric_results),
            )

    def _function_path(self, role: FunctionRole) -> str | None:
        """The import path the session has for `role`, or `None` when it has none."""
        match role:
            case "generator":
                return self.session.generator
            case "runtime":
                return self.session.runtime
            case "objective":
                return self.session.objective
            case _:
                assert_never(role)

    def _function_views(self) -> tuple[FunctionView, ...]:
        # a session loaded from a saved config has no generator, and cannot be given one
        saved_config = self.session.generator is None
        return tuple(
            FunctionView(
                role,
                self._function_path(role),
                editable=not (role == "generator" and saved_config),
            )
            for role in FUNCTION_ROLES
        )

    def _requirement_views(self) -> tuple[RequirementView, ...]:
        """The last run's verdicts once it has them, and otherwise where each requirement stands, as it does during a run and after one that ended without verdicts."""
        if self._state is RunState.IDLE and self.session.requirement_results:
            return tuple(
                RequirementView.final(result)
                for result in self.session.requirement_results
            )
        return tuple(
            RequirementView.live(state) for state in self.session.requirement_states()
        )

    def _named_value_views(self) -> tuple[NamedValueView, ...]:
        named = self.session.named_values
        pins = self.session.pins
        views = [
            NamedValueView.of(pins[name], "pinned")
            if name in pins
            else NamedValueView.of(
                value, "file" if name in self.session.file_overrides else "drawn"
            )
            for name, value in named.items()
        ]
        views += [
            NamedValueView.of(pin, "pinned")
            for name, pin in pins.items()
            if name not in named
        ]
        return tuple(views)

    def help_entries(self) -> list[tuple[str, str]]:
        """Command and description pairs for the help screen."""
        entries = [
            ("ENTER", "Repeat the last command, or step a paused run"),
            (_words("gen"), "Generate only"),
        ]
        if self.session.runtime:
            entries += [
                (
                    f"{_words('run')} [X]",
                    "Generate and run the runtime, at speed X if given (1.0 is real time, 0.5 is half). Carries a paused run on",
                ),
                (
                    "run [X] until time <N>",
                    "Run, then pause when the simulation time reaches N",
                ),
                (
                    "run [X] until step <N>",
                    "Run, then pause once N steps have been taken since the run began",
                ),
                (
                    "speed <X>",
                    "Set the playback speed, even during a run: a multiple of real time, 0 to step by hand with Enter, or inf for as fast as possible",
                ),
                (_words("pause"), "Hold the run in progress where it is"),
                (
                    "step [N]",
                    "Advance a run by N steps (1 if left out), pausing it first",
                ),
            ]
        entries += [
            ("seed <N>", "Set the seed (seed none clears it)"),
            ("trial <N>", "Set the trial number"),
            (
                "key <name>",
                "Start every run from this key, by name or number (key none goes back to the one marked initial)",
            ),
            (_words("watch"), "Toggle reloading when *.py files change"),
            (
                _words("record"),
                "Toggle telemetry for mujoco-mojo dojo and video recording",
            ),
            (
                "arg <value>",
                "Add a positional argument for the generator and runtime, read as --arg reads it",
            ),
            (
                "kwarg <name>=<value>",
                "Add a keyword argument, or change the one with that name, read as --kwarg reads it",
            ),
            (
                "args",
                "Show the arguments in place of the log, to add, edit, or remove them. They apply from the next gen or run",
            ),
            (
                "function <role> <path>",
                "Give the generator, runtime, or objective another import path, as in function runtime sim.runtime. It is imported first, and nothing changes if it does not load. It applies from the next gen or run",
            ),
            (
                "function <role> none",
                "Remove the runtime or the objective, which the generator cannot do without",
            ),
            (
                "functions",
                "Show the generator, runtime, and objective in place of the log, to change or remove them",
            ),
            (
                "pin <name>=<value>",
                "Hold a named value at a value from the next gen or run, in place of its draw and of an --overrides file",
            ),
            ("pin <name>", "Hold a named value at the value it has"),
            ("unpin <name>", "Let a pinned value be drawn again"),
            (
                "overrides <path>",
                "Use another JSON file of named values in place of the draws, from the next gen or run (overrides none uses no file). Pins still come first",
            ),
            (
                "values",
                "Show the named values of the last model in place of the log, to pin or unpin them",
            ),
            (
                "requirements",
                "Show the requirements of the run in place of the log, as they stand while it goes and their verdicts once it ends, with its metrics",
            ),
            ("dojo", "Print the command that opens the Dojo for this session"),
            ("explain <cmd>", "Say what a command would do, without running it"),
            (
                "sensai <question>",
                "Ask SensAI how to use Mojo, in the SensAI pane. It answers from the docs, and a run can go on meanwhile",
            ),
            ("sensai", "Show the SensAI pane in place of the log"),
            ("sensai compact", "Summarize the conversation with SensAI so far"),
            (
                "sensai clear",
                "Start a new conversation with SensAI. The one you leave stays saved",
            ),
            (
                "sensai chats",
                "List the latest saved chats, those from the Dojo among them",
            ),
            ("sensai open <number>", "Go on with one of the listed chats"),
            (
                "sensai stop",
                "Stop SensAI while it works. The stop key does too while its pane shows",
            ),
            ("log", "Show the log in place of SensAI"),
            (_words("stop"), "Abort the run in progress"),
            (_words("help"), "Show this list"),
            ("quit", "Close Reloaded. To end a run, use stop"),
        ]
        return entries

    def describe(self, text: str) -> str:
        """Says in one very short plain sentence what submitting `text` would do right now.

        It only reads the session's state and changes nothing, so the terminal UI can call it on every keystroke.

        Returns:
            The sentence.

        """
        raw = text.strip().lower()
        status = self.status()

        question = self.sensai_question(text)
        if question is not None:
            if not question:
                return "Shows SensAI's pane."
            if question.lower() == "stop":
                return "Stops SensAI." if self.sensai_busy else "SensAI is not working."
            words = question.lower().split()
            if words in (["chats"], ["open"]):
                return "Lists the saved chats."
            if self.sensai_busy:
                return "SensAI is still on the last question."
            if question.lower() == "clear":
                return "Starts a new conversation."
            if question.lower() == "compact":
                return "Summarizes the conversation so far."
            if len(words) == 2 and words[0] == "open" and words[1].isdecimal():
                return "Opens that saved chat."
            return "Asks SensAI. It answers from the docs."
        if raw == "log":
            return "Shows the log."
        if raw == "args":
            return "Shows the arguments."
        if raw == "functions":
            return "Shows the functions."
        if raw == "values":
            return "Shows the named values."
        if raw == "requirements":
            return "Shows the requirements and metrics."

        target = self._explain_target(text)
        if target is not None:
            return (
                "Prints what Enter would do."
                if target == ""
                else "Prints what that would do."
            )

        # a command that takes no argument only matches on its own, so `gen now` is not `gen`
        command, _, arg = raw.partition(" ")
        command, arg = _canonical(command), arg.strip()

        if command and command not in _COMMAND_WORDS:
            return self._describe_unknown(raw)
        if status.state is not RunState.IDLE:
            return self._describe_while_running(command, arg, status.state)

        match (command, arg):
            case ("", ""):
                if status.last_command == "gen":
                    return "Repeats gen: generates only."
                if not self.has_runtime:
                    return "Repeats run: generates only."
                if status.playback_speed == 0:
                    return "Repeats run: steps on Enter."
                return f"Repeats run at {speed_label(status.playback_speed)}."
            case ("gen", ""):
                return "Generates the model only."
            case ("run", _):
                return self._describe_run(arg, status.playback_speed)
            case ("quit", ""):
                return "Closes Reloaded."
            case ("help", ""):
                return "Opens help."
            case ("stop", ""):
                return (
                    "Stops SensAI."
                    if self.sensai_busy
                    else "Nothing is running to stop."
                )
            case ("pause", ""):
                return "Nothing is running to pause."
            case ("step", _):
                return "Nothing is running to step."
            case ("speed", _):
                return self._describe_speed(arg, running=False)
            case ("watch", ""):
                return f"Turns auto reload {'off' if status.watch else 'on'}."
            case ("record", ""):
                return f"Turns recording {'off' if status.record else 'on'}."
            case ("dojo", ""):
                return "Prints the Dojo command."
            case ("seed", _):
                return self._describe_seed(arg)
            case ("trial", _):
                return self._describe_trial(arg)
            case ("key", _):
                return self._describe_key(self._original_argument(text))
            case ("arg", _):
                return self._describe_arg(self._original_argument(text))
            case ("kwarg", _):
                return self._describe_kwarg(self._original_argument(text))
            case ("function", _):
                return self._describe_function(self._original_argument(text))
            case ("pin", _):
                return self._describe_pin(self._original_argument(text))
            case ("unpin", _):
                return self._describe_unpin(self._original_argument(text))
            case ("overrides", _):
                return self._describe_overrides(self._original_argument(text))
            case _:
                return self._describe_unknown(raw)

    def _describe_while_running(self, command: str, arg: str, state: RunState) -> str:
        paused = state is RunState.PAUSED
        match (command, arg):
            case ("stop", ""):
                return "Aborts the current run."
            case _ if state is RunState.STOPPING:
                return "The run is stopping."
            case ("", "") if paused:
                return "Advances 1 step."
            case ("pause", ""):
                return "Already paused." if paused else "Pauses the run."
            case ("run", _):
                return self._describe_run_in_progress(arg, paused)
            case ("step", _):
                return self._describe_step(arg, paused)
            case ("speed", _):
                return self._describe_speed(arg, running=True)
            case _:
                return (
                    "Paused. Try run, step, or stop."
                    if paused
                    else "A run is in progress. Try pause or stop."
                )

    @staticmethod
    def _describe_step(arg: str, paused: bool) -> str:
        try:
            count = int(arg or 1)
        except ValueError:
            count = 0
        if count < 1:
            return "Step takes a whole number, 1 or more."
        steps = "1 step" if count == 1 else f"{count} steps"
        return f"Advances {steps}." if paused else f"Pauses, then advances {steps}."

    def _describe_run(self, arg: str, current_speed: float) -> str:
        speed_text, target_words = self._split_run(arg)
        if problem := self._run_problem(speed_text, target_words):
            return problem
        speed = current_speed if speed_text is None else float(speed_text)
        if not self.has_runtime:
            return "No runtime given, so generates only."
        target = read_run_target(target_words) if target_words else None
        if speed == 0:
            return "Generates, then steps on Enter."
        if target is not None:
            return f"Runs at {speed_label(speed)}, pauses at {target.label}."
        return f"Generates, then runs at {speed_label(speed)}."

    def _describe_run_in_progress(self, arg: str, paused: bool) -> str:
        speed_text, target_words = self._split_run(arg)
        if problem := self._run_problem(speed_text, target_words):
            return problem
        if speed_text is not None and float(speed_text) == 0:
            return self._describe_speed(speed_text, running=True)
        if paused and speed_text is None and self.session.playback_speed == 0:
            return "Speed is 0, so it steps only on Enter."
        target = read_run_target(target_words) if target_words else None
        if target is not None and target.reached(*self.session.run_control.position):
            return f"Already at or past {target.label}."

        if target is None:
            if speed_text is None:
                return "Resumes the run." if paused else "The run is already going."
            if paused:
                return f"Resumes at {speed_label(float(speed_text))}."
            return self._describe_speed(speed_text, running=True)
        if speed_text is None:
            if paused:
                return f"Resumes, pausing at {target.label}."
            return f"Pauses when the run reaches {target.label}."
        speed = speed_label(float(speed_text))
        if paused:
            return f"Resumes at {speed}, pauses at {target.label}."
        return f"Sets speed to {speed}, pauses at {target.label}."

    def _run_problem(
        self, speed_text: str | None, target_words: list[str]
    ) -> str | None:
        """Why what follows `run` is not a speed and a target, or `None` if it is."""
        if speed_text is not None and (problem := self._speed_problem(speed_text)):
            return problem
        if target_words and read_run_target(target_words) is None:
            return "Use: run until time N or step N."
        return None

    def _describe_speed(self, arg: str, running: bool) -> str:
        if arg == "":
            return "Sets the speed, e.g. speed 0.5 for half."
        if problem := self._speed_problem(arg):
            return problem
        speed = float(arg)
        scope = "this" if running else "the next"
        if speed == 0:
            return f"Steps only on Enter for {scope} run."
        return f"Sets speed to {speed_label(speed)} for {scope} run."

    @classmethod
    def _speed_problem(cls, arg: str) -> str | None:
        """Why `arg` is not a speed, or `None` if it is one."""
        try:
            speed = float(arg)
        except ValueError:
            return "Speed must be a number."
        return None if cls._is_valid_speed(speed) else "Speed must be 0 or more."

    @staticmethod
    def _describe_seed(arg: str) -> str:
        if arg == "":
            return "Sets the seed, e.g. seed 42 or seed none."
        if arg in ("none", "null"):
            return "Clears the seed."
        try:
            return f"Sets the seed to {int(arg)}."
        except ValueError:
            return "Seed must be an integer or none."

    @staticmethod
    def _describe_trial(arg: str) -> str:
        if arg == "":
            return "Sets the trial number, e.g. trial 3."
        try:
            return f"Sets the trial to {int(arg)}."
        except ValueError:
            return "Trial must be an integer."

    def _describe_key(self, arg: str) -> str:
        if arg == "":
            return "Sets the key runs start from, e.g. key tossed or key none."
        if arg.lower() in ("none", "null"):
            return "Starts runs from the initial key."
        return f"Starts runs from key {self._key_name(arg)}."

    def _describe_arg(self, text: str) -> str:
        if text == "":
            return "Adds a positional argument, e.g. arg 1.5."
        return f"Adds {_assignment(len(self.session.args), smart_parse(text))}."

    def _describe_kwarg(self, text: str) -> str:
        if text == "":
            return "Adds a keyword argument, e.g. kwarg mode='fast'."
        try:
            name, value = split_keyword(text)
        except ValueError:
            return "Use kwarg name=value."
        if name in self.session.kwargs:
            return f"Replaces {name} with {value!r} ({type_name(value)})."
        return f"Adds {_assignment(name, value)}."

    def _describe_function(self, text: str) -> str:
        if text == "":
            return "Sets a function, e.g. function runtime sim.runtime."
        word, _, path = text.partition(" ")
        role = function_role(word)
        if role is None:
            return "Use function generator, runtime, or objective, then a path."
        path = path.strip()
        if path == "":
            return f"Give the {role}'s import path, e.g. function {role} sim.{role}."
        if role == "generator" and self.session.generator is None:
            return "A saved config has no generator to change."
        if path.lower() in ("none", "null"):
            if role == "generator":
                return "The generator cannot be removed."
            if self._function_path(role) is None:
                return f"There is no {role} to remove."
            return f"Removes the {role}."
        return f"Sets the {role} to {path}."

    def _describe_pin(self, text: str) -> str:
        if text == "":
            return "Pins a named value, e.g. pin friction=0.3."
        if not self.session.generator:
            return "A saved config's values cannot be pinned."
        if "=" not in text:
            current = self._current_value(text)
            if current is None:
                return f"{text} was not drawn. Use pin {text}=value."
            return f"Pins {text} at {shown_value(current.stored_value)!r}."
        try:
            name, value = split_keyword(text)
        except ValueError:
            return "Use pin name=value."
        try:
            pin = pinned_value(name, value, self.session.named_values.get(name))
        except ValueError as e:
            return str(e)
        return f"Pins {name} to {shown_value(pin.stored_value)!r}."

    def _describe_overrides(self, text: str) -> str:
        if text == "":
            return "Sets the file of named values used in place of the draws, e.g. overrides trial_0085/named_values.json or overrides none."
        if text.lower() in ("none", "null"):
            return "Uses no overrides file."
        return f"Uses the named values in {text}."

    def _describe_unpin(self, text: str) -> str:
        if text == "":
            return "Unpins a named value, e.g. unpin friction."
        if text in self.session.pins:
            return f"Unpins {text}."
        return f"{text} is not pinned."

    @staticmethod
    def _original_argument(text: str) -> str:
        """What follows the command word in `text`, as typed. Commands are matched in lower case, but a key's name keeps its case."""
        return text.strip().partition(" ")[2].strip()

    def _key_name(self, arg: str) -> str:
        """The key `arg` names: the last model's name for that key when `arg` is the index of a key that has one, and `arg` itself otherwise."""
        names = self.session.key_names
        if arg.isdigit() and int(arg) < len(names) and names[int(arg)]:
            return names[int(arg)]
        return arg

    @classmethod
    def _describe_unknown(cls, raw: str) -> str:
        matches = [word for word in _COMMAND_WORDS if word.startswith(raw)]
        if matches:
            return f"Press Tab to complete {matches[0]}."
        if (meant := cls.did_you_mean(raw)) is not None:
            return f"Not a command. Did you mean {meant}?"
        return "Not a command. Try help."

    def start(self) -> None:
        """Routes the session's own messages to the sink and starts the file watcher if enabled."""
        self.session.output_sink = self._on_session_output
        self.session.run_control.on_hold = self._on_hold
        if self.session.watch:
            self._start_watcher()
        self._log(
            "[bold green]MuJoCo Mojo Reloaded is live.[/bold green] Type [bold cyan]help[/bold cyan] for commands."
        )
        info = self.backend.connection_info()
        if info is not None:
            for line in connection_lines(info):
                self._log(line)
            if info.warning is not None:
                # the lines above already show it, so this is only for mojo.log
                logger.warning(info.warning, extra={"file_only": True})
        self._emit_status()

    def shutdown(self) -> None:
        """Stops the watcher, SensAI, and any run in progress. Safe to call more than once."""
        self._stop_watcher()
        self._sensai_stop.set()
        with self._lock:
            thread = self._job_thread
            busy = self._state is not RunState.IDLE
        if busy:
            self.session.stop_event.set()
            if thread is not None:
                thread.join(timeout=5)
        self.session.output_sink = None
        self.session.run_control.on_hold = None

    def submit(self, text: str) -> None:
        """Handles one line typed by the user. An empty line repeats the last command."""
        raw = text.strip().lower()

        # before the run check, since neither touches a run
        question = self.sensai_question(text)
        if question is not None:
            self.ask_sensai(question)
            return
        if raw in _PANE_COMMANDS:
            self._emit(ShowPaneEvent(_PANE_COMMANDS[raw]))
            return

        target = self._explain_target(text)
        if target is not None:
            self._explain(target)
            return

        # a command that takes no argument only matches on its own, so `gen now` is not `gen`
        command, _, arg = raw.partition(" ")
        command, arg = _canonical(command), arg.strip()

        if self.status().state is not RunState.IDLE:
            self._submit_while_running(command, arg, text)
            return

        match (command, arg):
            case ("quit", ""):
                self._emit(ExitEvent())
            case ("stop", "") if self.sensai_busy:
                self.stop_sensai()
            case ("stop", ""):
                self._refuse("[dim]No run is currently in progress.[/dim]")
            case ("pause", ""):
                self.pause()
            case ("step", _):
                self.step(arg)
            case ("speed", _):
                self.set_speed(arg)
            case ("help", ""):
                self._emit(HelpEvent())
            case ("watch", ""):
                self.toggle_watch()
            case ("dojo", ""):
                self._show_dojo_hint()
            case ("record", ""):
                self.toggle_record()
            case ("seed", _) if arg:
                self.set_seed(arg)
            case ("trial", _) if arg:
                self.set_trial(arg)
            case ("key", _) if arg:
                self.set_key(self._original_argument(text))
            case ("arg", _) if arg:
                self.add_arg(self._original_argument(text))
            case ("kwarg", _) if arg:
                self.set_kwarg(self._original_argument(text))
            case ("function", _) if arg:
                self.function(self._original_argument(text))
            case ("pin", _) if arg:
                self.pin(self._original_argument(text))
            case ("unpin", _) if arg:
                self.unpin(self._original_argument(text))
            case ("overrides", _) if arg:
                self.set_overrides(self._original_argument(text))
            case ("", ""):
                with self._lock:
                    last_command = self._last_command
                self._start(last_command)
            case ("gen", ""):
                self._start("gen")
            case ("run", _):
                self.run(arg)
            case _:
                self._log_unknown(text)

    def _submit_while_running(self, command: str, arg: str, text: str) -> None:
        """What may be typed during a run: stop it, hold it, carry it on, step it, or change its speed. Enter steps a paused run. Anything else waits for it to end."""
        match (command, arg):
            case ("", "") if self.status().state is RunState.PAUSED:
                self.step("")
            case ("stop", ""):
                self._request_stop()
            case ("pause", ""):
                self.pause()
            case ("run", _):
                self.run(arg)
            case ("step", _):
                self.step(arg)
            case ("speed", _):
                self.set_speed(arg)
            case _ if command and command not in _COMMAND_WORDS:
                self._log_unknown(text)
            case _:
                self._refuse(_BUSY_HINT)

    def _log_unknown(self, text: str) -> None:
        meant = self.did_you_mean(text)
        follow = (
            "Type [bold cyan]help[/bold cyan] for the command list."
            if meant is None
            else f"Did you mean [bold]{escape(meant)}[/bold]?"
        )
        self._refuse(
            f"[bold red]Unknown command:[/bold red] '{escape(text.strip())}'. {follow}"
        )

    def on_file_change(self, count: int) -> None:
        """Reloads with the last command when watched source files change, unless a run is in progress."""
        plural = "s" if count != 1 else ""
        with self._lock:
            busy = self._state is not RunState.IDLE
            last_command = self._last_command

        if busy:
            self._log(
                f"[dim]{count} change{plural} detected, but a run is in "
                "progress - ignoring. Save again once it finishes to reload.[/dim]"
            )
            return

        self._log(
            f"[dim]{count} change{plural} detected, reloading with last command...[/dim]"
        )
        self._start_job(use_runtime=last_command != "gen")

    @staticmethod
    def _explain_target(text: str) -> str | None:
        """The command to explain if `text` asks for an explanation (`explain seed 42`), the empty string for a bare `explain`, or `None` if it is an ordinary command. A command ending in `?` is not one, since a question for SensAI ends that way."""
        stripped = text.strip()
        lowered = stripped.lower()
        if lowered == "explain":
            return ""
        if lowered.startswith("explain "):
            return stripped[len("explain ") :].strip().removesuffix("?").strip()
        return None

    @staticmethod
    def sensai_question(text: str) -> str | None:
        """The question in `sensai <question>` as it was typed, the empty string for `sensai` alone, or `None` if `text` is another command."""
        word, _, question = text.strip().partition(" ")
        return question.strip() if word.lower() == "sensai" else None

    @classmethod
    def is_command(cls, text: str) -> bool:
        """Whether `text` is one of Reloaded's commands, and not a question for SensAI. An empty line is not one.

        A command is known by its first word and whether it may take more: `seed abc` is the seed command with a bad number, and `help me` is not the help command.

        Returns:
            Whether it is a command.

        """
        if (
            cls.sensai_question(text) is not None
            or cls._explain_target(text) is not None
        ):
            return True
        command, _, arg = text.strip().lower().partition(" ")
        command = _canonical(command)
        if command not in _COMMAND_WORDS:
            return False
        return command in _TAKES_ARGUMENT or not arg.strip()

    @staticmethod
    def did_you_mean(text: str) -> str | None:
        """The line `text` was most likely meant to be when its first word is a typo of a command, with the rest as typed, as `trial 3` for `trail 3`, or `None`."""
        word, space, rest = text.strip().partition(" ")
        command = closest_command(word)
        return None if command is None else f"{command}{space}{rest}"

    @staticmethod
    def is_typo(text: str) -> bool:
        """Whether `text` starts with a typo of a command four or more letters long, which a pane that reads other lines as values sends on as a command, so it is answered with what was meant. A shorter word is too likely to be a value."""
        word = text.strip().partition(" ")[0]
        return len(word) >= 4 and closest_command(word) is not None

    @property
    def sensai_busy(self) -> bool:
        """Whether SensAI is working on an answer or a summary."""
        thread = self._sensai_thread
        return thread is not None and thread.is_alive()

    def _start_sensai(self, job: Callable[[threading.Event], None]) -> None:
        """Runs `job` on a thread of its own, handing it the event that stops it. Call it with the lock held."""
        stop = threading.Event()

        def work() -> None:
            self._emit(SensAIBusyEvent(True))
            try:
                job(stop)
                self._show_said_elsewhere()
            finally:
                self._emit(SensAIBusyEvent(False))

        self._sensai_stop = stop
        self._sensai_thread = threading.Thread(
            target=work, daemon=True, name="reloaded-sensai"
        )
        self._sensai_thread.start()

    def stop_sensai(self) -> None:
        """Stops the answer or summary SensAI is working on, which leaves the conversation as it was before."""
        with self._lock:
            busy = self.sensai_busy
            if busy:
                self._sensai_stop.set()
        if not busy:
            self._say("[dim]SensAI is not working on anything.[/dim]")

    def ask_sensai(self, question: str) -> None:
        """Shows SensAI's pane and puts `question` to SensAI on a thread of its own, with the conversation so far. One question is answered at a time, and a run can go on meanwhile.

        No question only shows the pane, `stop` stops what SensAI is working on, `compact` summarizes the conversation so far, `clear` starts a new one, `chats` lists the saved ones and `open <number>` goes on with one of those.
        """
        self._emit(ShowPaneEvent("sensai"))
        match question.lower().split():
            case []:
                return
            case ["stop"]:
                self.stop_sensai()
                return
            case ["clear"]:
                self._clear_sensai()
                return
            case ["compact"]:
                self._compact_sensai()
                return
            case ["chats"] | ["open"]:
                self._list_sensai_chats()
                return
            case ["open", number] if number.isdecimal():
                self._open_sensai_number(int(number))
                return
        with self._lock:
            busy = self.sensai_busy
            if not busy:
                self._start_sensai(lambda stop: self._sensai_job(question, stop))
        if busy:
            self._say("[dim]SensAI is still answering the last question.[/dim]")

    def sensai_chat_choices(self) -> tuple[tuple[tuple[str, str], ...], str]:
        """What SensAI's chat picker offers, as (label, id) pairs with a new chat first, and the id of the chat the conversation is. A new chat's id is empty.

        Returns:
            The choices and the chosen id.

        """
        try:
            chats = chat_store.page().chats
        except OSError:
            chats = []
        with self._lock:
            chosen = self._sensai_chat or ""
        choices: list[tuple[str, str]] = [("New chat", "")]
        for chat in chats:
            job = f"  ({Path(chat.job).name})" if chat.job else ""
            label = f"{time_ago(chat.updated):<8}  {_shortened(chat.title)}{job}"
            choices.append((label, chat.id))
        if chosen and all(chat.id != chosen for chat in chats):
            # older than the ones listed, or deleted since
            try:
                found = chat_store.get(chosen)
            except chat_store.DamagedChat:
                found = None
            label = _shortened(found.title) if found else "Current chat"
            choices.append((label, chosen))
        return tuple(choices), chosen

    def sensai_chat_title(self, chat_id: str) -> str:
        """A saved chat's whole title, or an empty one when it cannot be read."""
        try:
            chat = chat_store.get(chat_id)
        except (OSError, chat_store.DamagedChat):
            return ""
        return chat.title if chat else ""

    def rename_sensai_chat(self, chat_id: str, title: str) -> None:
        """Gives a saved chat the user's own title, which the Dojo shows too."""
        try:
            found = chat_store.rename(chat_id, title)
        except OSError as exc:
            self._say(
                f"[bold red]Could not rename that chat:[/bold red] {escape(str(exc))}"
            )
            return
        if not found:
            self._say("[dim]That chat is no longer there.[/dim]")

    def _latest_chats(self) -> chat_store.ChatPage:
        """The latest saved chats, which become the ones `sensai open` counts by."""
        page = chat_store.page(limit=_CHATS_LISTED)
        with self._lock:
            self._sensai_listed = [chat.id for chat in page.chats]
        return page

    def _list_sensai_chats(self) -> None:
        try:
            page = self._latest_chats()
        except OSError as exc:
            self._say(
                f"[bold red]Could not read the saved chats:[/bold red] {escape(str(exc))}"
            )
            return
        if not page.chats:
            self._say("[dim]No saved chats yet.[/dim]")
            return
        self._say("[bold]Saved chats[/bold]")
        for number, chat in enumerate(page.chats, 1):
            here = " [green](open)[/green]" if chat.id == self._sensai_chat else ""
            job = f" [dim]({escape(Path(chat.job).name)})[/dim]" if chat.job else ""
            self._say(
                f"  [bold]{number:>2}[/bold]  [dim]{time_ago(chat.updated):<8}[/dim]  {escape(chat.title)}{job}{here}"
            )
        older = " Older ones are in the Dojo's history." if page.older else ""
        self._say(
            f"[dim]Type [bold]sensai open <number>[/bold] to go on with one.{older}[/dim]"
        )

    def _open_sensai_number(self, number: int) -> None:
        """Opens the chat of that number in what `sensai chats` listed."""
        try:
            if not self._sensai_listed:
                self._latest_chats()
        except OSError:
            self._say("[bold red]Could not read the saved chats.[/bold red]")
            return
        if not 1 <= number <= len(self._sensai_listed):
            self._say(
                f"[dim]There is no chat {number}. [bold]sensai chats[/bold] lists them.[/dim]"
            )
            return
        self.open_sensai_chat(self._sensai_listed[number - 1])

    def open_sensai_chat(self, chat_id: str) -> None:
        """Shows the latest of a saved chat in SensAI's pane and goes on from it."""
        if self.sensai_busy:
            self._say(
                "[dim]SensAI is still answering. Open a chat once the answer is in.[/dim]"
            )
            return
        try:
            chat = chat_store.get(chat_id)
        except (OSError, chat_store.DamagedChat):
            self._say("[bold red]That chat's file could not be read.[/bold red]")
            return
        if chat is None:
            self._say("[dim]That chat was deleted.[/dim]")
            return
        with self._lock:
            # no number is 0, so the next question reads the conversation
            self._sensai_chat, self._sensai_number = chat_id, 0
            self._sensai_history.clear()
            self._sensai_first = chat.messages[0]["number"] if chat.messages else 0
            self._sensai_last = chat.messages[-1]["number"] if chat.messages else 0
        self._emit(SensAIClearedEvent())
        for message in chat.messages:
            self._emit(_said(message))
        self._show_saved_context(chat)

    def _show_saved_context(self, chat: chat_store.Chat) -> None:
        usage = chat.context_usage or {}
        fraction = usage.get("fraction")
        self._emit(SensAIContextEvent(fraction, bool(usage.get("estimated"))))

    def refresh_sensai_chat(self) -> None:
        """Takes into SensAI's pane what was said elsewhere in the open chat, such as in the Dojo. While SensAI works this is left to the end of its work."""
        if not self.sensai_busy:
            self._show_said_elsewhere()

    def _show_said_elsewhere(self) -> None:
        """Reads the open chat from the earliest message shown, as the Dojo does, and has the pane show that once the chat has gone past what it shows."""
        with self._lock:
            chat_id, first, last = (
                self._sensai_chat,
                self._sensai_first,
                self._sensai_last,
            )
        if chat_id is None or not first:
            return
        try:
            chat = chat_store.get(chat_id, since=first)
        except (OSError, chat_store.DamagedChat):
            return
        if chat is None or not chat.messages or chat.messages[-1]["number"] == last:
            return
        with self._lock:
            # another chat, or earlier messages, may have come meanwhile
            if self._sensai_chat != chat_id or self._sensai_first != first:
                return
            self._sensai_last = chat.messages[-1]["number"]
        self._emit(SensAIReadEvent(tuple(_said(m) for m in chat.messages)))
        self._show_saved_context(chat)

    def older_sensai_messages(self) -> "list[SensAIEvent]":
        """The page of the open chat's messages before the earliest one shown, for the pane to put above them.

        Returns:
            The messages, oldest first, and none when there are no more.

        """
        with self._lock:
            chat_id, before = self._sensai_chat, self._sensai_first
        if chat_id is None or before <= 1:
            return []
        try:
            chat = chat_store.get(chat_id, before=before)
        except (OSError, chat_store.DamagedChat):
            return []
        messages = chat.messages if chat else []
        with self._lock:
            # another chat may have been opened meanwhile
            if self._sensai_chat != chat_id or self._sensai_first != before:
                return []
            if messages:
                self._sensai_first = messages[0]["number"]
        return [_said(message) for message in messages]

    def _sensai_catch_up(self) -> "list[ModelMessage]":
        """The conversation to go on from, read from the saved chat again when it was spoken in elsewhere, such as in the Dojo.

        Returns:
            The conversation.

        Raises:
            DamagedChat: the saved chat cannot be read.

        """
        from . import sensai

        with self._lock:
            chat_id, number = self._sensai_chat, self._sensai_number
            history = list(self._sensai_history)
        chat = chat_store.get(chat_id) if chat_id else None
        if chat and chat.messages and chat.messages[-1]["number"] != number:
            history = sensai.history_of(chat)
            with self._lock:
                self._sensai_history = list(history)
                self._sensai_number = chat.messages[-1]["number"]
        return history

    def _sensai_save(self, question: str, asked: int, reply: dict[str, Any]) -> None:
        """Adds a question and its reply to the saved chat, starting one for a new conversation. One that cannot be saved still goes on."""
        with self._lock:
            chat_id = self._sensai_chat = self._sensai_chat or uuid4().hex
        title = chat_store.title_of(question)
        try:
            asked_number = chat_store.append(
                chat_id,
                {"role": "user", "content": question, "ts": asked},
                title=title,
            )
            number = chat_store.append(
                chat_id,
                {"role": "assistant", "ts": chat_store.now_ms(), **reply},
                title=title,
            )
        except (OSError, chat_store.DamagedChat):
            logger.warning(
                "SensAI could not save a chat", exc_info=True, extra={"file_only": True}
            )
            self._say(
                "[dim]This could not be saved, so it is only kept until Reloaded closes.[/dim]"
            )
            return
        with self._lock:
            self._sensai_number = number or 0
            # left behind when something came between, so that the chat is read again
            if asked_number == self._sensai_last + 1:
                self._sensai_first = self._sensai_first or asked_number
                self._sensai_last = number or 0

    def _clear_sensai(self) -> None:
        with self._lock:
            busy = self.sensai_busy
            if not busy:
                self._sensai_history.clear()
                self._sensai_chat, self._sensai_number = None, 0
                self._sensai_first = self._sensai_last = 0
        if busy:
            self._say(
                "[dim]SensAI is still answering. Start over once the answer is in.[/dim]"
            )
        else:
            self._emit(SensAIClearedEvent())
            self._emit(SensAIContextEvent(None))

    def _compact_sensai(self) -> None:
        with self._lock:
            busy = self.sensai_busy
            empty = not self._sensai_history and self._sensai_chat is None
            if not busy and not empty:
                self._start_sensai(self._compact_job)
        if busy:
            self._say("[dim]SensAI is still answering the last question.[/dim]")
        elif empty:
            self._say("[dim]Nothing to summarize yet.[/dim]")

    def _compact_job(self, stop: threading.Event) -> None:
        self._say("[dim]Summarizing the conversation...[/dim]")
        try:
            from . import sensai
        except ImportError:
            self._say(_SENSAI_MISSING)
            return
        try:
            history = self._sensai_catch_up()
            compacted = sensai.compact(history, stop=stop)
        except sensai.Stopped:
            self._say("[dim]Stopped summarizing. The conversation is as it was.[/dim]")
            return
        except sensai.NoAnswer as exc:
            self._say(f"[bold red]SensAI:[/bold red] {escape(str(exc))}")
            return
        except chat_store.DamagedChat:
            self._say(_DAMAGED_CHAT)
            return
        except Exception as exc:
            # a thread that dies prints its traceback over the terminal UI
            logger.exception(exc)
            self._say(f"[bold red]SensAI failed:[/bold red] {escape(str(exc))}")
            return
        if len(compacted.history) >= len(history):
            self._say(
                "[dim]Nothing to summarize yet: the conversation is only its first and latest questions.[/dim]"
            )
            return
        with self._lock:
            self._sensai_history = compacted.history
        self._sensai_keep(compacted.history, compacted.context)
        self._say(
            "[dim]Summarized the conversation so far. SensAI goes on from the summary.[/dim]"
        )
        context = compacted.context
        self._emit(SensAIContextEvent(context.fraction, not context.known_window))

    def _sensai_keep(
        self, history: "list[ModelMessage]", context: "ContextGauge"
    ) -> None:
        """Saves what the saved chat is continued from, for the Dojo as much as for here."""
        # needs the `sensai` extra, which a conversation to keep means is there
        from mujoco_mojo.utils.sensai.history import keep

        if self._sensai_chat is None:
            return
        try:
            keep(self._sensai_chat, history, context)
        except (OSError, chat_store.DamagedChat):
            logger.warning(
                "SensAI could not save a chat", exc_info=True, extra={"file_only": True}
            )

    def _sensai_job(self, question: str, stop: threading.Event) -> None:
        asked = chat_store.now_ms()
        # so the question goes under what was said before it
        self._show_said_elsewhere()
        self._emit(SensAIEvent(question, question=True, sent=asked))
        self._say("[dim]Asking SensAI...[/dim]")
        try:
            # pydantic-ai is the optional `sensai` extra, and importing it here keeps it out of Reloaded's start
            from . import sensai
        except ImportError:
            self._say(_SENSAI_MISSING)
            return
        answer = None
        failure = "[bold red]SensAI failed.[/bold red]"
        written = ""
        # what the saved chat gets in place of an answer, or None to save nothing
        reply: dict[str, Any] | None = None
        try:
            answer = sensai.ask(
                question,
                self._sensai_catch_up(),
                on_text=lambda text: self._emit(SensAIStreamEvent(text)),
                on_progress=lambda label: self._emit(SensAIProgressEvent(label)),
                stop=stop,
            )
        except sensai.Stopped as exc:
            written, failure = exc.written, "[dim]Stopped.[/dim]"
            reply = {
                "content": written or "Stopped before there was an answer.",
                "stopped": True,
            }
        except sensai.NotReady as exc:
            failure = f"[bold red]SensAI:[/bold red] {escape(str(exc))}"
        except sensai.NoAnswer as exc:
            failure = f"[bold red]SensAI:[/bold red] {escape(str(exc))}"
            reply = {"content": str(exc), "error": True}
        except chat_store.DamagedChat:
            failure = _DAMAGED_CHAT
        except Exception as exc:
            # a thread that dies prints its traceback over the terminal UI
            logger.exception(exc)
            failure = f"[bold red]SensAI failed:[/bold red] {escape(str(exc))}"
            reply = {"content": f"SensAI failed: {exc}", "error": True}
        # what was shown as it came gives way to the answer, or to why there is none
        self._emit(SensAIStreamEvent(None))
        if answer is None:
            if reply is not None:
                self._sensai_save(question, asked, reply)
            if written:
                # part of an answer that was being read stays after it is stopped
                self._emit(
                    SensAIEvent(written, markdown=True, sent=chat_store.now_ms())
                )
            self._say(failure)
            return
        with self._lock:
            self._sensai_history = answer.history
        reply = {"content": answer.text}
        if answer.model:
            reply["model"] = answer.model
        self._sensai_save(question, asked, reply)
        self._sensai_keep(answer.history, answer.context)
        if answer.compacted:
            self._say(
                "[dim]The conversation had grown long, so SensAI summarized its earlier part.[/dim]"
            )
        self._emit(
            SensAIEvent(
                answer.text,
                markdown=True,
                sent=chat_store.now_ms(),
                model=answer.model or "",
            )
        )
        context = answer.context
        self._emit(SensAIContextEvent(context.fraction, not context.known_window))

    def _say(self, message: str) -> None:
        """A line of rich markup for SensAI's pane."""
        self._emit(SensAIEvent(message))

    def _explain(self, target: str) -> None:
        label = escape(target) if target else "Enter"
        self._log(f"[bold]{label}[/bold]: {escape(self.describe(target))}")
        # once a session: by the second explain the user knows
        if not self._pointed_to_sensai:
            self._pointed_to_sensai = True
            self._log(_EXPLAIN_IS_NOT_AI)

    def run(self, arg: str = "") -> None:
        """Generates and runs the runtime, or carries a paused run on.

        `arg` is an optional speed followed by an optional target, as in `0.5`, `until time 3`, or `0.5 until step 500`. The speed is set first, so `run 0.5` is a run at half speed, and the run pauses itself when it reaches the target. For a run that is already going it only changes the speed or sets the target.
        """
        speed_text, target_words = self._split_run(arg)
        speed: float | None = None
        if speed_text is not None:
            speed = self._parse_speed(speed_text)
            if speed is None:
                return
        target: rt.RunTarget | None = None
        if target_words:
            target = read_run_target(target_words)
            if target is None:
                self._refuse(_INVALID_TARGET)
                return

        state = self.status().state
        if state is RunState.STOPPING:
            self._refuse(self._cannot(state, "run"))
            return
        if target is not None and state is not RunState.IDLE:
            if target.reached(*self.session.run_control.position):
                time_now, steps_now = self.session.run_control.position
                self._refuse(
                    f"[bold red]Already at or past {target.label}[/bold red] "
                    f"- the run is at time {time_now:g}, step {steps_now}."
                )
                return
        if speed is not None:
            self._apply_speed(speed)
        if target is not None:
            self._log(f"[dim]Will pause at {target.label}.[/dim]")

        match state:
            case RunState.IDLE:
                self._start("run", target)
            case RunState.PAUSED:
                if self.session.playback_speed == 0:
                    self._log(f"[dim]{_MANUAL_HELP}[/dim]")
                else:
                    self.session.run_control.run_until(target)
                    self.resume()
            case RunState.RUNNING:
                self.session.run_control.run_until(target)
                if speed is None and target is None:
                    self._refuse("[dim]The run is already going.[/dim]")
            case RunState.STOPPING:
                pass

    @staticmethod
    def _split_run(arg: str) -> tuple[str | None, list[str]]:
        """The speed written in `run`'s argument, if any, and the words of the target after it."""
        words = arg.split()
        if words and words[0] != "until":
            return words[0], words[1:]
        return None, words

    def _start(self, command: str, target: rt.RunTarget | None = None) -> None:
        """Starts a generation, and the runtime too unless `command` is `gen`, and remembers `command` for the next ENTER. A run pauses itself at `target` if there is one."""
        with self._lock:
            self._last_command = command
        if command != "gen" and not self.session.runtime:
            self._log(
                "[dim]No runtime was given, so there is nothing to run. Generating only.[/dim]"
            )
        self._log("[dim]Processing...[/dim]")
        if (
            command != "gen"
            and self.session.runtime
            and self.session.playback_speed == 0
        ):
            self._log(f"[dim]{_MANUAL_HELP}[/dim]")
        self._start_job(use_runtime=command != "gen", target=target)

    def set_seed(self, arg: str) -> None:
        """Sets the seed from text. An empty string, `none`, or `null` clears it. Refused while a run is in progress."""
        if not self._idle_or_hint():
            return
        arg = arg.strip().lower()
        if arg in ("", "none", "null"):
            self.session.seed = None
            self._log("[dim]Seed cleared.[/dim]")
        else:
            try:
                self.session.seed = int(arg)
            except ValueError:
                self._refuse(
                    "[bold red]Invalid seed.[/bold red] Use: seed <integer> or seed none"
                )
                return
            self._log(f"[dim]Seed set to {self.session.seed}.[/dim]")
        self._emit_status()

    def set_key(self, arg: str) -> None:
        """Sets the key every run starts from, by name or by index (which becomes the last model's name for that key when it has one). An empty string, `none`, or `null` goes back to the model's initial key. Refused while a run is in progress."""
        if not self._idle_or_hint():
            return
        arg = arg.strip()
        if arg.lower() in ("", "none", "null"):
            self.session.start_key = None
            self._log("[dim]Runs start from the initial key again.[/dim]")
            self._emit_status()
            return

        key = self._key_name(arg)
        self.session.start_key = key
        self._log(f"[dim]Runs start from key [bold]{escape(key)}[/bold].[/dim]")
        names = self.session.key_names
        known = key in names or (key.isdigit() and int(key) < len(names))
        if not known:
            listed = ", ".join(n or str(i) for i, n in enumerate(names)) or "none"
            self._refuse(
                f"[bold yellow]The last model built has no key {escape(key)}.[/bold yellow] Its keys: {escape(listed)}. "
                "The next run fails unless the generator adds it."
            )
        self._emit_status()

    def set_trial(self, arg: str) -> None:
        """Sets the trial number from text. Refused while a run is in progress."""
        if not self._idle_or_hint():
            return
        try:
            self.session.trial_num = int(arg.strip())
        except ValueError:
            self._refuse(
                "[bold red]Invalid trial number.[/bold red] Use: trial <integer>"
            )
            return
        self._log(f"[dim]Trial number set to {self.session.trial_num}.[/dim]")
        self._emit_status()

    def add_arg(self, text: str) -> None:
        """Adds a positional argument after the others, read from `text` as `--arg` reads it. Refused while a run is in progress."""
        if not self._idle_or_hint():
            return
        value = smart_parse(text.strip())
        with self._lock:
            index = len(self.session.args)
            self.session.args = [*self.session.args, value]
        self._log(f"[dim]Added {escape(_assignment(index, value))}.[/dim]")
        self._emit_status()

    def set_kwarg(self, text: str) -> None:
        """Adds the keyword argument `text` writes as `name=value`, read as `--kwarg` reads it, or gives the one with that name the new value. Refused while a run is in progress."""
        if not self._idle_or_hint():
            return
        try:
            name, value = split_keyword(text)
        except ValueError:
            self._refuse(
                "[bold red]Invalid keyword argument.[/bold red] Use: kwarg <name>=<value>"
            )
            return
        with self._lock:
            replaced = name in self.session.kwargs
            self.session.kwargs = {**self.session.kwargs, name: value}
        verb = "Changed" if replaced else "Added"
        self._log(f"[dim]{verb} {escape(_assignment(name, value))}.[/dim]")
        self._emit_status()

    def edit_argument(self, key: ArgumentKey, text: str) -> None:
        """Gives the argument `key` the value `text` reads as, keeping its place. Refused while a run is in progress."""
        if not self._idle_or_hint() or not self._has_argument(key):
            return
        value = smart_parse(text.strip())
        with self._lock:
            if isinstance(key, int):
                args = list(self.session.args)
                args[key] = value
                self.session.args = args
            else:
                self.session.kwargs = {**self.session.kwargs, key: value}
        self._log(f"[dim]Changed {escape(_assignment(key, value))}.[/dim]")
        self._emit_status()

    def remove_argument(self, key: ArgumentKey) -> None:
        """Removes the argument `key`. The positional ones after a removed one move up a place. Refused while a run is in progress."""
        if not self._idle_or_hint() or not self._has_argument(key):
            return
        with self._lock:
            if isinstance(key, int):
                args = list(self.session.args)
                value = args.pop(key)
                self.session.args = args
            else:
                kwargs = dict(self.session.kwargs)
                value = kwargs.pop(key)
                self.session.kwargs = kwargs
        self._log(
            f"[dim]Removed {escape(argument_label(key))}, which was {escape(repr(value))}.[/dim]"
        )
        self._emit_status()

    def _has_argument(self, key: ArgumentKey) -> bool:
        """Whether `key` names an argument, saying so in the log when it does not."""
        if isinstance(key, int):
            found = 0 <= key < len(self.session.args)
        else:
            found = key in self.session.kwargs
        if not found:
            # a click on a row drawn before the last change can name one that is gone
            self._refuse(
                f"[bold red]There is no argument {escape(argument_label(key))}.[/bold red]"
            )
        return found

    def function(self, text: str) -> None:
        """Gives a function another import path, as `text` writes it: the generator, runtime, or objective, then the path or `none`, as in `runtime sim.runtime`. Refused during a run."""
        word, _, path = text.strip().partition(" ")
        role = function_role(word)
        if role is None:
            self._refuse(
                "[bold red]Invalid function.[/bold red] Use: function <generator|runtime|objective> <import path>, "
                "or none to remove the runtime or the objective"
            )
            return
        self.set_function(role, path)

    def set_function(self, role: FunctionRole, text: str) -> None:
        """Gives `role` the function at the import path `text` from the next gen or run on, or removes the runtime or the objective when `text` is empty, `none`, or `null`. The path is imported first, so one that does not load changes nothing. Refused while a run is in progress."""
        if not self._idle_or_hint():
            return
        path = text.strip()
        removing = path.lower() in ("", "none", "null")
        before = self._function_path(role)
        if removing and before is None and role != "generator":
            self._refuse(f"[bold red]There is no {role} to remove.[/bold red]")
            return
        try:
            self.session.set_function(role, None if removing else path)
        except ValueError as e:
            self._refuse(
                f"[bold red]The {role} was not changed.[/bold red] {escape(str(e))}"
            )
            return
        if removing:
            self._log(f"[dim]Removed the {role}.[/dim]")
            if role == "runtime":
                # Enter would otherwise repeat a run that has nothing to run
                with self._lock:
                    self._last_command = "gen"
        else:
            follow = (
                " Type [bold]run[/bold] to try it."
                if role == "runtime" and before is None
                else ""
            )
            self._log(f"[dim]The {role} is now {escape(path)}.{follow}[/dim]")
        self._emit_status()

    def remove_function(self, role: FunctionRole) -> None:
        """Removes the runtime or the objective, which a row's remove button in the functions pane asks for. Refused during a run."""
        self.set_function(role, "none")

    def pin(self, text: str) -> None:
        """Holds the named value `text` writes as `name=value` at that value from the next gen or run on, in place of its draw and of the overrides file, or a `name` alone at the value it has. Refused during a run, and for a model loaded from a saved config."""
        if not self._can_pin():
            return
        if "=" not in text:
            self._pin_current(text.strip())
            return
        try:
            name, value = split_keyword(text)
        except ValueError:
            self._refuse("[bold red]Invalid pin.[/bold red] Use: pin <name>=<value>")
            return
        self._pin(name, value)

    def toggle_pin(self, name: str) -> None:
        """Pins the named value `name` at the value it has, or unpins it when it is pinned, which its pin button in the values pane asks for."""
        if name in self.session.pins:
            self.unpin(name)
        elif self._can_pin():
            self._pin_current(name)

    def _current_value(self, name: str) -> "NamedValue[NDArray] | None":
        """What `name` holds now: its pin, which may be newer than the last model, or else the last model's value."""
        return self.session.pins.get(name) or self.session.named_values.get(name)

    def _pin_current(self, name: str) -> None:
        current = self._current_value(name)
        if current is None:
            self._refuse(
                f"[bold red]Not pinned.[/bold red] The last model did not draw {escape(name)}, so give it a value: pin {escape(name)}=<value>"
            )
            return
        self._pin(name, shown_value(current.stored_value))

    def edit_named_value(self, name: str, text: str) -> None:
        """Pins the named value `name` to what `text` reads as, which editing a value in the values pane asks for."""
        if self._can_pin():
            self._pin(name, smart_parse(text.strip()))

    def _pin(self, name: str, value: Any) -> None:
        try:
            pin = pinned_value(name, value, self.session.named_values.get(name))
        except ValueError as e:
            self._refuse(f"[bold red]Not pinned.[/bold red] {escape(str(e))}")
            return
        with self._lock:
            self.session.pins = {**self.session.pins, name: pin}
        shown = repr(shown_value(pin.stored_value))
        self._log(f"[dim]Pinned {escape(name)} to {escape(shown)}.[/dim]")
        if name not in self.session.named_values:
            self._refuse(
                f"[bold yellow]The last model did not draw {escape(name)}.[/bold yellow] "
                "The pin applies once the generator draws it."
            )
        self._emit_status()

    def set_overrides(self, text: str) -> None:
        """Sets the JSON file of named values that is used in place of the draws from the next gen or run on, after reading it to be sure it holds named values. An empty string, `none`, or `null` uses no file. Refused during a run."""
        if not self._idle_or_hint():
            return
        text = text.strip()
        if text.lower() in ("", "none", "null"):
            self.session.overrides_path = None
            self._log("[dim]No overrides file is used.[/dim]")
            self._emit_status()
            return
        path = Path(text).expanduser().resolve()
        try:
            count = len(overrides_in(path))
        except (OSError, ValueError) as e:
            self._refuse(
                f"[bold red]Not used.[/bold red] {escape(str(path))} could not be read as named values: {escape(str(e))}"
            )
            return
        self.session.overrides_path = path
        self._log(
            f"[dim]Overrides come from [bold]{escape(str(path))}[/bold], which holds {count} values. Pins still come first.[/dim]"
        )
        self._emit_status()

    def unpin(self, name: str) -> None:
        """Lets the pinned value `name` be drawn again, or set by the overrides file, from the next gen or run on. Refused during a run."""
        if not self._idle_or_hint():
            return
        name = name.strip()
        if name not in self.session.pins:
            self._refuse(f"[bold red]{escape(name)} is not pinned.[/bold red]")
            return
        with self._lock:
            self.session.pins = {
                k: v for k, v in self.session.pins.items() if k != name
            }
        self._log(f"[dim]Unpinned {escape(name)}.[/dim]")
        self._emit_status()

    def _can_pin(self) -> bool:
        """Whether a value may be pinned now, saying why not in the log when it may not."""
        if not self._idle_or_hint():
            return False
        if not self.session.generator:
            self._refuse(
                "[bold red]A model loaded from a saved config keeps its values.[/bold red] Pins apply to a generator's draws."
            )
            return False
        return True

    def set_speed(self, arg: str) -> None:
        """Sets the playback speed, without starting a run. 1.0 is real time and 0 runs as fast as possible. A run in progress picks the new speed up at its next step."""
        speed = self._parse_speed(arg)
        if speed is not None:
            self._apply_speed(speed)

    def _parse_speed(self, arg: str) -> float | None:
        """The speed `arg` writes, or `None` after saying why it is not one."""
        try:
            speed = float(arg.strip())
        except ValueError:
            self._log_invalid_speed()
            return None
        if not self._is_valid_speed(speed):
            self._log_invalid_speed()
            return None
        return speed

    def pause(self) -> None:
        """Holds a run in progress at its next step."""
        with self._lock:
            state = self._state
            if state is RunState.RUNNING:
                self._state = RunState.PAUSED
                self.session.run_control.pause()
        if state is RunState.RUNNING:
            self._log(f"[dim]Paused. {_HOLD_HELP}[/dim]")
            self._emit_status()
        else:
            self._refuse(self._cannot(state, "pause"))

    def resume(self) -> None:
        """Lets a paused run carry on."""
        with self._lock:
            state = self._state
            if state is RunState.PAUSED:
                self._state = RunState.RUNNING
                self.session.run_control.resume()
        if state is RunState.PAUSED:
            self._log("[dim]Resumed.[/dim]")
            self._emit_status()
        elif state is RunState.RUNNING:
            self._refuse("[dim]The run is not paused.[/dim]")
        else:
            self._refuse(self._cannot(state, "resume"))

    def toggle_pause(self) -> None:
        """Pauses a run that is going and resumes one that is paused, which is what a single pause key does."""
        if self.status().state is RunState.PAUSED:
            self.resume()
        else:
            self.pause()

    def step(self, arg: str = "") -> None:
        """Advances a run in progress by `arg` steps, or by one if it is empty, and leaves it paused. A run that is going is paused first."""
        try:
            count = int(arg.strip() or 1)
        except ValueError:
            count = 0
        if count < 1:
            self._refuse(
                "[bold red]Invalid step count.[/bold red] Use: step or step <whole number>"
            )
            return
        with self._lock:
            state = self._state
            if state in (RunState.RUNNING, RunState.PAUSED):
                self._state = RunState.PAUSED
                self.session.run_control.step(count)
        if state in (RunState.RUNNING, RunState.PAUSED):
            self._log(f"[dim]Stepping {count} step{'s' if count != 1 else ''}.[/dim]")
            if state is RunState.RUNNING:
                self._emit_status()
        else:
            self._refuse(self._cannot(state, "step"))

    @staticmethod
    def _cannot(state: RunState, action: str) -> str:
        """Why `action` did nothing in `state`."""
        if state is RunState.STOPPING:
            return "[dim]The run is stopping.[/dim]"
        if state is RunState.PAUSED:
            return "[dim]Already paused.[/dim]"
        if action == "resume":
            return "[dim]Nothing is paused.[/dim]"
        return f"[dim]Nothing is running to {action}.[/dim]"

    def toggle_record(self) -> None:
        """Turns telemetry recording on or off. Refused while a run is in progress."""
        if not self._idle_or_hint():
            return
        self.session.record = not self.session.record
        if self.session.record:
            self._log(
                "[dim]Telemetry recording enabled - "
                "the next reload will be visible in `mujoco-mojo dojo`.[/dim]"
            )
        else:
            self._log("[dim]Telemetry recording disabled[/dim]")
        self._emit_status()

    def toggle_watch(self) -> None:
        """Turns reloading on file changes on or off. Refused while a run is in progress."""
        if not self._idle_or_hint():
            return
        self.session.watch = not self.session.watch
        if self.session.watch:
            self._start_watcher()
            self._log("[dim]Auto-watch enabled[/dim]")
        else:
            self._stop_watcher()
            self._log("[dim]Auto-watch disabled[/dim]")
        self._emit_status()

    def _idle_or_hint(self) -> bool:
        """Whether a setting may change now. If a run is in progress, says so in the log and returns `False`."""
        if self.status().state is RunState.IDLE:
            return True
        self._refuse(_BUSY_HINT)
        return False

    @staticmethod
    def _is_valid_speed(speed: float) -> bool:
        return speed >= 0

    def _log_invalid_speed(self) -> None:
        self._refuse(
            "[bold red]Invalid speed.[/bold red] Use a number above 0 "
            "(1.0 is real time), 0 to step by hand with Enter, or inf to run as fast as possible."
        )

    def _apply_speed(self, speed: float) -> None:
        self.session.playback_speed = speed
        if self.status().state is not RunState.IDLE:
            self.session.run_control.set_speed(speed)
        if speed == 0:
            message = (
                "Playback speed set to 0: the run steps only when you press Enter."
            )
        elif math.isinf(speed):
            message = "Playback speed set to inf: as fast as possible."
        else:
            message = f"Playback speed set to {speed:g}x"
        self._log(f"[dim]{message}[/dim]")
        self._emit_status()

    def _show_dojo_hint(self) -> None:
        hint = (
            "\n[dim]Note: telemetry recording is currently off, so the "
            "Dojo won't have trial data until you enable [bold]record[/bold].[/dim]"
            if not self.session.record
            else ""
        )
        self._log(
            "[dim]Run this in another terminal to monitor this session:[/dim]\n"
            f'[bold cyan]mujoco-mojo dojo "{escape(str(self.session.workdir))}"[/bold cyan]'
            f"{hint}"
        )

    def _start_watcher(self) -> None:
        if self._watcher is None:
            self._watcher = FileWatcher(
                self.watch_path,
                self.on_file_change,
                on_stopped=self._on_watcher_stopped,
            )
        self._watcher.start()

    def _on_watcher_stopped(self, reason: str) -> None:
        """The watcher gave up, which is called from its thread. Watching is switched off, so the status bar does not claim files are still being watched."""
        with self._lock:
            self._watcher = None
            self.session.watch = False
        self._log(
            f"[bold red]File watching stopped:[/bold red] {escape(reason)} "
            "Type [bold]watch[/bold] to try again."
        )
        self._emit_status()

    def _stop_watcher(self) -> None:
        if self._watcher is not None:
            self._watcher.stop()
            self._watcher = None

    def _request_stop(self) -> None:
        with self._lock:
            if self._state is RunState.IDLE:
                return
            self._state = RunState.STOPPING
        self.session.stop_event.set()
        self._log("[bold yellow]Stopping the current run...[/bold yellow]")
        self._emit_status()

    def _start_job(self, use_runtime: bool, target: rt.RunTarget | None = None) -> None:
        """Runs a generation, and optionally the runtime, on a background thread, pausing the run at `target` if there is one. Does nothing if one is already running."""
        with self._lock:
            if self._state is not RunState.IDLE:
                return
            self.session.stop_event.clear()
            self.session.run_control.reset(self.session.playback_speed)
            self.session.run_control.run_until(target)
            self._state = RunState.RUNNING
            thread = threading.Thread(
                target=self._job,
                args=(use_runtime,),
                daemon=True,
                name="reloaded-job",
            )
            self._job_thread = thread
        self._emit_status()
        thread.start()

    def _job(self, use_runtime: bool) -> None:
        start = time.time()
        outcome = Outcome.FAILED
        detail: str | None = None
        try:
            new_state = self.session.generate_construct(
                use_runtime=use_runtime, on_reload_callback=self.backend.on_reload
            )
            self.backend.on_reload(new_state)
            outcome = Outcome.SUCCESS
            message = f"[dim white]Model Reloaded in [bold]{time.time() - start:.2f}s[/bold].[/dim white]"
        except rt.RequirementSatisfied as e:
            outcome = Outcome.SATISFIED
            detail = str(e)
            message = f"[bold green]Run ended early, requirement satisfied: {escape(str(e))}[/bold green]"
        except rt.RequirementTerminated as e:
            outcome = Outcome.TERMINATED
            detail = str(e)
            message = f"[bold yellow]Run terminated by requirement: {escape(str(e))}[/bold yellow]"
        except rt.SimulationStopped:
            outcome = Outcome.STOPPED
            message = "[bold yellow]Run stopped by user.[/bold yellow]"
        except Exception as e:
            logger.exception(e)
            detail = str(e) or type(e).__name__
            message = (
                f"[bold red]Reload Failed:[/bold red]\n[white]{escape(str(e))}[/white]"
            )
        finally:
            self.session.stop_event.clear()
            # read before the reset, which puts the position back to the start
            position = self.session.run_control.position
            self.session.run_control.reset()
            results = list(self.session.requirement_results)
            metrics = list(self.session.metric_results)
            failed = [result.name for result in results if not result.passed]
            # a run that went to its end is judged by its requirements, as the runner judges a trial
            if failed and outcome in (Outcome.SUCCESS, Outcome.SATISFIED):
                outcome = Outcome.UNMET
                detail = f"{', '.join(failed)} failed"
            score = self.session.objective_score
            with self._lock:
                self._state = RunState.IDLE
                self._last_position = position
                self._last_duration = time.time() - start
                self._last_outcome = outcome
                self._last_detail = detail
                if self._last_score is not None:
                    self._prior_score = self._last_score
                prior = self._prior_score
                self._last_score = score

        self._log(message)
        # a stop or an error cut the run short, so its requirements and metrics say nothing about it
        if outcome not in (Outcome.STOPPED, Outcome.FAILED):
            for line in (*requirement_lines(results), *metric_lines(metrics)):
                self._log(line)
        if score is not None:
            self._log(score_line(score, prior))
        self._emit_status()

    def _on_hold(self, reason: str | None) -> None:
        """The run is about to be held, which is called from the job thread. A hold the user asked for, or manual stepping, has no reason, and one that came from reaching a target has the target's."""
        with self._lock:
            changed = self._state is RunState.RUNNING
            if changed:
                self._state = RunState.PAUSED
        if reason is not None:
            self._log(
                f"[bold yellow]Paused:[/bold yellow] {escape(reason)}. {_HOLD_HELP}"
            )
        if changed or reason is not None:
            self._emit_status()

    def _on_session_output(self, message: str) -> None:
        self._log(message)

    def _log(self, message: str, markup: bool = True) -> None:
        self._emit(LogEvent(message=message, markup=markup))

    def _refuse(self, message: str) -> None:
        """A line for the log that says a command was not understood or not carried out as asked."""
        self._emit(LogEvent(message=message, problem=True))

    def _emit_status(self) -> None:
        self._emit(StatusEvent(status=self.status()))

    def _emit(self, event: ControllerEvent) -> None:
        self.sink(event)
