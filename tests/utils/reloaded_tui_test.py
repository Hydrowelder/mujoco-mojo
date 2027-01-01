# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import io
import logging
import sys
import threading
import time
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from reloaded_fakes import FakeBackend, FakeSession, SteppingRuntime
from rich.cells import cell_len
from rich.console import Console
from rich.logging import RichHandler
from rich.segment import Segment
from rich.style import Style
from rich.text import Text
from textual import events
from textual.containers import VerticalScroll
from textual.css.query import NoMatches
from textual.pilot import Pilot
from textual.strip import Strip
from textual.content import Content
from textual.widgets import (
    Button,
    ContentSwitcher,
    OptionList,
    ProgressBar,
    RichLog,
    Select,
    Static,
)

import mujoco_mojo.runtime as rt
import mujoco_mojo.utils.layers.reloaded.tui as tui_module
from mujoco_mojo.stochas import NamedValue, ValueName
from mujoco_mojo.typing import SearchModel
from mujoco_mojo.utils import chat_store
from mujoco_mojo.utils.index_progress import IndexProgress
from mujoco_mojo.utils.search_offer import IndexOffer, SearchStatus
from mujoco_mojo.utils.statusing import MetricResult, RequirementResult

from mujoco_mojo.settings import SENSAI_DISCLOSURE, ReloadedKeySettings
from mujoco_mojo.utils.layers.reloaded import sensai as reloaded_sensai
from mujoco_mojo.utils.sensai.compaction import ContextGauge
from mujoco_mojo.utils.layers.reloaded.backends.base import ConnectionInfo
from mujoco_mojo.utils.layers.reloaded.rain import RainScreen
from mujoco_mojo.utils.layers.reloaded.controller import (
    COMMAND_SUGGESTIONS,
    ArgumentView,
    ControllerStatus,
    RequirementVerdict,
    RequirementView,
    LogEvent,
    Outcome,
    ReloadedController,
    RunState,
    control_states,
)
from mujoco_mojo.utils.layers.reloaded.tui import (
    CategoryLink,
    NamedValueRow,
    OverridesPath,
    PinToggle,
    PinValue,
    RequirementsPane,
    ValuesPane,
    render_requirements,
    requirements_mark,
    values_command,
    ArgumentRow,
    ArgumentsPane,
    ArgumentValue,
    ChatPicker,
    CommandInput,
    ExplainButton,
    FieldEditor,
    FunctionPath,
    FunctionRow,
    FunctionsPane,
    HelpScreen,
    IndexOfferScreen,
    KeyField,
    ParamField,
    CommandSuggester,
    CompletingEditor,
    CONTROL_ICONS,
    ControlBar,
    ControlButton,
    LogBuffer,
    ReloadedApp,
    SelectableLog,
    TuiLogHandler,
    VALUE_STYLES,
    argument_command,
    functions_command,
    key_label,
    fit_title,
    next_pane,
    pane_named,
    render_value,
    render_badge,
    LOCATION_KEY,
    record_full_location,
    record_location,
    render_log_item,
    render_markdown,
    render_markup,
    run_summary,
    selected_text,
    status_fields,
)


def run(scenario: Coroutine[Any, Any, None], timeout: float = 30.0) -> None:
    """Runs an async scenario to completion. Plain `asyncio` keeps `pytest-asyncio` out of the dev dependencies."""
    asyncio.run(asyncio.wait_for(scenario, timeout))


def make_app(
    tmp_path: Path,
    session: FakeSession | None = None,
    backend: FakeBackend | None = None,
    *,
    explain: bool = True,
    keys: ReloadedKeySettings | None = None,
    rain_seconds: float = 0.0,
    sensai: bool = False,
    search_index: bool = False,
) -> tuple[ReloadedApp, FakeSession]:
    session = session if session is not None else FakeSession()
    backend = backend if backend is not None else FakeBackend()
    controller = ReloadedController(session, backend, watch_path=tmp_path)
    app = ReloadedApp(
        controller,
        backend,
        keys=keys,
        subtitle="test",
        explain=explain,
        rain_seconds=rain_seconds,
        sensai=sensai,
        search_index=search_index,
    )
    return app, session


def log_text(app: ReloadedApp) -> str:
    return "\n".join(line.text for line in app.query_one("#log", RichLog).lines)


def sensai_text(app: ReloadedApp) -> str:
    return "\n".join(line.text for line in app.query_one("#sensai-log", RichLog).lines)


def live_text(app: ReloadedApp) -> str:
    """What shows of the answer SensAI is still writing."""
    return str(app.query_one("#sensai-live-text", Static).render())


def shown_pane(app: ReloadedApp) -> str | None:
    return app.query_one("#panes", ContentSwitcher).current


def pane_title_text(app: ReloadedApp) -> str:
    title = app.query_one("#log", RichLog).border_title
    return Content.from_markup(str(title)).plain


async def wait_until(
    pilot: Pilot[None], predicate: Callable[[], bool], timeout: float = 5.0
) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise TimeoutError("condition was not met in time")
        await pilot.pause(0.02)


def status(**overrides: Any) -> ControllerStatus:
    fields: dict[str, Any] = {
        "state": RunState.IDLE,
        "last_command": "run",
        "seed": None,
        "trial_num": 0,
        "playback_speed": 1.0,
        "watch": False,
        "record": False,
        "last_duration": None,
        "last_outcome": None,
    }
    fields.update(overrides)
    return ControllerStatus(**fields)


def field_values(**overrides: Any) -> dict[str, str]:
    return {f.key: f.value for f in status_fields(status(**overrides))}


def test_status_fields_show_the_session() -> None:
    values = field_values(seed=42, trial_num=3, playback_speed=0.5, watch=True)

    assert values == {
        "seed": "42",
        "trial": "3",
        "speed": "0.5x",
        "watch": "on",
        "record": "off",
        "last": "run",
    }


def test_no_seed_reads_as_none_and_starts_the_editor_empty() -> None:
    seed = next(f for f in status_fields(status()) if f.key == "seed")

    assert seed.value == "none"
    assert seed.raw == ""


def test_last_run_summary_waits_for_the_first_run() -> None:
    assert run_summary(status()) is None

    summary = run_summary(status(last_duration=1.5, last_outcome=Outcome.FAILED))

    assert summary is not None
    assert summary.plain.strip() == "last run 1.50s failed"


@pytest.mark.parametrize("state", list(RunState))
def test_badge_names_the_state(state: RunState) -> None:
    assert render_badge(state).plain == f" {state.value.upper()} "


def test_key_labels_are_readable() -> None:
    assert key_label("f1") == "F1"
    assert key_label("ctrl+q") == "Ctrl+Q"
    assert key_label("escape") == "Escape"


def test_malformed_markup_is_shown_literally() -> None:
    """An array repr like `[1, 2]` inside a message must not raise or vanish."""
    assert render_markup("bad [/nope] markup").plain == "bad [/nope] markup"
    assert render_markup("[bold]ok[/bold]").plain == "ok"


def test_the_log_opens_with_how_to_connect_right_after_the_start_message_and_the_help_hint(
    tmp_path: Path,
) -> None:
    info = ConnectionInfo(
        url="http://localhost:8000/",
        tunnel_command="ssh -L 8000:localhost:8000 me@box",
        warning="Open to the network.",
    )

    async def scenario() -> None:
        app, _ = make_app(tmp_path, backend=FakeBackend(info))
        async with app.run_test(size=(140, 30)) as pilot:
            await wait_until(pilot, lambda: "Open to the network." in log_text(app))
            lines = log_text(app).splitlines()

            assert "is live" in lines[0] and "help" in lines[0]
            assert "http://localhost:8000/" in lines[1]
            assert "ssh -L 8000:localhost:8000 me@box" in lines[2]
            assert "Open to the network." in lines[3]

    run(scenario())


def test_what_was_logged_before_the_app_started_is_shown_first(tmp_path: Path) -> None:
    """The first generation runs before the app does, so its log records are handed over in the buffer the app starts with."""
    early = LogBuffer()
    early.put(
        logging.LogRecord(
            name="mujoco_mojo",
            level=logging.WARNING,
            pathname="/project/environment.py",
            lineno=40,
            msg="Light.directional is deprecated.",
            args=(),
            exc_info=None,
        )
    )

    async def scenario() -> None:
        backend = FakeBackend()
        controller = ReloadedController(FakeSession(), backend, watch_path=tmp_path)
        app = ReloadedApp(
            controller, backend, subtitle="test", rain_seconds=0.0, logs=early
        )
        async with app.run_test(size=(140, 30)) as pilot:
            await wait_until(pilot, lambda: "is live" in log_text(app))
            lines = log_text(app).splitlines()

            assert "Light.directional is deprecated." in lines[0]
            assert "environment.py:40" in lines[0]

    run(scenario())


def a_record_line() -> Strip:
    """A log line as it is drawn: the message, the padding that pushes the location to the right edge, and the location."""
    location = Style(meta={LOCATION_KEY: "/project/robot.py:12"})
    return Strip(
        [
            Segment("12:00:01 INFO     moved the arm"),
            Segment(" " * 20),
            Segment("robot.py:12", location),
        ]
    )


def test_a_whole_line_is_pasted_with_two_spaces_where_the_padding_was() -> None:
    assert (
        selected_text(a_record_line(), 0, -1)
        == "12:00:01 INFO     moved the arm  robot.py:12"
    )


def test_a_selection_inside_the_message_or_inside_the_location_is_taken_as_it_is() -> (
    None
):
    line = a_record_line()

    assert selected_text(line, 9, 13) == "INFO"
    assert selected_text(line, 29 + 20, -1) == "robot.py:12"


def test_a_selection_that_ends_in_the_padding_stops_at_the_message() -> None:
    assert selected_text(a_record_line(), 0, 40) == "12:00:01 INFO     moved the arm"


def test_a_selection_that_starts_in_the_padding_takes_only_the_location() -> None:
    assert selected_text(a_record_line(), 35, -1) == "robot.py:12"


def test_a_line_with_no_location_loses_only_its_trailing_spaces() -> None:
    assert selected_text(Strip([Segment("> gen" + " " * 30)]), 0, -1) == "> gen"


def test_dragging_across_the_log_highlights_and_copies_the_whole_lines_it_touches(
    tmp_path: Path,
) -> None:
    record = logging.LogRecord(
        "mojo", logging.INFO, "/project/robot.py", 12, "moved the arm", None, None
    )

    async def scenario() -> None:
        app, _ = make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            log = app.query_one("#log", SelectableLog)
            await wait_until(pilot, lambda: "is live" in log_text(app))
            log.clear()
            for text in ("alpha one", "beta two"):
                log.write(Text(text), width=40)
            log.write(render_log_item(record, 60), width=60)
            log.write(Text("delta four"), width=40)
            await pilot.pause()
            left = log.content_region.x - log.region.x
            top = log.content_region.y - log.region.y
            # clicking focuses the log, which tints its background, so start from there
            log.focus()
            await pilot.pause()
            before = [log.render_line(row) for row in range(4)]

            # from the middle of the first line to the middle of the third, which ends in a location
            await pilot.mouse_down(log, offset=(left + 2, top))
            await pilot.hover(log, offset=(left + 30, top + 2))
            await pilot.mouse_up(log, offset=(left + 30, top + 2))
            await pilot.pause()

            # whole lines are taken, however much of each the drag covered
            wanted = "alpha one\nbeta two\n" + selected_text(log.lines[2], 0, -1)
            assert app.screen.get_selected_text() == wanted
            assert wanted.endswith("moved the arm  /project/robot.py:12")
            assert app.clipboard == wanted

            # the lines taken are shown with a different background and the text keeps its colors
            highlight = app.screen.get_component_rich_style(
                "screen--selection", partial=True
            )
            assert highlight.bgcolor is not None
            for row in range(3):
                after = log.render_line(row)
                assert [seg.text for seg in after] == [seg.text for seg in before[row]]
                for seg_before, seg_after in zip(before[row], after, strict=True):
                    assert seg_after.style is not None and seg_before.style is not None
                    assert seg_after.style.bgcolor == highlight.bgcolor
                    assert seg_after.style.bgcolor != seg_before.style.bgcolor
                    assert seg_after.style.color == seg_before.style.color
            # the line the drag did not reach is left alone
            assert [seg.style for seg in log.render_line(3)] == [
                seg.style for seg in before[3]
            ]

            # a drag inside one line takes that whole line
            await pilot.click(log, offset=(left + 1, top + 8))
            await pilot.mouse_down(log, offset=(left + 2, top + 3))
            await pilot.hover(log, offset=(left + 5, top + 3))
            await pilot.mouse_up(log, offset=(left + 5, top + 3))
            await pilot.pause()
            assert app.clipboard == "delta four"

            # a plain click clears the selection again
            await pilot.click(log, offset=(left + 1, top + 8))
            await pilot.pause()
            assert not app.screen.get_selected_text()
            assert [seg.style for seg in log.render_line(3)] == [
                seg.style for seg in before[3]
            ]

    run(scenario())


def test_run_is_greyed_out_when_there_is_no_runtime(tmp_path: Path) -> None:
    with_runtime, _ = make_app(tmp_path, FakeSession(runtime="sim.runtime"))
    without_runtime, _ = make_app(tmp_path, FakeSession(runtime=None))

    assert with_runtime.check_action("submit", ("run",)) is True
    assert without_runtime.check_action("submit", ("run",)) is None
    assert without_runtime.check_action("submit", ("gen",)) is True


def test_fit_title_prefers_the_full_title_then_the_name_then_nothing() -> None:
    assert (
        fit_title("MuJoCo Mojo Reloaded", "studio | mojo-models", 60).plain
        == "MuJoCo Mojo Reloaded  studio | mojo-models"
    )
    assert (
        fit_title("MuJoCo Mojo Reloaded", "studio | mojo-models", 25).plain
        == "MuJoCo Mojo Reloaded"
    )
    assert fit_title("MuJoCo Mojo Reloaded", "studio | mojo-models", 10).plain == ""
    assert fit_title("MuJoCo Mojo Reloaded", "", 25).plain == "MuJoCo Mojo Reloaded"


def hint_text(app: ReloadedApp) -> str:
    return str(app.query_one("#hint", Static).render())


def test_the_visible_keys_avoid_the_ones_an_editor_terminal_keeps(
    tmp_path: Path,
) -> None:
    """VS Code runs F1 (command palette), F5 and F10 (debugging), F6, F11 (full screen), Ctrl+P and Ctrl+Q itself, before a terminal program sees them. F10 stays only because it matters just during a VS Code debug session."""
    app, _ = make_app(tmp_path)
    taken = {"f1", "f5", "f6", "f11", "ctrl+p", "ctrl+q"}

    shown = [binding.key for binding in app.shortcuts if binding.show]

    assert shown
    assert not taken & set(shown)


def test_the_log_buffer_hands_items_over_in_order_and_in_small_batches() -> None:
    buffer = LogBuffer(capacity=10)
    for i in range(5):
        buffer.put(Text(str(i)))

    items, dropped = buffer.take(3)

    assert [render_log_item(item).plain for item in items] == ["0", "1", "2"]
    assert dropped == 0
    assert len(buffer) == 2


def test_a_full_log_buffer_drops_the_oldest_and_counts_them() -> None:
    buffer = LogBuffer(capacity=3)
    for i in range(7):
        buffer.put(Text(str(i)))

    items, dropped = buffer.take(10)

    assert [render_log_item(item).plain for item in items] == ["4", "5", "6"]
    assert dropped == 4
    assert buffer.take(10) == ([], 0)


def test_the_log_buffer_can_be_filled_from_many_threads_at_once() -> None:
    buffer = LogBuffer(capacity=100_000)

    def fill() -> None:
        for _ in range(5000):
            buffer.put(Text("x"))

    threads = [threading.Thread(target=fill) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(buffer) == 40_000


def test_the_log_handler_only_stores_the_record_and_formats_it_later() -> None:
    """The thread that logs, which may be the physics thread, must not pay for formatting."""
    formatted: list[int] = []

    @dataclass
    class Counted:
        def __str__(self) -> str:
            formatted.append(1)
            return "late"

    buffer = LogBuffer()
    handler = TuiLogHandler(buffer)
    record = logging.LogRecord(
        "demo", logging.INFO, __file__, 1, "value %s", (Counted(),), None
    )

    handler.emit(record)
    assert formatted == []

    items, _ = buffer.take(1)
    assert "value late" in render_log_item(items[0]).plain
    assert formatted == [1]


def make_record(
    pathname: str, lineno: int, message: str = "hello", **kwargs: Any
) -> logging.LogRecord:
    return logging.LogRecord(
        "demo", logging.INFO, pathname, lineno, message, (), kwargs.get("exc_info")
    )


def test_a_log_line_ends_with_the_file_and_line_it_was_logged_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pkg").mkdir()

    line = render_log_item(make_record(str(tmp_path / "pkg" / "sim.py"), 42)).plain

    assert line.endswith("hello  pkg/sim.py:42")


def rendered_rows(text: Text, width: int) -> list[str]:
    """The rows `text` takes up in a pane `width` cells wide, without the padding Rich adds after them."""
    console = Console(width=width, record=True, file=io.StringIO())
    console.print(text, end="")
    return [row.rstrip() for row in console.export_text(styles=False).split("\n")]


def test_the_location_sits_flush_with_the_right_edge_when_it_fits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    text = render_log_item(make_record(str(tmp_path / "sim.py"), 9), 60)
    (row,) = rendered_rows(text, 60)

    assert len(row) == 60
    assert row.endswith("  sim.py:9")
    assert row.startswith(time.strftime("%H"))


def test_a_message_that_wraps_keeps_the_location_on_its_last_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    record = make_record(str(tmp_path / "sim.py"), 9, "word " * 20)

    rows = rendered_rows(render_log_item(record, 40), 40)

    assert len(rows) > 1
    assert rows[-1].endswith("sim.py:9")
    assert len(rows[-1]) == 40
    assert all("sim.py" not in row for row in rows[:-1])


def test_a_location_with_no_room_beside_the_message_gets_a_row_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    record = make_record(str(tmp_path / "sim.py"), 9, "x" * 20)

    rows = rendered_rows(render_log_item(record, 40), 40)

    assert len(rows) == 2
    assert "sim.py" not in rows[0]
    assert rows[1].strip() == "sim.py:9"
    assert len(rows[1]) == 40


def test_a_file_outside_the_working_directory_keeps_its_full_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "project"
    work.mkdir()
    monkeypatch.chdir(work)

    assert record_location(make_record("/opt/lib/site.py", 7)) == "/opt/lib/site.py:7"
    assert record_location(make_record(str(tmp_path / "other.py"), 3)) == (
        str(tmp_path / "other.py") + ":3"
    )


def test_the_location_follows_the_working_directory_when_it_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "a").mkdir()
    record = make_record(str(tmp_path / "a" / "sim.py"), 5)

    monkeypatch.chdir(tmp_path)
    assert record_location(record) == "a/sim.py:5"

    monkeypatch.chdir(tmp_path / "a")
    assert record_location(record) == "sim.py:5"


def test_a_traceback_comes_after_the_location_not_before_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    try:
        raise ValueError("boom")
    except ValueError:
        record = make_record(str(tmp_path / "sim.py"), 9, exc_info=sys.exc_info())

    lines = render_log_item(record).plain.split("\n")

    assert lines[0].endswith("hello  sim.py:9")
    assert any("ValueError: boom" in line for line in lines[1:])


@pytest.mark.parametrize("width", [None, 60])
def test_a_click_copies_the_full_path_while_the_line_shows_the_short_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, width: int | None
) -> None:
    monkeypatch.chdir(tmp_path)
    record = make_record(str(tmp_path / "sim.py"), 9)

    text = render_log_item(record, width)

    copies = {
        span.style.meta.get(LOCATION_KEY)
        for span in text.spans
        if isinstance(span.style, Style) and span.style.meta
    }
    assert copies == {f"{tmp_path / 'sim.py'}:9"}
    assert copies == {record_full_location(record)}
    assert text.plain.rstrip().endswith(" sim.py:9")
    assert str(tmp_path) not in text.plain


def test_messages_that_did_not_come_from_logging_have_no_location() -> None:
    text = render_log_item(LogEvent("a controller message"))

    assert text.plain == "a controller message"
    assert not any(
        isinstance(span.style, Style) and span.style.meta for span in text.spans
    )


def test_a_record_that_cannot_be_formatted_does_not_break_the_pane() -> None:
    record = logging.LogRecord(
        "demo", logging.INFO, __file__, 1, "needs %s and %s", ("one",), None
    )

    assert "could not be shown" in render_log_item(record).plain


def test_the_ctrl_c_message_names_the_key_that_really_quits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _ = make_app(tmp_path)
    said: list[str] = []
    monkeypatch.setattr(app, "notify", lambda message, **kwargs: said.append(message))

    app.action_help_quit()

    assert "F10" in said[0]
    assert "quit" in said[0]
    assert "Ctrl+Q" not in said[0]


def test_the_default_keys_are_the_ones_the_footer_has_always_shown(
    tmp_path: Path,
) -> None:
    app, _ = make_app(tmp_path)

    assert [(b.key, b.show) for b in app.shortcuts] == [
        ("f2", True),
        ("f3", True),
        ("f12", True),
        ("f4", True),
        ("f7", True),
        ("f8", True),
        ("f9", True),
        ("f1", False),
        ("escape", True),
        ("f10", True),
        ("ctrl+q", False),
    ]
    assert {b.key: b.key_display for b in app.shortcuts}["escape"] == "Esc"


@pytest.mark.parametrize(
    ("state", "has_runtime", "enabled"),
    [
        (RunState.IDLE, True, {"gen", "run"}),
        (RunState.IDLE, False, {"gen"}),
        (RunState.RUNNING, True, {"pause", "step", "stop"}),
        (RunState.PAUSED, True, {"run", "step", "stop"}),
        (RunState.PAUSED, False, {"step", "stop"}),
        (RunState.STOPPING, True, set()),
    ],
)
def test_the_control_buttons_apply_only_when_they_make_sense(
    state: RunState, has_runtime: bool, enabled: set[str]
) -> None:
    states = control_states(state, has_runtime)

    assert set(states) == {"gen", "run", "pause", "step", "stop"}
    assert {command for command, on in states.items() if on} == enabled


def button_labels(app: ReloadedApp) -> dict[str, str]:
    return {b.command: str(b.label) for b in app.query(ControlButton)}


def test_every_control_button_has_its_own_icon() -> None:
    commands = {command for command, *_ in ControlBar.BUTTONS}

    assert set(CONTROL_ICONS) == commands
    assert len(set(CONTROL_ICONS.values())) == len(CONTROL_ICONS)


@pytest.mark.parametrize("command", list(CONTROL_ICONS))
def test_an_icon_is_one_cell_wide_or_the_row_stops_lining_up(command: str) -> None:
    assert cell_len(CONTROL_ICONS[command]) == 1


def disabled_buttons(app: ReloadedApp) -> set[str]:
    return {b.command for b in app.query(ControlButton) if b.disabled}


def test_the_pause_and_step_keys_are_greyed_out_when_nothing_is_running(
    tmp_path: Path,
) -> None:
    app, _ = make_app(tmp_path)

    assert app.check_action("toggle_pause", ()) is None
    assert app.check_action("submit", ("step",)) is None
    assert app.check_action("submit", ("gen",)) is True


def test_without_a_quit_key_the_ctrl_c_message_says_to_type_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _ = make_app(tmp_path, keys=ReloadedKeySettings(quit=[]))
    said: list[str] = []
    monkeypatch.setattr(app, "notify", lambda message, **kwargs: said.append(message))

    app.action_help_quit()

    assert not [b for b in app.shortcuts if b.action == "quit"]
    assert said == ["Type [b]quit[/b] to quit."]


@pytest.mark.parametrize(
    ("typed", "completed"),
    [
        ("re", "record"),
        ("gene", "generate"),
        ("explain hel", "explain help"),
        ("explain g", "explain gen"),
        ("explain se", "explain seed "),
        ("explain gene", "explain generate"),
        ("explain zz", None),
        ("explain ", None),
        ("explain", "explain "),
        ("z", None),
    ],
)
def test_completion_offers_the_command_after_explain_too(
    typed: str, completed: str | None
) -> None:
    suggester = CommandSuggester(COMMAND_SUGGESTIONS)

    assert asyncio.run(suggester.get_suggestion(typed)) == completed


@pytest.mark.parametrize(
    ("speed", "shown", "raw"),
    [
        (1.0, "1x", "1"),
        (0.5, "0.5x", "0.5"),
        (0.0, "manual", "0"),
        (float("inf"), "inf", "inf"),
    ],
)
def test_the_speed_field_shows_manual_and_inf_by_name(
    speed: float, shown: str, raw: str
) -> None:
    field = next(
        f for f in status_fields(status(playback_speed=speed)) if f.key == "speed"
    )

    assert field.value == shown
    assert field.raw == raw


# --- the app itself ---
#
# Every test below launches the app, which costs about a fifth of a second before it does anything, so each one covers a whole area and nothing here is repeated. Whatever can be checked without the app is checked in the tests above and in the controller tests, which take milliseconds. Set a value rather than typing it key by key (each key press waits for the app to go idle), and wait for the thing that should happen rather than sleeping.


def badge_text(app: ReloadedApp) -> str:
    return str(app.query_one("#badge", Static).render()).strip()


def test_the_app_starts_with_its_panels_the_hint_and_a_control_row(
    tmp_path: Path,
) -> None:
    keys = ReloadedKeySettings(stop=["f11"], step=["ctrl+n"], pause=[])
    app, _ = make_app(tmp_path, keys=keys)

    async def scenario() -> None:
        async with app.run_test(size=(140, 24)) as pilot:
            title = app.query_one("#title", Static)
            await wait_until(pilot, lambda: "Repeats run at 1x." in hint_text(app))
            await wait_until(
                pilot, lambda: "MuJoCo Mojo Reloaded" in str(title.render())
            )

            assert app.query_one("#hint", Static).display
            assert app.query_one(ExplainButton).has_class("-open")
            assert app.query_one(CommandInput).placeholder == CommandInput.PLACEHOLDER
            assert (
                pane_title_text(app)
                == "Log · SensAI · Functions · Args · Values · Requirements"
            )
            assert app.query_one("#command-box").border_title == "Command"
            # the title shares the status row, so there is no header row above it
            assert title.region.y == app.query_one("#badge").region.y

            # the control row sits right under it, with the keys from settings, and only what applies is lit
            assert button_labels(app) == {
                "gen": f"{CONTROL_ICONS['gen']} Gen F2",
                "run": f"{CONTROL_ICONS['run']} Run F3",
                "pause": f"{CONTROL_ICONS['pause']} Pause",
                "step": f"{CONTROL_ICONS['step']} Step Ctrl+N",
                "stop": f"{CONTROL_ICONS['stop']} Stop F11",
            }
            row = app.query_one("#status").region.y + 1
            for button in app.query(ControlButton):
                assert button.region.height == 1
                assert button.region.y == row
                assert button.region.right <= 140
            assert disabled_buttons(app) == {"pause", "step", "stop"}

    run(scenario())


def test_a_run_is_paused_stepped_carried_on_and_stopped_from_keys_buttons_and_commands(
    tmp_path: Path,
) -> None:
    runtime = SteppingRuntime()
    session = FakeSession(behavior=runtime)
    app, _ = make_app(tmp_path, session, keys=ReloadedKeySettings(step=["ctrl+n"]))

    async def frozen(pilot: Pilot[None]) -> int:
        """The step count of a held run, once it has had time to take any step it was going to."""
        await pilot.pause(0.03)
        first = runtime.steps
        await pilot.pause(0.03)
        assert runtime.steps == first
        return first

    async def scenario() -> None:
        async with app.run_test(size=(100, 24)) as pilot:
            await pilot.press("f3")
            await wait_until(pilot, lambda: runtime.steps > 3)
            assert badge_text(app) == "RUNNING"
            assert disabled_buttons(app) == {"gen", "run"}
            assert app.check_action("toggle_pause", ()) is True

            await pilot.press("f12")
            await wait_until(pilot, lambda: badge_text(app) == "PAUSED")
            held = await frozen(pilot)
            assert disabled_buttons(app) == {"gen", "pause"}

            # the Step key from settings lets one step through
            await pilot.press("ctrl+n")
            await wait_until(pilot, lambda: runtime.steps == held + 1)
            assert await frozen(pilot) == held + 1

            # a typed target carries the run on, and it holds itself there and says so
            target = held + 20
            app.query_one(CommandInput).value = f"run until step {target}"
            await pilot.press("enter")
            await wait_until(pilot, lambda: f"reached step {target}" in log_text(app))
            assert await frozen(pilot) == target
            assert badge_text(app) == "PAUSED"

            # every control button types its command the same way, so one click shows the wiring
            await pilot.click("#control-run")
            await wait_until(pilot, lambda: badge_text(app) == "RUNNING")
            await wait_until(pilot, lambda: runtime.steps > target + 5)

            await pilot.press("escape")
            await wait_until(pilot, lambda: badge_text(app) == "IDLE")
            assert disabled_buttons(app) == {"pause", "step", "stop"}

    run(scenario())
    assert session.calls == [True]


def test_the_command_line_runs_remembers_completes_and_explains(tmp_path: Path) -> None:
    session = FakeSession(
        seed=1,
        generation_behavior=lambda s: logging.getLogger("order").warning(
            "logged during generation"
        ),
    )
    app, _ = make_app(tmp_path, session)

    async def complete(pilot: Pilot[None], typed: str) -> str:
        command = app.query_one(CommandInput)
        command.value = typed
        await pilot.pause()
        await pilot.press("tab")
        await pilot.pause()
        return command.value

    async def scenario() -> None:
        async with app.run_test(size=(100, 24)) as pilot:
            command = app.query_one(CommandInput)
            log = app.query_one("#log", RichLog)
            hint = app.query_one("#hint", Static)

            # a typed command runs, and the echo, the controller's messages, and the runtime's logging share one ordered log
            command.value = "gen"
            await pilot.press("enter")
            await wait_until(pilot, lambda: "Model Reloaded" in log_text(app))
            text = log_text(app)
            assert (
                text.index("> gen")
                < text.index("Processing...")
                < text.index("logged during generation")
                < text.index("Model Reloaded")
            )
            assert session.calls == [False]
            assert command.value == ""
            await wait_until(pilot, lambda: log.border_subtitle is not None)
            assert "success" in str(log.border_subtitle)

            # Up brings back the last command
            await pilot.press("up")
            await wait_until(pilot, lambda: command.value == "gen")

            # Tab completes, also the command after `explain`, and keeps the focus in the box rather than leaving it
            assert await complete(pilot, "explain hel") == "explain help"
            assert app.focused is command

            # the hint sits flush right on the typing line and describes the draft
            command.value = "seed 42"
            await wait_until(pilot, lambda: "Sets the seed to 42." in hint_text(app))
            box = app.query_one("#command-box")
            assert hint.region.y == command.region.y
            assert box.region.right - hint.region.right <= 2

            # explain says what a command does instead of doing it, and points to sensai for AI
            command.value = "explain seed 42"
            await wait_until(
                pilot, lambda: "Prints what that would do." in hint_text(app)
            )
            await pilot.press("enter")
            await wait_until(
                pilot, lambda: "seed 42: Sets the seed to 42." in log_text(app)
            )
            await wait_until(pilot, lambda: "sensai <question>" in log_text(app))
            assert session.seed == 1
            assert session.calls == [False]

    run(scenario())


def test_clicking_a_status_value_edits_it_and_enter_applies_it(tmp_path: Path) -> None:
    app, session = make_app(tmp_path, session=FakeSession(seed=7))

    def editing(key: str) -> bool:
        return app.query_one(f"#field-{key}", ParamField).has_class("-editing")

    async def scenario() -> None:
        async with app.run_test() as pilot:
            # Enter applies, and focus goes back to the command line
            await pilot.click("#field-trial")
            assert editing("trial")
            app.query_one("#field-trial .editor", FieldEditor).value = "12"
            await pilot.press("enter")
            await wait_until(pilot, lambda: session.trial_num == 12)
            assert not editing("trial")
            assert app.focused is app.query_one(CommandInput)

    run(scenario())


def test_the_key_picker_lists_the_keys_and_sets_the_one_picked(tmp_path: Path) -> None:
    app, session = make_app(
        tmp_path,
        session=FakeSession(key_names=("rest", "tossed"), initial_key="tossed"),
    )

    def select() -> Select[str]:
        # each change of the session builds the picker again, so it is looked up each time
        return app.query_one("#field-key", KeyField).query_one(Select)

    def shown() -> str:
        # between a rebuild removing the picker and the new one mounting there is none, which a poll can land in
        try:
            return str(select().query_one("#label", Static).render())
        except NoMatches:
            return ""

    async def scenario() -> None:
        async with app.run_test(size=(140, 30)) as pilot:
            await wait_until(pilot, lambda: shown() == "initial (1: tossed)")
            listed = select().query_one(OptionList)
            assert [
                str(listed.get_option_at_index(i).prompt)
                for i in range(listed.option_count)
            ] == ["initial (1: tossed)", "0: rest", "1: tossed"]
            # building the picker is not a pick
            assert session.start_key is None
            assert "initial key again" not in log_text(app)

            # a pick sets the key, and focus goes back to the command line
            select().value = "rest"
            await wait_until(pilot, lambda: session.start_key == "rest")
            await wait_until(pilot, lambda: shown() == "0: rest")
            assert app.focused is app.query_one(CommandInput)

            # a key set by typing shows in the picker
            await pilot.press(*"key none", "enter")
            await wait_until(pilot, lambda: shown() == "initial (1: tossed)")
            assert session.start_key is None

    run(scenario())


def test_help_opens_from_a_configured_key_and_a_command_and_closes_again(
    tmp_path: Path,
) -> None:
    app, _ = make_app(tmp_path, keys=ReloadedKeySettings(help=["f11", "ctrl+h"]))

    async def shown(pilot: Pilot[None]) -> bool:
        await wait_until(pilot, lambda: isinstance(app.screen, HelpScreen))
        return True

    async def scenario() -> None:
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("f11")
            assert await shown(pilot)
            console = Console(width=100, record=True, file=io.StringIO())
            console.print(app.screen.query_one("#help-body").query_one(Static).content)
            # every key of an action is listed
            assert "F11 / Ctrl+H" in console.export_text()

            # a modal screen passes no keys on, so the screen closes on the key that opened it
            await pilot.press("ctrl+h")
            await wait_until(pilot, lambda: not isinstance(app.screen, HelpScreen))

    run(scenario())


def test_log_output_shows_where_it_came_from_and_clicking_that_copies_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a headless Textual app also echoes captured prints to the real stdout, which would leak into the test report
    monkeypatch.setattr(sys, "__stdout__", io.StringIO())
    here = Path(__file__).resolve()
    # as in real use, the file is inside the working directory, so its location is short
    monkeypatch.chdir(here.parents[2])
    root = logging.getLogger()
    terminal = RichHandler()
    root.addHandler(terminal)
    before = list(root.handlers)
    app, _ = make_app(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(140, 30)) as pilot:
            # the terminal handler steps aside while the app owns the screen
            assert terminal not in root.handlers

            logging.getLogger("reloaded_tui_test").warning("look here")
            print("printed by user code")
            await wait_until(
                pilot,
                lambda: (
                    "look here" in log_text(app)
                    and "printed by user code" in log_text(app)
                ),
            )
            assert "WARNING" in log_text(app)

            log = app.query_one("#log", RichLog)
            row, line = next(
                (i, strip.text)
                for i, strip in enumerate(log.lines)
                if "look here" in strip.text
            )
            location = line.rstrip().split("  ")[-1].strip()
            assert location.startswith("tests/utils/")
            assert location.rsplit(":", 1)[0].endswith(here.name)
            # and it ends flush with the right edge of the pane
            assert len(line.rstrip()) == log.scrollable_content_region.width

            # the log has a border and a column of padding, so its text starts at (2, 1)
            await pilot.click("#log", offset=(line.index(location) + 4, row + 1))
            # the line shows the short path and a click copies the full one
            full = f"{here}:{location.rsplit(':', 1)[1]}"
            assert full != location
            await wait_until(pilot, lambda: app.clipboard == full)

    try:
        run(scenario())
        assert root.handlers == before
    finally:
        root.removeHandler(terminal)


def test_quit_plays_the_rain_then_closes_and_stops_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, session = make_app(tmp_path, rain_seconds=0.1)
    pushed: list[object] = []
    push_screen = app.push_screen

    def spy(screen: Any, *args: Any, **kwargs: Any) -> Any:
        pushed.append(screen)
        return push_screen(screen, *args, **kwargs)

    monkeypatch.setattr(app, "push_screen", spy)

    async def scenario() -> None:
        async with app.run_test() as pilot:
            app.query_one(CommandInput).value = "quit"
            await pilot.press("enter")
            await wait_until(pilot, lambda: app.return_code is not None)

    run(scenario())
    assert any(isinstance(screen, RainScreen) for screen in pushed)
    assert app.return_code == 0
    assert session.output_sink is None


def test_closing_the_viewer_window_closes_reloaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tui_module, "VIEWER_CHECK_SECONDS", 0.02)
    backend = FakeBackend()
    app, _ = make_app(tmp_path, backend=backend)

    async def scenario() -> None:
        async with app.run_test() as pilot:
            backend.closed = True
            await wait_until(pilot, lambda: app.return_code is not None)

    run(scenario())
    assert app.return_code == 0


@pytest.mark.parametrize("on", [True, False])
def test_the_sensai_icon_and_its_disclosure_show_only_while_sensai_is_on(
    tmp_path: Path, on: bool
) -> None:
    async def scenario() -> None:
        app, _ = make_app(tmp_path, sensai=on)
        async with app.run_test(size=(140, 30)):
            icons = list(app.query("#sensai"))
            assert len(icons) == (1 if on else 0)
            if on:
                assert icons[0].tooltip == SENSAI_DISCLOSURE
                # the right end of the top row
                assert icons[0].region.right == app.size.width - 1
                assert icons[0].region.y == 0

    run(scenario())


def test_the_command_line_cursor_does_not_blink(tmp_path: Path) -> None:
    """A blink redraws the screen twice a second, and a terminal drops the underline of the link under the mouse on every redraw, so ctrl+click on a link in the log missed."""

    async def scenario() -> None:
        app, _ = make_app(tmp_path)
        async with app.run_test():
            assert app.query_one(CommandInput).cursor_blink is False

    run(scenario())


class TestMarkdownInTheLog:
    """A SensAI answer is markdown, which the log pane draws as formatted text."""

    ANSWER = "Press **F12** or type `pause`.\n\n- Type `run` to carry on.\n\nSee [Reloaded](https://x.test/reloaded/#keys)."

    def test_the_marks_become_styles(self) -> None:
        text = render_markdown(self.ANSWER, 60)

        assert "**" not in text.plain and "`" not in text.plain
        styled = {
            text.plain[span.start : span.end]: str(span.style) for span in text.spans
        }
        assert "bold" in styled["F12"]
        assert "bold" in styled["pause"]

    def test_a_link_keeps_its_address_on_one_line_for_the_terminal_to_open(
        self,
    ) -> None:
        text = render_markdown(self.ANSWER, 60)

        assert (
            "See Reloaded (https://x.test/reloaded/#keys)." in text.plain.splitlines()
        )

    def test_it_is_laid_out_at_the_width_with_no_padding(self) -> None:
        long = " ".join(["word"] * 40)
        lines = render_markdown(long, 30).plain.splitlines()

        assert len(lines) > 1
        assert all(len(line) <= 30 and line == line.rstrip() for line in lines)


class TestTheSensAIPane:
    """The one pane shows the log or the conversation with SensAI, and its title switches between them."""

    @staticmethod
    def answer_with(
        monkeypatch: pytest.MonkeyPatch, release: threading.Event | None = None
    ) -> list[str]:
        """Makes SensAI answer every question with "Use `pause`." (after `release`, when given), and gives the list the questions are put in."""
        questions: list[str] = []

        def ask(
            question: str,
            history: object = (),
            on_text: Callable[[str], None] | None = None,
            on_progress: Callable[[str], None] | None = None,
            stop: threading.Event | None = None,
        ) -> reloaded_sensai.Answer:
            questions.append(question)
            if on_progress is not None:
                on_progress('Searching the docs for "pause"...')
            if on_text is not None:
                on_text("Use ")
            if release is not None:
                deadline = time.monotonic() + 5
                while not release.wait(0.01):
                    if stop is not None and stop.is_set():
                        raise reloaded_sensai.Stopped("Use ")
                    assert time.monotonic() < deadline
            return reloaded_sensai.Answer(
                text="Use `pause`.",
                model="model-b",
                history=[],
                context=ContextGauge(
                    used_tokens=3_400, window_tokens=10_000, known_window=True
                ),
            )

        monkeypatch.setattr(reloaded_sensai, "ask", ask)
        return questions

    @staticmethod
    async def enter(pilot: Pilot[None], app: ReloadedApp, text: str) -> None:
        app.query_one(CommandInput).value = text
        await pilot.press("enter")
        await pilot.pause()

    @staticmethod
    def title_offset(app: ReloadedApp, name: str) -> int:
        # the rounded corner, a line and a space come before the title
        return 3 + pane_title_text(app).index(name)

    def test_questions_stand_on_the_right_and_answers_on_the_left_at_any_width(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.answer_with(monkeypatch)

        async def scenario() -> None:
            app, _ = make_app(tmp_path, sensai=True)
            async with app.run_test(size=(140, 30)) as pilot:
                await self.enter(pilot, app, "sensai how do I pause?")
                await wait_until(pilot, lambda: "Use pause." in sensai_text(app))
                log = app.query_one("#sensai-log", SelectableLog)

                def line(words: str) -> Strip:
                    return next(strip for strip in log.lines if words in strip.text)

                def on_the_right() -> bool:
                    width = log.scrollable_content_region.width
                    question, header = line("how do I pause?"), line("You ·")
                    return (
                        len(question.text) == len(header.text) == width
                        and question.text.endswith(" how do I pause? ")
                        and header.text.endswith(" You · Just now")
                    )

                assert on_the_right()
                assert line("Use pause.").text.startswith("Use pause.")
                assert line("SensAI ·").text.startswith("SensAI · Just now")

                def color_of(words: str) -> str:
                    segment = next(s for s in line(words) if words in s.text)
                    assert segment.style and segment.style.color
                    return segment.style.color.name.lower()

                # the answer does not take the header's muted color
                assert color_of("SensAI ·") == str(tui_module.INK_MUTED).lower()
                assert color_of("Use ") == str(tui_module.INK_STRONG).lower()
                # what pushes the question over is not copied with it
                assert selected_text(line("how do I pause?"), 0, -1) == (
                    "how do I pause?"
                )

                await pilot.resize_terminal(100, 30)
                await wait_until(pilot, on_the_right)

                later = chat_store.now_ms() + 150_000
                monkeypatch.setattr(chat_store, "now_ms", lambda: later)
                app.post_message(events.AppFocus())
                await wait_until(
                    pilot, lambda: "SensAI · 2m ago · model-b" in sensai_text(app)
                )
                assert "You · 2m ago" in sensai_text(app)
                assert "Just now" not in sensai_text(app)

        run(scenario())

    def test_the_title_names_every_pane_and_marks_an_unseen_answer(self) -> None:
        assert (
            Content.from_markup(tui_module.pane_title("log")).plain
            == "Log · SensAI · Functions · Args · Values · Requirements"
        )
        assert (
            Content.from_markup(tui_module.pane_title("log", unread=True)).plain
            == "Log · SensAI • · Functions · Args · Values · Requirements"
        )

    def test_a_click_on_a_name_in_the_title_shows_that_pane(
        self, tmp_path: Path
    ) -> None:
        async def scenario() -> None:
            app, _ = make_app(tmp_path, sensai=True)
            async with app.run_test(size=(140, 30)) as pilot:
                await pilot.click("#log", offset=(self.title_offset(app, "SensAI"), 0))
                await wait_until(pilot, lambda: shown_pane(app) == "sensai-pane")
                assert app.focused is app.query_one(CommandInput)
                assert app.query_one("#command-box").border_title == "Ask SensAI"
                assert "Ask SensAI how to use Mojo" in sensai_text(app)

                await pilot.click(
                    "#sensai-pane", offset=(self.title_offset(app, "Log"), 0)
                )
                await wait_until(pilot, lambda: shown_pane(app) == "log")
                assert app.query_one("#command-box").border_title == "Command"

        run(scenario())

    def test_tab_goes_through_the_panes_when_there_is_nothing_to_complete(
        self, tmp_path: Path
    ) -> None:
        async def scenario() -> None:
            app, _ = make_app(tmp_path, sensai=True)
            async with app.run_test(size=(140, 30)) as pilot:
                command = app.query_one(CommandInput)
                await pilot.press("tab")
                await wait_until(pilot, lambda: shown_pane(app) == "sensai-pane")

                command.value = "how do I pause?"
                await pilot.press("tab")
                await wait_until(pilot, lambda: shown_pane(app) == "functions-pane")
                assert command.value == "how do I pause?"

                for pane in (
                    "args-pane",
                    "values-pane",
                    "requirements-pane",
                    "log",
                ):
                    await pilot.press("tab")
                    await wait_until(pilot, lambda: shown_pane(app) == pane)

                command.value = "ge"
                await pilot.pause()
                await pilot.press("tab")
                await wait_until(pilot, lambda: command.value == "gen")
                assert shown_pane(app) == "log"

                await pilot.press("tab")
                await wait_until(pilot, lambda: shown_pane(app) == "sensai-pane")

        run(scenario())

    def test_the_sensai_and_log_commands_switch_the_pane(self, tmp_path: Path) -> None:
        async def scenario() -> None:
            app, _ = make_app(tmp_path, sensai=True)
            async with app.run_test(size=(140, 30)) as pilot:
                await self.enter(pilot, app, "sensai")
                await wait_until(pilot, lambda: shown_pane(app) == "sensai-pane")
                await self.enter(pilot, app, "log")
                await wait_until(pilot, lambda: shown_pane(app) == "log")

        run(scenario())

    def test_in_the_sensai_pane_a_question_needs_no_prefix_and_a_command_still_runs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        questions = self.answer_with(monkeypatch)

        async def scenario() -> None:
            app, session = make_app(tmp_path, sensai=True)
            async with app.run_test(size=(140, 30)) as pilot:
                await self.enter(pilot, app, "sensai")
                await wait_until(pilot, lambda: shown_pane(app) == "sensai-pane")
                command = app.query_one(CommandInput)
                assert command.placeholder == "Ask SensAI a question, or type a command"

                command.value = "how do I pause?"
                await wait_until(pilot, lambda: "Asks SensAI." in hint_text(app))
                await pilot.press("enter")
                await wait_until(pilot, lambda: "Use pause." in sensai_text(app))
                assert questions == ["how do I pause?"]
                assert "You · Just now" in sensai_text(app)
                assert "SensAI · Just now · model-b" in sensai_text(app)
                assert "how do I pause?" not in log_text(app)

                command.value = "gen"
                await wait_until(
                    pilot, lambda: "Generates the model only." in hint_text(app)
                )
                await pilot.press("enter")
                await wait_until(pilot, lambda: session.calls == [False])

        run(scenario())

    def test_an_empty_line_in_the_sensai_pane_runs_nothing(
        self, tmp_path: Path
    ) -> None:
        async def scenario() -> None:
            app, session = make_app(tmp_path, sensai=True)
            async with app.run_test(size=(140, 30)) as pilot:
                await self.enter(pilot, app, "sensai")
                await wait_until(pilot, lambda: shown_pane(app) == "sensai-pane")
                assert hint_text(app) == "Type a question, or a command."
                await self.enter(pilot, app, "")
                await pilot.pause(0.2)
                assert session.calls == []

        run(scenario())

    def test_an_answer_that_comes_in_while_the_log_shows_marks_the_title(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        release = threading.Event()
        self.answer_with(monkeypatch, release)

        async def scenario() -> None:
            app, _ = make_app(tmp_path, sensai=True)
            async with app.run_test(size=(140, 30)) as pilot:
                await self.enter(pilot, app, "sensai how do I pause?")
                await self.enter(pilot, app, "log")
                await wait_until(pilot, lambda: shown_pane(app) == "log")
                release.set()
                await wait_until(pilot, lambda: "SensAI •" in pane_title_text(app))

                await self.enter(pilot, app, "sensai")
                await wait_until(
                    pilot,
                    lambda: (
                        pane_title_text(app)
                        == "Log · SensAI · Functions · Args · Values · Requirements"
                    ),
                )
                assert "Use pause." in sensai_text(app)

        run(scenario())

    def test_an_answer_shows_as_it_is_written_and_then_joins_the_conversation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        release = threading.Event()
        self.answer_with(monkeypatch, release)

        async def scenario() -> None:
            app, _ = make_app(tmp_path, sensai=True)
            async with app.run_test(size=(140, 30)) as pilot:
                live = app.query_one("#sensai-live")
                assert not live.display

                await self.enter(pilot, app, "sensai how do I pause?")
                await wait_until(pilot, lambda: live_text(app).endswith("Use"))
                assert live_text(app).splitlines()[0] == (
                    'Searching the docs for "pause"...'
                )
                assert "Use" not in sensai_text(app)
                # what SensAI did is not kept in the conversation
                assert "Searching" not in sensai_text(app)

                release.set()
                await wait_until(pilot, lambda: "Use pause." in sensai_text(app))
                assert not live.display
                assert live_text(app) == ""
                assert "Searching" not in sensai_text(app)

        run(scenario())

    @pytest.mark.parametrize("way", ["escape", "link"])
    def test_sensai_can_be_stopped_from_its_pane(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, way: str
    ) -> None:
        release = threading.Event()
        self.answer_with(monkeypatch, release)

        async def scenario() -> None:
            app, _ = make_app(tmp_path, sensai=True)
            async with app.run_test(size=(140, 30)) as pilot:
                pane = app.query_one("#sensai-pane")
                await self.enter(pilot, app, "sensai how do I pause?")
                await wait_until(pilot, lambda: "stop" in str(pane.border_subtitle))

                if way == "escape":
                    await pilot.press("escape")
                else:
                    await app.run_action("app.stop_sensai")

                await wait_until(pilot, lambda: "Stopped." in sensai_text(app))
                await wait_until(pilot, lambda: "compact" in str(pane.border_subtitle))
                assert "Use pause." not in sensai_text(app)

        run(scenario())

    def test_a_finished_answer_is_shown_whole_though_its_reveal_was_not_done(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        text = " ".join(f"word{n}" for n in range(400))

        def ask(
            question: str,
            history: object = (),
            on_text: Callable[[str], None] | None = None,
            on_progress: Callable[[str], None] | None = None,
            stop: threading.Event | None = None,
        ) -> reloaded_sensai.Answer:
            if on_text is not None:
                on_text(text)
            return reloaded_sensai.Answer(
                text=text,
                model="model-b",
                history=[],
                context=ContextGauge(
                    used_tokens=1, window_tokens=10_000, known_window=True
                ),
            )

        monkeypatch.setattr(reloaded_sensai, "ask", ask)

        async def scenario() -> None:
            app, _ = make_app(tmp_path, sensai=True)
            async with app.run_test(size=(140, 30)) as pilot:
                await self.enter(pilot, app, "sensai how do I pause?")
                await wait_until(pilot, lambda: "word399" in sensai_text(app))
                # the reveal is stopped and does not show the answer a second time
                await pilot.pause(3 * tui_module.REVEAL_SECONDS)
                assert not app.query_one("#sensai-live").display
                assert live_text(app) == ""

        run(scenario())

    def test_sensai_clear_empties_the_pane_back_to_its_introduction(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.answer_with(monkeypatch)

        async def scenario() -> None:
            backend = FakeBackend()
            controller = ReloadedController(FakeSession(), backend, watch_path=tmp_path)
            app = ReloadedApp(controller, backend, rain_seconds=0.0, sensai=True)
            async with app.run_test(size=(140, 30)) as pilot:
                await self.enter(pilot, app, "sensai how do I pause?")
                await wait_until(pilot, lambda: "Use pause." in sensai_text(app))
                # the answer shows a moment before SensAI takes the next line
                await wait_until(
                    pilot,
                    lambda: (
                        controller.describe("sensai clear")
                        == "Starts a new conversation."
                    ),
                )
                await self.enter(pilot, app, "sensai clear")
                await wait_until(pilot, lambda: "Use pause." not in sensai_text(app))
                assert "Ask SensAI how to use Mojo" in sensai_text(app)

        run(scenario())

    def test_the_chat_picker_offers_the_saved_chats_and_opens_the_one_picked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.answer_with(monkeypatch)
        # a title that would be markup shows as typed
        ts = chat_store.now_ms() - 3 * 3_600_000
        chat_store.append(
            "from-dojo",
            {"role": "user", "content": "why [b] fail?", "ts": ts},
            title="why [b] fail?",
        )
        chat_store.append(
            "from-dojo", {"role": "assistant", "content": "It fell.", "ts": ts}
        )

        async def scenario() -> None:
            app, _ = make_app(tmp_path, sensai=True)
            async with app.run_test(size=(140, 30)) as pilot:
                await self.enter(pilot, app, "sensai")
                picker = app.query_one(ChatPicker)
                await wait_until(pilot, lambda: len(picker.choices) == 2)
                assert picker.chosen == ""
                assert picker.choices[1][0] == "3h ago    why [b] fail?"

                picker.query_one(Select).value = "from-dojo"
                await wait_until(pilot, lambda: "It fell." in sensai_text(app))
                assert picker.chosen == "from-dojo"
                assert picker.query_one(Select).value == "from-dojo"

                picker.query_one(Select).value = ""
                await wait_until(pilot, lambda: "It fell." not in sensai_text(app))
                assert picker.chosen == ""
                assert chat_store.get("from-dojo") is not None

        run(scenario())

    def test_scrolling_to_the_top_of_a_long_chat_brings_in_the_earlier_messages(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.answer_with(monkeypatch)
        for number in range(25):
            chat_store.append(
                "from-dojo",
                {"role": "user", "content": f"question {number}.", "ts": 1},
                title="a long one",
            )
            chat_store.append(
                "from-dojo",
                {"role": "assistant", "content": f"answer {number}.", "ts": 2},
            )

        async def scenario() -> None:
            app, _ = make_app(tmp_path, sensai=True)
            async with app.run_test(size=(100, 30)) as pilot:
                await self.enter(pilot, app, "sensai")
                app.query_one(ChatPicker).query_one(Select).value = "from-dojo"
                log = app.query_one("#sensai-log", RichLog)
                await wait_until(
                    pilot,
                    lambda: (
                        "answer 24." in sensai_text(app) and log.is_vertical_scroll_end
                    ),
                )
                assert "question 14." not in sensai_text(app)

                # drawing it again, or over itself, is not scrolling to its top
                await pilot.resize_terminal(90, 30)
                await pilot.pause()
                app._controller.open_sensai_chat("from-dojo")
                await pilot.pause()
                await wait_until(
                    pilot,
                    lambda: (
                        "answer 24." in sensai_text(app) and log.is_vertical_scroll_end
                    ),
                )
                assert "question 14." not in sensai_text(app)

                def row_of(words: str) -> int:
                    """The row of the screen's pane that shows `words`."""
                    y = next(
                        i for i, line in enumerate(log.lines) if words in line.text
                    )
                    return y - round(log.scroll_y)

                log.scroll_to(y=0, animate=False, immediate=True)
                await wait_until(pilot, lambda: "question 5." in sensai_text(app))
                await pilot.pause()
                # what was in view has not moved, and no page past the one asked for came
                assert 0 <= row_of("question 15.") < log.size.height
                assert "question 4." not in sensai_text(app)

                log.scroll_to(y=0, animate=False, immediate=True)
                await wait_until(pilot, lambda: "question 0." in sensai_text(app))
                assert sensai_text(app).index("question 0.") < sensai_text(app).index(
                    "question 24."
                )

        run(scenario())

    def test_what_the_dojo_says_in_the_open_chat_shows_on_coming_back_to_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.answer_with(monkeypatch)

        def say(question: str, answer: str) -> None:
            for role, content in (("user", question), ("assistant", answer)):
                chat_store.append(
                    "from-dojo",
                    {"role": role, "content": content, "ts": 1},
                    title="one",
                )

        say("one", "first answer.")

        async def scenario() -> None:
            app, _ = make_app(tmp_path, sensai=True)
            async with app.run_test(size=(100, 30)) as pilot:
                await self.enter(pilot, app, "sensai")
                app.query_one(ChatPicker).query_one(Select).value = "from-dojo"
                await wait_until(pilot, lambda: "first answer." in sensai_text(app))

                say("two", "second answer.")
                app.post_message(events.AppFocus())
                await wait_until(pilot, lambda: "second answer." in sensai_text(app))
                assert sensai_text(app).count("first answer.") == 1

                # and with another pane showing meanwhile
                await self.enter(pilot, app, "log")
                say("three", "third answer.")
                await self.enter(pilot, app, "sensai")
                await wait_until(pilot, lambda: "third answer." in sensai_text(app))

        run(scenario())

    def test_the_picker_keeps_its_widget_as_its_list_changes(
        self, tmp_path: Path
    ) -> None:
        async def scenario() -> None:
            app, _ = make_app(tmp_path, sensai=True)
            async with app.run_test(size=(140, 30)) as pilot:
                await app.run_action("show_pane('sensai')")
                await pilot.pause()
                picker = app.query_one(ChatPicker)
                select = picker.query_one(Select)
                for age in ("1m ago", "2m ago"):
                    picker.show((("New chat", ""), (f"{age}    why?", "a")), "a")
                    await pilot.pause()
                    # a `Select` taken down while it mounts brings the app down, so there is only ever the one
                    assert picker.query_one(Select) is select
                    assert age in str(select.query_one("#label", Static).content)

        run(scenario())

    def test_the_chosen_chat_can_be_renamed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.answer_with(monkeypatch)
        title = "a title far too long for the picker to show the whole of it, " * 2
        chat_store.append(
            "from-dojo",
            {"role": "user", "content": "why?", "ts": chat_store.now_ms()},
            title=title,
        )

        def kept() -> str:
            chat = chat_store.get("from-dojo")
            assert chat is not None
            return chat.title

        async def scenario() -> None:
            app, _ = make_app(tmp_path, sensai=True)
            async with app.run_test(size=(140, 30)) as pilot:
                await self.enter(pilot, app, "sensai")
                picker = app.query_one(ChatPicker)
                await wait_until(pilot, lambda: len(picker.choices) == 2)
                # a chat with nothing said in it has no title to change
                assert not picker.query_one("Button.rename").display

                picker.query_one(Select).value = "from-dojo"
                await wait_until(pilot, lambda: "why?" in sensai_text(app))
                await pilot.click("ChatPicker Button.rename")
                editor = picker.query_one(FieldEditor)
                await wait_until(pilot, lambda: editor.has_focus)
                # the whole of it, which the picker's choice cuts short
                assert editor.value == title
                assert picker.is_open
                assert not picker.query_one("Button.rename").display

                await pilot.press("escape")
                await pilot.pause()
                assert not picker.is_open
                assert kept() == title

                await pilot.click("ChatPicker Button.rename")
                await wait_until(pilot, lambda: editor.has_focus)
                editor.value = "  Why trial 3 [b] failed  "
                await pilot.press("enter")
                await wait_until(
                    pilot,
                    lambda: "Why trial 3 [b] failed" in picker.choices[1][0],
                )
                assert kept() == "Why trial 3 [b] failed"
                assert picker.chosen == "from-dojo"
                assert app.query_one(CommandInput).has_focus

        run(scenario())

    def test_the_chat_picker_takes_up_a_chat_once_something_is_said_in_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        release = threading.Event()
        self.answer_with(monkeypatch, release)

        async def scenario() -> None:
            app, _ = make_app(tmp_path, sensai=True)
            async with app.run_test(size=(140, 30)) as pilot:
                await self.enter(pilot, app, "sensai how do I pause?")
                picker = app.query_one(ChatPicker)
                await wait_until(pilot, lambda: picker.locked)
                assert picker.query_one(Select).disabled

                release.set()
                await wait_until(pilot, lambda: picker.chosen != "")
                assert not picker.query_one(Select).disabled
                assert picker.choices[1][0] == "Just now  how do I pause?"
                assert picker.choices[1][1] == picker.chosen

        run(scenario())

    def test_with_sensai_off_its_pane_says_how_to_turn_it_on(
        self, tmp_path: Path
    ) -> None:
        async def scenario() -> None:
            app, _ = make_app(tmp_path, sensai=False)
            async with app.run_test(size=(140, 30)) as pilot:
                await self.enter(pilot, app, "sensai")
                await wait_until(pilot, lambda: "SensAI is off" in sensai_text(app))
                assert "sensai.enabled true" in sensai_text(app)

        run(scenario())


class TestRevealStep:
    """How fast the answer SensAI is writing is shown."""

    def test_a_tenth_of_what_waits_and_at_least_one_character(self) -> None:
        assert tui_module.reveal_step(1) == 1
        assert tui_module.reveal_step(9) == 1
        assert tui_module.reveal_step(25) == 3
        assert tui_module.reveal_step(1_000) == 100

    def test_a_burst_of_any_size_is_written_out_in_about_a_second(self) -> None:
        for burst in (300, 3_000):
            left, ticks = burst, 0
            while left:
                left -= tui_module.reveal_step(left)
                ticks += 1
            assert 0.5 < ticks * tui_module.REVEAL_SECONDS < 2.5


class TestTheContextGauge:
    """The bottom edge of SensAI's pane says how full the context window is, and its `compact` summarizes the conversation."""

    def test_the_share_is_written_with_a_decimal_only_while_it_is_small(self) -> None:
        assert tui_module.percent_label(0.0) == "0%"
        assert tui_module.percent_label(0.034) == "3.4%"
        assert tui_module.percent_label(0.567) == "57%"

    def test_a_guessed_window_is_marked_and_compact_is_a_link(self) -> None:
        subtitle = tui_module.context_subtitle(0.12, estimated=True)

        assert Content.from_markup(subtitle).plain == "context ~12% · compact"
        assert "@click=app.compact_sensai" in subtitle
        assert Content.from_markup(tui_module.context_subtitle(None)).plain == "compact"

    def test_the_gauge_starts_empty_and_follows_the_answers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        TestTheSensAIPane.answer_with(monkeypatch)

        async def scenario() -> None:
            app, _ = make_app(tmp_path, sensai=True)
            async with app.run_test(size=(140, 30)) as pilot:
                sensai = app.query_one("#sensai-pane")
                # nothing is measured until SensAI has answered
                assert (
                    Content.from_markup(str(sensai.border_subtitle)).plain == "compact"
                )

                await TestTheSensAIPane.enter(pilot, app, "sensai how do I pause?")
                await wait_until(
                    pilot,
                    lambda: (
                        Content.from_markup(str(sensai.border_subtitle)).plain
                        == "context 34% · compact"
                    ),
                )

        run(scenario())

    def test_compact_asks_for_a_summary(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def scenario() -> None:
            backend = FakeBackend()
            session = FakeSession()
            controller = ReloadedController(session, backend, watch_path=tmp_path)
            submitted: list[str] = []
            monkeypatch.setattr(controller, "submit", submitted.append)
            app = ReloadedApp(controller, backend, rain_seconds=0.0, sensai=True)
            async with app.run_test(size=(140, 30)):
                await app.run_action("compact_sensai")

                assert submitted == ["sensai compact"]
                assert app.focused is app.query_one(CommandInput)

        run(scenario())


class TestTheArgumentsPane:
    """The Args pane lists the arguments the generator and the runtime are passed, and adds, edits, and removes them."""

    @staticmethod
    def rows(app: ReloadedApp) -> list[tuple[str, str, str]]:
        """Each row's name, value, and type, as shown."""
        return [
            (
                str(row.query_one(".col-name", Static).render()),
                str(row.query_one(".shown", Static).render()),
                str(row.query_one(".col-type", Static).render()),
            )
            for row in app.query(ArgumentRow)
        ]

    @staticmethod
    async def show(pilot: Pilot[None], app: ReloadedApp) -> None:
        app.query_one(CommandInput).value = "args"
        await pilot.press("enter")
        await wait_until(pilot, lambda: shown_pane(app) == "args-pane")

    @pytest.mark.parametrize(
        ("line", "command"),
        [
            ("mode=1", "kwarg mode=1"),
            (" gain = 2 ", "kwarg gain = 2"),
            ("seed=3", "kwarg seed=3"),
            ("1.5", "arg 1.5"),
            ("'a=b'", "arg 'a=b'"),
            ("fast mode", "arg fast mode"),
            ("gen", "gen"),
            ("seed 3", "seed 3"),
            ("kwarg mode=1", "kwarg mode=1"),
            # a typo of a command is answered as one, and a short word is a value
            ("trail 3", "trail 3"),
            ("low", "arg low"),
        ],
    )
    def test_a_line_typed_in_the_pane_adds_an_argument_unless_it_is_a_command(
        self, line: str, command: str
    ) -> None:
        assert argument_command(line) == command

    def test_a_value_is_colored_piece_by_piece_by_its_type(self) -> None:
        argument = ArgumentView.of("gains", ["a", 1, None])
        text = render_value(argument.value, argument.tokens)

        assert text.plain == "['a', 1, None]"
        colored = {text.plain[span.start : span.end]: span.style for span in text.spans}
        assert colored == {
            "[": VALUE_STYLES["punct"],
            "'a'": VALUE_STYLES["string"],
            ", ": VALUE_STYLES["punct"],
            "1": VALUE_STYLES["number"],
            "None": VALUE_STYLES["atom"],
            "]": VALUE_STYLES["punct"],
        }
        assert len(set(VALUE_STYLES.values())) == len(VALUE_STYLES)

    def test_tab_comes_back_to_the_log_after_the_last_pane(self) -> None:
        assert [
            next_pane("log"),
            next_pane("sensai"),
            next_pane("functions"),
            next_pane("args"),
            next_pane("values"),
            next_pane("requirements"),
        ] == [
            "sensai",
            "functions",
            "args",
            "values",
            "requirements",
            "log",
        ]
        assert pane_named("nonsense") == "log"

    def test_typed_arguments_are_listed_with_the_type_they_were_read_as(
        self, tmp_path: Path
    ) -> None:
        app, session = make_app(tmp_path, FakeSession(args=[1.5]))

        async def scenario() -> None:
            async with app.run_test(size=(140, 30)) as pilot:
                await self.show(pilot, app)
                command = app.query_one(CommandInput)
                assert app.query_one("#command-box").border_title == "Add argument"
                assert hint_text(app) == "Type name=value, or a value, to add it."
                await wait_until(
                    pilot, lambda: self.rows(app) == [("args[0]", "1.5", "float")]
                )

                # the hint says what the line will be read as before it is added
                command.value = "gains=[1, 2.5]"
                await wait_until(
                    pilot,
                    lambda: (
                        "Adds gains = [1, 2.5] (list[int | float])." in hint_text(app)
                    ),
                )
                await pilot.press("enter")
                command.value = "'true'"
                await pilot.press("enter")
                await wait_until(pilot, lambda: len(self.rows(app)) == 3)
                assert self.rows(app) == [
                    ("args[0]", "1.5", "float"),
                    ("args[1]", "'true'", "str"),
                    ("gains", "[1, 2.5]", "list[int | float]"),
                ]
                assert session.args == [1.5, "true"]
                assert session.kwargs == {"gains": [1, 2.5]}

                # a command still runs, and an empty line does nothing
                command.value = "gen"
                await pilot.press("enter")
                await wait_until(pilot, lambda: session.calls == [False])
                await pilot.press("enter")
                await pilot.pause(0.2)
                assert session.calls == [False]
                assert session.args == [1.5, "true"]

        run(scenario())

    def test_a_click_on_a_value_edits_it_and_one_on_the_cross_removes_it(
        self, tmp_path: Path
    ) -> None:
        app, session = make_app(
            tmp_path, FakeSession(args=["a", "b"], kwargs={"gain": 1})
        )

        async def scenario() -> None:
            async with app.run_test(size=(140, 30)) as pilot:
                await self.show(pilot, app)
                await wait_until(pilot, lambda: len(self.rows(app)) == 3)

                value = list(app.query(ArgumentValue))[2]
                await pilot.click(value)
                assert value.has_class("-editing")
                editor = value.query_one(FieldEditor)
                assert editor.value == "1"
                editor.value = "2.5"
                await pilot.press("enter")
                await wait_until(pilot, lambda: session.kwargs == {"gain": 2.5})
                await wait_until(
                    pilot, lambda: ("gain", "2.5", "float") in self.rows(app)
                )
                assert app.focused is app.query_one(CommandInput)

                # Esc drops an edit
                value = app.query(ArgumentValue).first()
                await pilot.click(value)
                value.query_one(FieldEditor).value = "changed"
                await pilot.press("escape")
                assert not value.has_class("-editing")
                assert session.args == ["a", "b"]

                # the ones after a removed positional argument move up
                await pilot.click(app.query(ArgumentRow).first().query_one(Button))
                await wait_until(pilot, lambda: session.args == ["b"])
                await wait_until(
                    pilot,
                    lambda: (
                        self.rows(app)
                        == [("args[0]", "'b'", "str"), ("gain", "2.5", "float")]
                    ),
                )
                assert app.focused is app.query_one(CommandInput)

        run(scenario())

    def test_the_rows_are_locked_while_a_run_goes(self, tmp_path: Path) -> None:
        app, session = make_app(
            tmp_path, FakeSession(behavior=SteppingRuntime(), args=["a"])
        )

        async def scenario() -> None:
            async with app.run_test(size=(140, 30)) as pilot:
                await self.show(pilot, app)
                pane = app.query_one(ArgumentsPane)
                await wait_until(pilot, lambda: len(self.rows(app)) == 1)

                await pilot.press("f3")
                await wait_until(pilot, lambda: badge_text(app) == "RUNNING")
                await wait_until(pilot, lambda: app.query_one(ArgumentRow).is_disabled)
                assert pane.border_subtitle == "locked until the run ends"
                await pilot.click(app.query_one(ArgumentRow).query_one(Button))
                await pilot.pause(0.1)
                assert session.args == ["a"]

                await pilot.press("escape")
                await wait_until(pilot, lambda: badge_text(app) == "IDLE")
                await wait_until(
                    pilot, lambda: not app.query_one(ArgumentRow).is_disabled
                )
                assert pane.border_subtitle is None

        run(scenario())


class TestTheFunctionsPane:
    """The Functions pane lists the generator, the runtime, and the objective, and changes their paths and removes the runtime and the objective."""

    @staticmethod
    def path_shown(row: FunctionRow) -> str:
        """The path an editable row shows, or the text standing in for it on a row that cannot be edited."""
        editable = list(row.query(".shown").results(Static))
        cell = editable[0] if editable else row.query_one(".col-value", Static)
        return str(cell.render())

    @staticmethod
    def rows(app: ReloadedApp) -> list[tuple[str, str, str]]:
        """Each row's function, path, and note, as shown."""
        return [
            (
                str(row.query_one(".col-name", Static).render()),
                TestTheFunctionsPane.path_shown(row),
                str(row.query_one(".col-type", Static).render()),
            )
            for row in app.query(FunctionRow)
        ]

    @staticmethod
    def readout(app: ReloadedApp) -> str:
        subtitle = app.query_one("#command-box").border_subtitle
        return "" if subtitle is None else Content.from_markup(str(subtitle)).plain

    @staticmethod
    async def show(pilot: Pilot[None], app: ReloadedApp) -> None:
        app.query_one(CommandInput).value = "functions"
        await pilot.press("enter")
        await wait_until(pilot, lambda: shown_pane(app) == "functions-pane")

    @pytest.mark.parametrize(
        ("line", "command"),
        [
            ("runtime=sim.other", "function runtime sim.other"),
            (" Objective = Sim.Score ", "function Objective Sim.Score"),
            ("generator=sim.new", "function generator sim.new"),
            ("runtime sim.other", "function runtime sim.other"),
            ("runtime none", "function runtime none"),
            ("runtime=none", "function runtime none"),
            # a name alone is for `function` to answer, except `runtime`, which is also the run command
            ("generator", "function generator"),
            ("objective", "function objective"),
            ("runtime", "runtime"),
            ("gen", "gen"),
            ("seed 3", "seed 3"),
            ("function runtime sim.other", "function runtime sim.other"),
            ("trail 3", "trail 3"),
            ("sim.other", "function sim.other"),
        ],
    )
    def test_a_line_typed_in_the_pane_sets_a_function_unless_it_is_a_command(
        self, line: str, command: str
    ) -> None:
        assert functions_command(line) == command

    def test_each_function_is_listed_with_its_path_and_what_it_does(
        self, tmp_path: Path
    ) -> None:
        app, _ = make_app(tmp_path, FakeSession(objective="sim.score"))

        async def scenario() -> None:
            async with app.run_test(size=(140, 30)) as pilot:
                await self.show(pilot, app)
                assert app.query_one("#command-box").border_title == "Set a function"
                assert hint_text(app) == "Type runtime=sim.runtime to set a function."
                await wait_until(pilot, lambda: len(self.rows(app)) == 3)
                assert self.rows(app) == [
                    ("generator", "sim.generate", "builds the model"),
                    ("runtime", "sim.runtime", "runs the model"),
                    ("objective", "sim.score", "scores each run"),
                ]

        run(scenario())

    def test_a_function_the_session_does_not_have_reads_none_and_has_nothing_to_remove(
        self, tmp_path: Path
    ) -> None:
        app, _ = make_app(tmp_path, FakeSession(runtime=None))

        async def scenario() -> None:
            async with app.run_test(size=(140, 30)) as pilot:
                await self.show(pilot, app)
                await wait_until(pilot, lambda: len(self.rows(app)) == 3)
                assert [row[1] for row in self.rows(app)] == [
                    "sim.generate",
                    "none",
                    "none",
                ]
                # only a set runtime or objective has a button to remove it
                assert [bool(row.query(Button)) for row in app.query(FunctionRow)] == [
                    False,
                    False,
                    False,
                ]

        run(scenario())

    def test_a_typed_line_sets_a_function_and_the_run_button_follows_the_runtime(
        self, tmp_path: Path
    ) -> None:
        app, session = make_app(tmp_path, FakeSession(runtime=None))

        async def scenario() -> None:
            async with app.run_test(size=(140, 30)) as pilot:
                await self.show(pilot, app)
                command = app.query_one(CommandInput)
                run_button = next(
                    b for b in app.query(ControlButton) if b.command == "run"
                )
                assert run_button.disabled

                # the hint says what the line will do before it is entered
                command.value = "runtime=sim.runtime"
                await wait_until(
                    pilot,
                    lambda: "Sets the runtime to sim.runtime." in hint_text(app),
                )
                await pilot.press("enter")
                await wait_until(pilot, lambda: session.runtime == "sim.runtime")
                await wait_until(
                    pilot,
                    lambda: self.rows(app)[1][1] == "sim.runtime",
                )
                await wait_until(pilot, lambda: not run_button.disabled)

                # a command still runs, and an empty line does nothing
                command.value = "gen"
                await pilot.press("enter")
                await wait_until(pilot, lambda: session.calls == [False])
                await pilot.press("enter")
                await pilot.pause(0.2)
                assert session.calls == [False]

        run(scenario())

    def test_a_path_that_does_not_load_is_refused_and_the_row_is_unchanged(
        self, tmp_path: Path
    ) -> None:
        app, session = make_app(
            tmp_path, FakeSession(function_error="Failed to import `sim.missing`")
        )

        async def scenario() -> None:
            async with app.run_test(size=(140, 30)) as pilot:
                await self.show(pilot, app)
                app.query_one(CommandInput).value = "runtime=sim.missing"
                await pilot.press("enter")
                await wait_until(
                    pilot,
                    lambda: (
                        "The runtime was not changed. Failed to import `sim.missing`"
                        in self.readout(app)
                    ),
                )
                assert session.runtime == "sim.runtime"
                assert self.rows(app)[1][1] == "sim.runtime"

        run(scenario())

    def test_a_click_on_a_path_edits_it_and_one_on_the_cross_removes_the_function(
        self, tmp_path: Path
    ) -> None:
        app, session = make_app(tmp_path, FakeSession(objective="sim.score"))

        async def scenario() -> None:
            async with app.run_test(size=(140, 30)) as pilot:
                await self.show(pilot, app)
                await wait_until(pilot, lambda: len(self.rows(app)) == 3)

                path = list(app.query(FunctionPath))[1]
                await pilot.click(path)
                assert path.has_class("-editing")
                editor = path.query_one(FieldEditor)
                assert editor.value == "sim.runtime"
                editor.value = "sim.fast_runtime"
                await pilot.press("enter")
                await wait_until(pilot, lambda: session.runtime == "sim.fast_runtime")
                await wait_until(
                    pilot, lambda: self.rows(app)[1][1] == "sim.fast_runtime"
                )
                assert app.focused is app.query_one(CommandInput)

                # Esc drops an edit
                path = app.query(FunctionPath).first()
                await pilot.click(path)
                path.query_one(FieldEditor).value = "changed"
                await pilot.press("escape")
                assert not path.has_class("-editing")
                assert session.generator == "sim.generate"

                # the generator has no cross, and the runtime and the objective do
                rows = list(app.query(FunctionRow))
                assert not rows[0].query(Button)
                await pilot.click(rows[2].query_one(Button))
                await wait_until(pilot, lambda: session.objective is None)
                await wait_until(pilot, lambda: self.rows(app)[2][1] == "none")
                await pilot.click(list(app.query(FunctionRow))[1].query_one(Button))
                await wait_until(pilot, lambda: session.runtime is None)
                await wait_until(pilot, lambda: self.rows(app)[1][1] == "none")
                assert app.focused is app.query_one(CommandInput)

        run(scenario())

    def test_a_function_path_is_checked_and_completed_as_it_is_typed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "sim.py").write_text(
            "def generate():\n    pass\n\n\ndef gentle():\n    pass\n"
        )
        monkeypatch.chdir(tmp_path)
        app, session = make_app(tmp_path, FakeSession(objective="sim.score"))

        def check() -> str:
            path = app.query(FunctionPath).first()
            return str(path.query_one(".path-check", Static).render())

        async def scenario() -> None:
            async with app.run_test(size=(140, 30)) as pilot:
                await self.show(pilot, app)
                await wait_until(pilot, lambda: len(self.rows(app)) == 3)

                path = app.query(FunctionPath).first()
                await pilot.click(path)
                editor = path.query_one(CompletingEditor)
                editor.value = "sim.py:generate"
                await wait_until(pilot, lambda: check() == "✓ found")
                editor.value = "sim.py:nope"
                await wait_until(pilot, lambda: check().startswith("✗ no `nope`"))
                editor.value = "missing.py:generate"
                await wait_until(pilot, lambda: check() == "✗ file not found")
                editor.value = ""
                await wait_until(pilot, lambda: check() == "✗ a generator is needed")

                # Tab takes the completion instead of leaving the box
                editor.insert_text_at_cursor("sim.py:gene")
                await wait_until(pilot, lambda: editor._suggestion == "sim.py:generate")
                await pilot.press("tab")
                assert editor.value == "sim.py:generate"
                assert path.has_class("-editing")

                await pilot.press("enter")
                await wait_until(pilot, lambda: session.generator == "sim.py:generate")

        run(scenario())

    def test_a_long_function_path_scrolls_clear_of_the_note_beside_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        folder = tmp_path.joinpath(*["a_long_folder_name"] * 4)
        folder.mkdir(parents=True)
        (folder / "simulation_with_a_long_name.py").write_text("def generate(): ...\n")
        monkeypatch.chdir(tmp_path)
        app, _ = make_app(tmp_path, FakeSession(objective="sim.score"))
        typed = str(folder.relative_to(tmp_path) / "simulation_with_a_long_name.py")

        async def scenario() -> None:
            async with app.run_test(size=(120, 30)) as pilot:
                await self.show(pilot, app)
                await wait_until(pilot, lambda: len(self.rows(app)) == 3)
                path = app.query(FunctionPath).first()
                await pilot.click(path)
                editor = path.query_one(CompletingEditor)
                note = path.query_one(".path-check", Static)
                # the note is short while the path is missing and long once the file is found
                editor.value = typed + "x"
                await wait_until(
                    pilot, lambda: str(note.render()) == "✗ file not found"
                )
                editor.value = typed
                editor.cursor_position = len(typed)
                await wait_until(
                    pilot, lambda: str(note.render()).startswith("✗ add a colon")
                )
                assert len(typed) > editor.region.width

                # the end of what was typed is shown, left of the note, with the cursor on the box's last cell as an input puts it
                def cursor_shown() -> bool:
                    x = editor.cursor_screen_offset.x
                    return editor.region.x <= x <= editor.region.right

                await wait_until(pilot, cursor_shown)
                assert editor.region.right <= note.region.x

        run(scenario())

    def test_a_session_loaded_from_a_saved_config_shows_a_generator_that_cannot_be_edited(
        self, tmp_path: Path
    ) -> None:
        app, _ = make_app(tmp_path, FakeSession(generator=None))

        async def scenario() -> None:
            async with app.run_test(size=(140, 30)) as pilot:
                await self.show(pilot, app)
                await wait_until(pilot, lambda: len(self.rows(app)) == 3)
                assert self.rows(app)[0] == (
                    "generator",
                    "loaded from a saved config",
                    "builds the model",
                )
                assert len(list(app.query(FunctionPath))) == 2

        run(scenario())

    def test_the_rows_are_locked_while_a_run_goes(self, tmp_path: Path) -> None:
        app, session = make_app(tmp_path, FakeSession(behavior=SteppingRuntime()))

        async def scenario() -> None:
            async with app.run_test(size=(140, 30)) as pilot:
                await self.show(pilot, app)
                pane = app.query_one(FunctionsPane)
                await wait_until(pilot, lambda: len(self.rows(app)) == 3)

                await pilot.press("f3")
                await wait_until(pilot, lambda: badge_text(app) == "RUNNING")
                await wait_until(pilot, lambda: app.query_one(FunctionRow).is_disabled)
                assert pane.border_subtitle == "locked until the run ends"
                rows = list(app.query(FunctionRow))
                await pilot.click(rows[1].query_one(Button))
                await pilot.pause(0.1)
                assert session.runtime == "sim.runtime"

                await pilot.press("escape")
                await wait_until(pilot, lambda: badge_text(app) == "IDLE")
                await wait_until(
                    pilot, lambda: not app.query_one(FunctionRow).is_disabled
                )
                assert pane.border_subtitle is None

        run(scenario())


async def show_pane(
    app: ReloadedApp, pilot: Pilot[None], command: str, pane_id: str
) -> None:
    """Types the command that shows a pane, and waits for it."""
    app.query_one(CommandInput).value = command
    await pilot.press("enter")
    await wait_until(pilot, lambda: shown_pane(app) == pane_id)


def a_named_value(
    name: str,
    *values: float,
    category: str = "uncategorized",
    display_name: str | None = None,
    source: str | None = None,
    comment: str = "",
) -> NamedValue[np.ndarray]:
    return NamedValue[np.ndarray](
        name=ValueName(name),
        stored_value=np.array(values),
        category=category,
        display_name=display_name,
        source=source,
        comment=comment,
    )


class TestTheValuesPane:
    """The Values pane lists the last model's named values in a table per category, and pins and unpins them."""

    @staticmethod
    def rows(app: ReloadedApp) -> list[tuple[str, str, str, str, str]]:
        """Each row's pin button, name, value, unit, and origin, as shown."""
        return [
            (
                str(row.query_one(PinToggle).label),
                str(row.query_one(".col-name", Static).render()),
                str(row.query_one(".shown", Static).render()),
                str(row.query_one(".col-unit", Static).render()),
                str(row.query_one(".col-origin", Static).render()),
            )
            for row in app.query(NamedValueRow)
        ]

    @staticmethod
    def headings(app: ReloadedApp) -> list[str]:
        return [str(h.render()) for h in app.query(".category-heading").results(Static)]

    @pytest.mark.parametrize(
        ("line", "command"),
        [
            ("gain=0.3", "pin gain=0.3"),
            ("box 1 mass = 2", "pin box 1 mass = 2"),
            ("gain", "pin gain"),
            ("kwarg a=1", "kwarg a=1"),
            ("gen", "gen"),
            # a typo of a command is answered as one, but a value may be named like one
            ("trail 3", "trail 3"),
            ("trail=3", "pin trail=3"),
        ],
    )
    def test_a_line_typed_in_the_pane_pins_a_value_unless_it_is_a_command(
        self, line: str, command: str
    ) -> None:
        assert values_command(line) == command

    def test_the_pin_button_holds_a_value_and_releases_it(self, tmp_path: Path) -> None:
        session = FakeSession(
            named_values={
                "gain": a_named_value("gain", 0.5),
                "v": a_named_value("v", 1.0, 2.0),
            },
            file_overrides=frozenset({"v"}),
        )
        app, _ = make_app(tmp_path, session)

        def first_row() -> NamedValueRow:
            return app.query(NamedValueRow).first()

        async def scenario() -> None:
            async with app.run_test(size=(140, 30)) as pilot:
                await show_pane(app, pilot, "values", "values-pane")
                assert app.query_one("#command-box").border_title == "Pin a value"
                await wait_until(
                    pilot,
                    lambda: (
                        self.rows(app)
                        == [
                            ("○ pin", "gain", "0.5", "", "drawn"),
                            ("○ pin", "v", "[1.0, 2.0]", "", "overrides file"),
                        ]
                    ),
                )
                pane = app.query_one(ValuesPane)
                assert pane.border_subtitle is None

                # the button pins the value it has, and the row says so
                await pilot.click(first_row().query_one(PinToggle))
                await wait_until(pilot, lambda: "gain" in session.pins)
                await wait_until(
                    pilot,
                    lambda: (
                        self.rows(app)[0] == ("● pinned", "gain", "0.5", "", "pinned")
                    ),
                )
                assert first_row().has_class("-pinned")
                assert pane.border_subtitle == "1 of 2 pinned"
                assert app.focused is app.query_one(CommandInput)

                # and once more lets it be drawn again
                await pilot.click(first_row().query_one(PinToggle))
                await wait_until(pilot, lambda: "gain" not in session.pins)

                command = app.query_one(CommandInput)
                command.value = "gain=0.3"
                await wait_until(pilot, lambda: "Pins gain to 0.3." in hint_text(app))
                await pilot.press("enter")
                await wait_until(pilot, lambda: self.rows(app)[0][2] == "0.3")

                value = app.query(PinValue).last()
                await pilot.click(value)
                value.query_one(FieldEditor).value = "4"
                await pilot.press("enter")
                await wait_until(pilot, lambda: "v" in session.pins)
                assert np.asarray(session.pins["v"].stored_value).tolist() == [4.0, 4.0]

        run(scenario())

    def test_the_overrides_file_is_edited_in_place_and_checked_as_it_is_typed(
        self, tmp_path: Path
    ) -> None:
        good = tmp_path / "good.json"
        good.write_text("{}")
        session = FakeSession(named_values={"gain": a_named_value("gain", 0.5)})
        app, _ = make_app(tmp_path, session)

        def shown() -> str:
            return str(
                app.query_one(OverridesPath).query_one(".shown", Static).render()
            )

        def check() -> str:
            return str(
                app.query_one(OverridesPath).query_one(".path-check", Static).render()
            )

        async def scenario() -> None:
            async with app.run_test(size=(140, 30)) as pilot:
                await show_pane(app, pilot, "values", "values-pane")
                await wait_until(pilot, lambda: shown() == "none")

                await pilot.click(app.query_one(OverridesPath))
                editor = app.query_one(OverridesPath).query_one(FieldEditor)
                editor.value = str(tmp_path / "missing.json")
                await wait_until(pilot, lambda: check() == "✗ not found")
                editor.value = str(tmp_path)
                await wait_until(pilot, lambda: check() == "✗ a folder")
                editor.value = str(good)
                await wait_until(pilot, lambda: check() == "✓ found")

                await pilot.press("enter")
                await wait_until(
                    pilot, lambda: session.overrides_path == good.resolve()
                )
                await wait_until(pilot, lambda: shown() == str(good.resolve()))

        run(scenario())

    def test_the_overrides_path_is_completed_with_tab(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "values.json").write_text("{}")
        monkeypatch.chdir(tmp_path)
        session = FakeSession(named_values={"gain": a_named_value("gain", 0.5)})
        app, _ = make_app(tmp_path, session)

        async def scenario() -> None:
            async with app.run_test(size=(140, 30)) as pilot:
                await show_pane(app, pilot, "values", "values-pane")
                await pilot.click(app.query_one(OverridesPath))
                editor = app.query_one(OverridesPath).query_one(CompletingEditor)
                editor.value = ""
                editor.insert_text_at_cursor("val")
                await wait_until(pilot, lambda: editor._suggestion == "values.json")
                await pilot.press("tab")
                assert editor.value == "values.json"

        run(scenario())

    def test_each_category_is_a_table_that_the_list_beside_them_goes_to(
        self, tmp_path: Path
    ) -> None:
        named = {
            "spare": a_named_value("spare", 1.0),
            **{
                f"m{i}": a_named_value(f"m{i}", float(i), category="Mass Property")
                for i in range(12)
            },
            "k": a_named_value(
                "k",
                100.0,
                category="Spring Parameter",
                display_name="Spring rate",
                source="datasheet",
                comment="nominal",
            ),
        }
        session = FakeSession(named_values=named)
        app, _ = make_app(tmp_path, session)

        def rows_scroll() -> VerticalScroll:
            return app.query_one(ValuesPane).query_one(".pane-scroll", VerticalScroll)

        async def scenario() -> None:
            async with app.run_test(size=(120, 24)) as pilot:
                await show_pane(app, pilot, "values", "values-pane")
                await wait_until(pilot, lambda: len(self.headings(app)) == 3)
                # in the order they first appear, with the uncategorized ones last
                assert self.headings(app) == [
                    "Mass Property  12 values",
                    "Spring Parameter  1 value",
                    "Uncategorized  1 value",
                ]
                details = app.query_one(".value-details", Static)
                assert (
                    str(details.render()) == "Spring rate · source datasheet · nominal"
                )

                links = list(app.query(CategoryLink))
                assert [str(link.render()) for link in links] == [
                    "Mass Property 12",
                    "Spring Parameter 1",
                    "Uncategorized 1",
                ]
                await pilot.click(links[1])
                await wait_until(pilot, lambda: rows_scroll().scroll_y > 0)
                place = rows_scroll().scroll_y
                assert app.focused is app.query_one(CommandInput)

                # a pin rebuilds the tables, and the list stays where it was
                await pilot.click(app.query(PinToggle).last())
                await wait_until(pilot, lambda: "spare" in session.pins)
                await wait_until(
                    pilot,
                    lambda: (
                        "Mass Property 12"
                        in str(app.query(CategoryLink).first().render())
                    ),
                )
                await pilot.pause(0.1)
                assert rows_scroll().scroll_y == place
                assert (
                    str(app.query(CategoryLink).last().render()) == "Uncategorized 1 ●"
                )

        run(scenario())

    def test_one_category_needs_no_list_to_go_to(self, tmp_path: Path) -> None:
        session = FakeSession(named_values={"gain": a_named_value("gain", 0.5)})
        app, _ = make_app(tmp_path, session)

        async def scenario() -> None:
            async with app.run_test(size=(140, 30)) as pilot:
                await show_pane(app, pilot, "values", "values-pane")
                await wait_until(pilot, lambda: len(self.rows(app)) == 1)
                assert not app.query(CategoryLink)

        run(scenario())

    def test_a_saved_configs_values_are_locked(self, tmp_path: Path) -> None:
        session = FakeSession(
            generator=None, named_values={"gain": a_named_value("gain", 0.5)}
        )
        app, _ = make_app(tmp_path, session)

        async def scenario() -> None:
            async with app.run_test(size=(140, 30)) as pilot:
                await show_pane(app, pilot, "values", "values-pane")
                await wait_until(pilot, lambda: len(self.rows(app)) == 1)
                assert app.query_one(NamedValueRow).is_disabled
                assert (
                    app.query_one(ValuesPane).border_subtitle
                    == "a saved config's values are fixed"
                )

        run(scenario())


def requirements_text(app: ReloadedApp, table: str = "#requirements-table") -> str:
    console = Console(width=120, record=True, file=io.StringIO())
    console.print(app.query_one(table, Static).content)
    return console.export_text()


class TestTheRequirementsPane:
    """The Requirements pane shows where each requirement stands while a run goes, and the verdicts once it ends."""

    @staticmethod
    def a_view(verdict: RequirementVerdict) -> RequirementView:
        return RequirementView("r", "every step", verdict, None, "")

    @pytest.mark.parametrize(
        ("verdicts", "mark"),
        [
            ((), None),
            (("waiting", "at end"), None),
            (("passing", "undecided"), None),
            # one passed is not all of them
            (("passed", "passing"), None),
            (("passed", "passed"), True),
            # a live failure is final, so it shows before the others are decided
            (("failed", "waiting"), False),
            (("passed", "failed"), False),
        ],
    )
    def test_the_title_marks_whether_they_passed_once_that_is_decided(
        self, verdicts: tuple[RequirementVerdict, ...], mark: bool | None
    ) -> None:
        assert requirements_mark(self.a_view(v) for v in verdicts) is mark
        title = Content.from_markup(
            tui_module.pane_title("log", requirements=mark)
        ).plain
        ending = {None: "Requirements", True: "Requirements ✓", False: "Requirements ✗"}
        assert title.endswith(ending[mark])

    @pytest.mark.parametrize(
        ("label", "unread", "mark"),
        [
            ("Requirements ✗", False, False),
            ("Requirements ✓", False, True),
            ("SensAI •", True, None),
        ],
    )
    def test_a_name_and_its_mark_are_one_piece_so_they_hover_as_one_button(
        self, label: str, unread: bool, mark: bool | None
    ) -> None:
        content = Content.from_markup(
            tui_module.pane_title("log", unread=unread, requirements=mark)
        )
        start = content.plain.index(label)
        end = start + len(label)
        touching = [
            span for span in content.spans if span.start < end and span.end > start
        ]
        assert touching
        assert all(span.start <= start and span.end >= end for span in touching)

    def test_the_mark_follows_a_run_from_any_pane(self, tmp_path: Path) -> None:
        advance = threading.Event()
        finish = threading.Event()

        def failing(s: FakeSession) -> None:
            s.live_requirements = [
                rt.RequirementState("upright", 10, True, "ok", 0.5, False, None)
            ]
            advance.wait(5)
            s.live_requirements = [
                rt.RequirementState("upright", 10, False, "fell", 0.75, True, 0.75)
            ]
            finish.wait(5)
            s.requirement_results = [
                RequirementResult(name="upright", passed=False, message="fell")
            ]

        def passing(s: FakeSession) -> None:
            s.requirement_results = [
                RequirementResult(name="upright", passed=True, message="ok")
            ]

        session = FakeSession(generation_behavior=failing)
        app, _ = make_app(tmp_path, session)

        async def scenario() -> None:
            async with app.run_test(size=(140, 30)) as pilot:
                await pilot.press("f2")
                await wait_until(pilot, lambda: badge_text(app) == "RUNNING")
                await pilot.pause(0.4)
                # passing so far is not passed, so no mark yet
                assert pane_title_text(app).endswith("Requirements")

                advance.set()
                await wait_until(
                    pilot, lambda: pane_title_text(app).endswith("Requirements ✗")
                )
                assert badge_text(app) == "RUNNING"
                assert shown_pane(app) == "log"

                finish.set()
                await wait_until(pilot, lambda: badge_text(app) == "IDLE")
                assert pane_title_text(app).endswith("Requirements ✗")

                session.generation_behavior = passing
                await pilot.press("f2")
                await wait_until(
                    pilot, lambda: pane_title_text(app).endswith("Requirements ✓")
                )

        run(scenario())

    def test_the_table_has_a_row_per_requirement_and_reads_brackets_as_text(
        self,
    ) -> None:
        console = Console(width=120, record=True, file=io.StringIO())
        console.print(
            render_requirements(
                (
                    RequirementView(
                        "upright", "every 10 steps", "failed", 0.25, "tilt [bold] 40"
                    ),
                    RequirementView("arrives", "end of run", "at end", None, ""),
                )
            )
        )
        text = console.export_text()

        assert "upright" in text and "every 10 steps" in text and "t=0.250" in text
        assert "tilt [bold] 40" in text
        assert "arrives" in text and "at end" in text

    def test_metrics_are_listed_once_a_run_ends(self, tmp_path: Path) -> None:
        def measured(s: FakeSession) -> None:
            s.metric_results = [
                MetricResult(name="peak", value=13.0, upper=12.0, message="[too] high"),
                MetricResult(name="settle", value=1.5),
            ]

        session = FakeSession(generation_behavior=measured)
        app, _ = make_app(tmp_path, session)

        async def scenario() -> None:
            async with app.run_test(size=(140, 30)) as pilot:
                await show_pane(app, pilot, "requirements", "requirements-pane")
                metrics = app.query_one("#metrics-table", Static)
                assert not metrics.display

                await pilot.press("f2")
                await wait_until(pilot, lambda: metrics.display)
                text = requirements_text(app, "#metrics-table")
                for shown in ("peak", "13", "must be <= 12", "[too] high", "settle"):
                    assert shown in text
                # metrics alone are not headed by there being no requirements
                assert not app.query_one("#requirements-table").display

        run(scenario())

    def test_it_follows_a_run_live_and_shows_the_verdicts_once_it_ends(
        self, tmp_path: Path
    ) -> None:
        advance = threading.Event()
        finish = threading.Event()

        def running(s: FakeSession) -> None:
            s.live_requirements = [
                rt.RequirementState("upright", 10, True, "ok", 0.5, False, None)
            ]
            advance.wait(5)
            s.live_requirements = [
                rt.RequirementState("upright", 10, False, "fell", 0.75, True, 0.75)
            ]
            finish.wait(5)
            s.requirement_results = [
                RequirementResult(
                    name="upright", passed=False, message="fell", every=10
                )
            ]

        session = FakeSession(generation_behavior=running)
        app, _ = make_app(tmp_path, session)

        async def scenario() -> None:
            async with app.run_test(size=(140, 30)) as pilot:
                await show_pane(app, pilot, "requirements", "requirements-pane")
                assert "No requirements yet" in requirements_text(app)
                assert app.query_one("#command-box").border_title == "Command"

                await pilot.press("f2")
                await wait_until(pilot, lambda: "passing" in requirements_text(app))
                assert app.query_one(RequirementsPane).border_subtitle == "live"

                # each check can change it without an event, so the pane redraws itself
                advance.set()
                await wait_until(pilot, lambda: "failed" in requirements_text(app))
                assert badge_text(app) == "RUNNING"

                finish.set()
                await wait_until(pilot, lambda: badge_text(app) == "IDLE")
                assert "fell" in requirements_text(app)
                assert app.query_one(RequirementsPane).border_subtitle is None
                summary = str(app.query_one("#log", RichLog).border_subtitle)
                assert "requirements failed" in summary

        run(scenario())


def test_the_run_summary_shows_the_score(tmp_path: Path) -> None:
    def scored(s: FakeSession) -> None:
        s.objective_score = 0.125

    app, _ = make_app(tmp_path, FakeSession(behavior=scored))

    async def scenario() -> None:
        async with app.run_test(size=(140, 30)) as pilot:
            await pilot.press("f3")
            log = app.query_one("#log", RichLog)
            await wait_until(pilot, lambda: "score" in str(log.border_subtitle))
            assert "0.125" in str(log.border_subtitle)
            assert "Score 0.125" in log_text(app)

    run(scenario())


class TestTheProblemReadout:
    """A command that was not understood or not carried out says so under the command line, whichever pane shows."""

    @staticmethod
    def readout(app: ReloadedApp) -> str:
        subtitle = app.query_one("#command-box").border_subtitle
        return "" if subtitle is None else Content.from_markup(str(subtitle)).plain

    def test_a_typo_on_another_pane_says_what_was_meant_until_the_next_command(
        self, tmp_path: Path
    ) -> None:
        session = FakeSession(named_values={"gain": a_named_value("gain", 0.5)})
        app, _ = make_app(tmp_path, session)

        async def scenario() -> None:
            async with app.run_test(size=(140, 30)) as pilot:
                await show_pane(app, pilot, "values", "values-pane")
                command = app.query_one(CommandInput)
                command.value = "trail 3"
                await wait_until(
                    pilot, lambda: "Did you mean trial 3?" in hint_text(app)
                )
                await pilot.press("enter")
                await wait_until(
                    pilot,
                    lambda: (
                        self.readout(app)
                        == "✗ Unknown command: 'trail 3'. Did you mean trial 3?"
                    ),
                )
                assert session.pins == {}
                assert shown_pane(app) == "values-pane"

                command.value = "trial 3"
                await pilot.press("enter")
                await wait_until(pilot, lambda: session.trial_num == 3)
                assert self.readout(app) == ""

        run(scenario())

    def test_a_refused_command_says_so_and_the_readout_goes_on_its_own(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(tui_module, "PROBLEM_SECONDS", 0.2)
        app, session = make_app(tmp_path, FakeSession(seed=1))

        async def scenario() -> None:
            async with app.run_test(size=(140, 30)) as pilot:
                await show_pane(app, pilot, "args", "args-pane")
                app.query_one(CommandInput).value = "seed abc"
                await pilot.press("enter")
                await wait_until(
                    pilot, lambda: self.readout(app).startswith("✗ Invalid seed.")
                )
                assert session.seed == 1
                await wait_until(pilot, lambda: self.readout(app) == "")

        run(scenario())


class TestTheDescriptionsScroll:
    """What a pane is for is the top of its scrolled list, so a user who knows the pane can scroll it away."""

    @pytest.mark.parametrize(
        ("command", "pane_id"),
        [
            ("functions", "functions-pane"),
            ("args", "args-pane"),
            ("values", "values-pane"),
            ("requirements", "requirements-pane"),
        ],
    )
    def test_each_panes_description_is_the_top_of_its_list(
        self, tmp_path: Path, command: str, pane_id: str
    ) -> None:
        session = FakeSession(
            args=[1], named_values={"gain": a_named_value("gain", 0.5)}
        )
        app, _ = make_app(tmp_path, session)

        async def scenario() -> None:
            async with app.run_test(size=(140, 30)) as pilot:
                await show_pane(app, pilot, command, pane_id)
                pane = app.query_one(f"#{pane_id}")
                scroll = pane.query_one(".pane-scroll", VerticalScroll)
                assert scroll.children[0] is pane.query_one(".table-help")

        run(scenario())

    def test_a_scrolled_away_description_stays_away_when_the_rows_change(
        self, tmp_path: Path
    ) -> None:
        app, session = make_app(tmp_path, FakeSession(args=list(range(40))))

        def scroll() -> VerticalScroll:
            return app.query_one(ArgumentsPane).query_one(
                ".pane-scroll", VerticalScroll
            )

        async def scenario() -> None:
            async with app.run_test(size=(120, 24)) as pilot:
                await show_pane(app, pilot, "args", "args-pane")
                await wait_until(pilot, lambda: len(app.query(ArgumentRow)) == 40)
                intro = app.query_one(ArgumentsPane).query_one(".table-help")
                scroll().scroll_to(y=intro.outer_size.height + 2, animate=False)
                await pilot.pause(0.1)
                place = scroll().scroll_y
                assert place > intro.outer_size.height

                # a row near the top, which is in view
                await pilot.click(list(app.query(ArgumentRow))[5].query_one(Button))
                await wait_until(pilot, lambda: len(session.args) == 39)
                await wait_until(pilot, lambda: len(app.query(ArgumentRow)) == 39)
                await pilot.pause(0.1)
                assert scroll().scroll_y == place

        run(scenario())


@dataclass
class OfferStandIn:
    """Stands in for what answering the indexing offer does, and for an indexing process."""

    exit_code: int = 0
    accepted: int = 0
    stopped: int = 0
    waited: int = 0

    def accept(self, offer: IndexOffer) -> "OfferStandIn":
        self.accepted += 1
        return self

    def stop(self) -> None:
        self.stopped += 1

    def wait(self) -> int:
        self.waited += 1
        return self.exit_code


@pytest.mark.parametrize("exit_code", [0, 1])
def test_indexing_at_launch_speaks_up_only_when_it_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exit_code: int
) -> None:
    process = OfferStandIn(exit_code=exit_code)
    monkeypatch.setattr(tui_module, "index_if_stale", lambda: process)
    monkeypatch.setattr(tui_module, "index_offer", lambda: None)
    monkeypatch.setattr(tui_module, "indexing_progress", lambda: None)
    app, _ = make_app(tmp_path, search_index=True)
    said: list[str] = []
    monkeypatch.setattr(app, "notify", lambda message, **_: said.append(str(message)))

    async def scenario() -> None:
        async with app.run_test(size=(140, 30)) as pilot:
            await wait_until(pilot, lambda: process.waited == 1)
            await pilot.pause(0.1)

    run(scenario())

    assert [message.split(" See ")[0] for message in said] == (
        ["Indexing failed."] if exit_code else []
    )


class TestTheIndexingOffer:
    @pytest.fixture
    def stand_in(self, monkeypatch: pytest.MonkeyPatch) -> OfferStandIn:
        stand_in = OfferStandIn()
        offer = IndexOffer(
            model=SearchModel.GRANITE,
            title="Turn on RAG search?",
            message="It runs in the background.",
        )
        monkeypatch.setattr(tui_module, "index_if_stale", lambda: None)
        monkeypatch.setattr(tui_module, "index_offer", lambda: offer)
        monkeypatch.setattr(tui_module, "accept_offer", stand_in.accept)
        monkeypatch.setattr(tui_module, "stop_offering", stand_in.stop)
        monkeypatch.setattr(tui_module, "indexing_progress", lambda: None)
        return stand_in

    def answer(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        keys: tuple[str, ...],
        notices: int,
    ) -> list[str]:
        """Answers the offer with `keys` and returns the first `notices` things the app then says."""
        app, _ = make_app(tmp_path, search_index=True)
        said: list[str] = []
        monkeypatch.setattr(
            app, "notify", lambda message, **_: said.append(str(message))
        )

        async def scenario() -> None:
            async with app.run_test(size=(140, 30)) as pilot:
                await wait_until(
                    pilot, lambda: isinstance(app.screen, IndexOfferScreen)
                )
                await pilot.press(*keys)
                await wait_until(
                    pilot,
                    lambda: (
                        not isinstance(app.screen, IndexOfferScreen)
                        and len(said) >= notices
                    ),
                )

        run(scenario())
        return said

    @pytest.mark.parametrize("key", ["enter", "escape"])
    def test_a_stray_key_starts_nothing(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        stand_in: OfferStandIn,
        key: str,
    ) -> None:
        said = self.answer(tmp_path, monkeypatch, (key,), 0)

        assert (said, stand_in.accepted, stand_in.stopped) == ([], 0, 0)

    @pytest.mark.parametrize(
        ("exit_code", "outcome"),
        [(0, "The search index is ready."), (1, "Indexing failed.")],
    )
    def test_a_yes_indexes_and_says_how_it_went(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        stand_in: OfferStandIn,
        exit_code: int,
        outcome: str,
    ) -> None:
        stand_in.exit_code = exit_code

        said = self.answer(tmp_path, monkeypatch, ("tab", "enter"), 2)

        assert stand_in.accepted == 1
        assert said[0] == "Indexing in the background."
        assert said[1].startswith(outcome)

    def test_never_turns_it_off(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        stand_in: OfferStandIn,
    ) -> None:
        said = self.answer(tmp_path, monkeypatch, ("tab", "tab", "enter"), 1)

        assert (stand_in.accepted, stand_in.stopped) == (0, 1)
        assert "sensai.prompt_to_index" in said[0]

    def test_nothing_is_asked_unless_the_app_is_told_to(
        self,
        tmp_path: Path,
        stand_in: OfferStandIn,
    ) -> None:
        app, _ = make_app(tmp_path)

        async def scenario() -> None:
            async with app.run_test(size=(140, 30)) as pilot:
                await pilot.pause(0.2)
                assert not isinstance(app.screen, IndexOfferScreen)

        run(scenario())


def test_sensais_pane_says_how_it_searches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [SearchStatus(by_meaning=False, detail="Run the index command.")]
    monkeypatch.setattr(tui_module, "index_if_stale", lambda: None)
    monkeypatch.setattr(tui_module, "index_offer", lambda: None)
    monkeypatch.setattr(tui_module, "indexing_progress", lambda: None)
    monkeypatch.setattr(tui_module, "search_status", lambda: now[-1])
    monkeypatch.setattr(tui_module, "SEARCH_STATUS_SECONDS", 0.02)
    app, _ = make_app(tmp_path, sensai=True, search_index=True)
    said: list[str] = []
    monkeypatch.setattr(app, "notify", lambda message, **_: said.append(str(message)))

    async def scenario() -> None:
        async with app.run_test(size=(140, 30)) as pilot:
            pane = app.query_one("#sensai-pane")

            def edge() -> str:
                return Content.from_markup(str(pane.border_subtitle)).plain

            await wait_until(pilot, lambda: edge() == "basic search · compact")
            await app.run_action("explain_search")

            now.append(SearchStatus(by_meaning=True, detail="With Granite."))
            await wait_until(pilot, lambda: edge() == "RAG search · compact")
            await app.run_action("explain_search")

    run(scenario())

    assert said == ["Run the index command.", "With Granite."]


def test_sensais_pane_shows_how_far_indexing_has_got(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now: list[IndexProgress] = []
    monkeypatch.setattr(tui_module, "index_if_stale", lambda: None)
    monkeypatch.setattr(tui_module, "index_offer", lambda: None)
    monkeypatch.setattr(
        tui_module, "indexing_progress", lambda: now[-1] if now else None
    )
    monkeypatch.setattr(tui_module, "INDEXING_SECONDS", 0.02)
    app, _ = make_app(tmp_path, search_index=True)

    async def scenario() -> None:
        async with app.run_test(size=(140, 30)) as pilot:
            row = app.query_one("#sensai-index")
            label = app.query_one("#sensai-index-label", Static)
            bar = app.query_one("#sensai-index-bar", ProgressBar)
            await pilot.pause(0.1)
            assert not row.display

            now.append(IndexProgress(stage="Getting ready to index"))
            await wait_until(pilot, lambda: row.display)
            assert bar.total is None

            now.append(
                IndexProgress(
                    stage="Indexing the docs",
                    done=3,
                    total=12,
                    left="about 40s left",
                )
            )
            await wait_until(pilot, lambda: bar.percentage == 0.25)
            assert str(label.render()) == "Indexing the docs"
            left = app.query_one("#sensai-index-left", Static)
            assert str(left.render()) == "about 40s left"

            now.clear()
            await wait_until(pilot, lambda: not row.display)

    run(scenario())
