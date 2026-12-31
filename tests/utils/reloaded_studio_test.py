# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

import gc
import importlib.util
import logging
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from typing import Any

import mujoco
import numpy as np
import pytest
from mujoco.studio import app as studio_app
from mujoco.studio import launch_native, launch_web, messages, sim
from mujoco.studio.dear_imgui import dear_imgui as imgui
from reloaded_fakes import make_state

import mujoco_mojo.utils.layers.reloaded.backends.studio as studio_module
from mujoco_mojo.settings import ReloadedStudioSettings
from mujoco_mojo.typing import StudioGraphics, UserInterface
from mujoco_mojo.utils.layers.reloaded.backends import (
    StudioBackend,
    ViewerUnavailableError,
)
from mujoco_mojo.utils.layers.reloaded.backends.studio_plugins import (
    SPEED_PRESETS,
    UNTIL_CHOICES,
    MojoCommandEvent,
    MojoCommands,
    MojoOverlay,
    MojoOverlaySnapshot,
    MojoPanel,
    MojoStatusSnapshot,
    MojoStepControl,
    _FILL,
    fit_grid,
    mojo_speed,
    run_command,
    seed_command,
    step_command,
    studio_speed,
    trial_command,
)
from mujoco_mojo.utils.layers.reloaded.controller import (
    ControllerStatus,
    Outcome,
    RunState,
)
from mujoco_mojo.utils.layers.reloaded.theme import DANGER, LINK
from mujoco_mojo.visualization import ArrowConfig, LineConfig


@pytest.fixture(autouse=True)
def no_settling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Starting the browser viewer waits a moment for it to settle, which only costs time here."""
    monkeypatch.setattr(studio_module, "SETTLE_SECONDS", 0)


@pytest.fixture(autouse=True)
def display_works(monkeypatch: pytest.MonkeyPatch) -> None:
    """The native window needs a display to open on, and these tests must not depend on the machine having one."""
    monkeypatch.setattr(studio_module, "display_problem", lambda: None)


def a_status(**overrides: Any) -> ControllerStatus:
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


PAUSED = sim.PauseState.NORMAL_PAUSED
RUNNING = sim.PauseState.UNPAUSED


@dataclass
class FakeControls:
    """Satisfies `ViewerControls` and remembers what the viewer's buttons asked for."""

    paused: bool = False
    speed: float = 1.0
    has_runtime: bool = True
    state: RunState = RunState.IDLE
    position: tuple[float, int] = (0.0, 0)
    calls: list[tuple[str, str]] = field(default_factory=list)

    def status(self) -> ControllerStatus:
        return a_status(state=self.state, playback_speed=self.speed)

    def submit(self, text: str) -> None:
        self.calls.append(("submit", text))

    def pause(self) -> None:
        self.calls.append(("pause", ""))

    def resume(self) -> None:
        self.calls.append(("resume", ""))

    def step(self, arg: str = "") -> None:
        self.calls.append(("step", arg))

    def set_speed(self, arg: str) -> None:
        self.calls.append(("speed", arg))

    def rerun(self) -> None:
        self.calls.append(("rerun", ""))


SHOWN_PATH = "/work/trial_000/model.xml"


class RecordingStepControl(MojoStepControl):
    """Keeps what it would send to the viewer instead of needing one."""

    def __init__(self, controls: FakeControls) -> None:
        super().__init__(controls)
        self.sent: list[messages.StepControlSnapshot] = []

    def _send(self, snapshot: messages.StepControlSnapshot) -> None:
        self.sent.append(snapshot)

    def _shown_path(self) -> str:
        return SHOWN_PATH


def slider(
    paused: bool = False, percent: float = 100.0
) -> messages.StepControlSnapshot:
    """What the viewer sends when its pause button or speed slider was used."""
    return messages.StepControlSnapshot(
        pause_state=PAUSED if paused else RUNNING,
        speed=percent,
        noise_scale=0.0,
        noise_rate=0.0,
    )


def a_step() -> messages.StepEvent:
    """What the handle dispatches on every sync."""
    model = mujoco.MjModel.from_xml_string("<mujoco/>")
    return messages.StepEvent(model=model, data=mujoco.MjData(model))


@pytest.fixture
def controls() -> FakeControls:
    return FakeControls()


@pytest.fixture
def step_control(controls: FakeControls) -> RecordingStepControl:
    return RecordingStepControl(controls)


def test_speeds_are_converted_between_a_multiple_of_real_time_and_a_percentage() -> (
    None
):
    assert studio_speed(1.0) == 100.0
    assert studio_speed(0.5) == 50.0
    assert mojo_speed(50.0) == 0.5


@pytest.mark.parametrize("speed", [2.0, float("inf"), 0.0])
def test_a_speed_the_slider_cannot_show_reads_as_real_time(speed: float) -> None:
    """Faster than real time and `inf` are off its scale, and manual stepping (0) has no speed of its own."""
    assert studio_speed(speed) == 100.0


def test_a_speed_slower_than_the_slider_goes_stops_at_its_slowest() -> None:
    assert studio_speed(0.0001) == pytest.approx(0.1)


def test_the_pause_button_pauses_and_resumes_the_controller(
    step_control: RecordingStepControl, controls: FakeControls
) -> None:
    assert step_control._on_step_control(slider(paused=True)) is True
    controls.paused = True
    assert step_control._on_step_control(slider(paused=False)) is True

    assert controls.calls == [("pause", ""), ("resume", "")]


def test_the_speed_slider_sets_the_controllers_speed(
    step_control: RecordingStepControl, controls: FakeControls
) -> None:
    step_control._on_step_control(slider(percent=25.0))

    assert controls.calls == [("speed", "0.25")]


def test_a_panel_that_changed_nothing_leaves_the_controller_alone(
    step_control: RecordingStepControl, controls: FakeControls
) -> None:
    step_control._on_step_control(slider())

    assert controls.calls == []


def test_the_slider_does_not_take_a_speed_the_controller_has_that_it_cannot_show(
    step_control: RecordingStepControl, controls: FakeControls
) -> None:
    """The slider tops out at real time, so a run at 2x or `inf` shows 100. Sending that back must not change the speed to 1x."""
    for speed in (2.0, float("inf"), 0.0):
        controls.speed = speed
        step_control._on_step_control(slider(percent=100.0))

    assert controls.calls == []


def test_a_pause_that_was_refused_is_put_right_on_the_widgets_again(
    step_control: RecordingStepControl, controls: FakeControls
) -> None:
    """Pause pressed with nothing running: the controller refuses, and the next step shows the truth again."""
    step_control._on_step(a_step())
    assert len(step_control.sent) == 1

    step_control._on_step_control(slider(paused=True))
    step_control._on_step(a_step())

    assert len(step_control.sent) == 2
    assert step_control.sent[-1].pause_state == RUNNING


def test_the_widgets_follow_the_controller_but_only_when_it_changes(
    step_control: RecordingStepControl, controls: FakeControls
) -> None:
    event = a_step()

    step_control._on_step(event)
    step_control._on_step(event)
    assert [(s.pause_state, s.speed) for s in step_control.sent] == [(RUNNING, 100.0)]

    controls.paused = True
    controls.speed = 0.5
    step_control._on_step(event)
    step_control._on_step(event)
    assert [(s.pause_state, s.speed) for s in step_control.sent] == [
        (RUNNING, 100.0),
        (PAUSED, 50.0),
    ]


def test_the_control_noise_in_the_panel_is_left_as_the_user_set_it(
    step_control: RecordingStepControl,
) -> None:
    """Reloaded adds no noise, but sending zero back would snap the slider away from a hand that is dragging it."""
    step_control._on_step_control(
        messages.StepControlSnapshot(
            pause_state=PAUSED, speed=100.0, noise_scale=0.4, noise_rate=0.2
        )
    )

    step_control._on_step(a_step())

    sent = step_control.sent[-1]
    assert (sent.noise_scale, sent.noise_rate) == (
        pytest.approx(0.4),
        pytest.approx(0.2),
    )


def test_a_model_with_a_new_path_has_the_widgets_shown_again(
    step_control: RecordingStepControl,
) -> None:
    event = a_step()
    step_control._on_step(event)

    step_control._on_post_model(
        messages.PostModelEvent(model=event.model, data=event.data, path="a.xml")
    )
    step_control._on_step(event)

    assert len(step_control.sent) == 2


def test_the_single_step_button_steps_once_and_a_pause_request_pauses(
    step_control: RecordingStepControl, controls: FakeControls
) -> None:
    assert step_control._on_single_step(messages.SingleStepEvent()) is True
    assert (
        step_control._on_request_pause(messages.RequestPauseEvent(pause_state=PAUSED))
        is True
    )

    assert controls.calls == [("step", "1"), ("pause", "")]


def test_reset_and_reload_run_the_last_command_again_instead_of_touching_the_model(
    step_control: RecordingStepControl, controls: FakeControls
) -> None:
    """Both are consumed, because the built in handlers would reset or replace the model the runtime is stepping. Reload sends the shown model's path, as Studio's button does."""
    assert step_control._on_reset(messages.ResetEvent()) is True
    assert step_control._on_load_model(messages.LoadModelEvent(path=SHOWN_PATH)) is True
    assert step_control._on_load_model(messages.LoadModelEvent()) is True

    assert controls.calls == [("rerun", ""), ("rerun", ""), ("rerun", "")]


def test_reset_with_a_key_picked_sets_the_key_then_runs_again(
    step_control: RecordingStepControl, controls: FakeControls
) -> None:
    """A negative key is Studio's way of saying no key is picked, which leaves the `key` setting as it is."""
    assert step_control._on_reset(messages.ResetEvent(key=2)) is True
    assert step_control._on_reset(messages.ResetEvent(key=-1)) is True

    assert controls.calls == [("submit", "key 2"), ("rerun", ""), ("rerun", "")]


def test_a_dropped_model_file_is_refused_because_the_generator_builds_the_model(
    step_control: RecordingStepControl,
    controls: FakeControls,
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert (
        step_control._on_load_model(messages.LoadModelEvent(path="/tmp/robot.xml"))
        is True
    )

    assert controls.calls == []
    assert "/tmp/robot.xml" in caplog.text


class RecordingCommands(MojoCommands):
    """Keeps what it would send to the viewer instead of needing one."""

    def __init__(self, controls: FakeControls) -> None:
        super().__init__(controls)
        self.sent: list[MojoStatusSnapshot] = []

    def _send(self, snapshot: MojoStatusSnapshot) -> None:
        self.sent.append(snapshot)


def test_a_button_of_reloadeds_window_is_typed_as_its_command(
    controls: FakeControls,
) -> None:
    commands = RecordingCommands(controls)

    assert commands._on_command(MojoCommandEvent("speed inf")) is True

    assert controls.calls == [("submit", "speed inf")]


def test_reloadeds_window_is_sent_the_status_only_when_it_changes(
    controls: FakeControls,
) -> None:
    commands = RecordingCommands(controls)
    event = a_step()

    commands._on_step(event)
    commands._on_step(event)
    controls.state = RunState.RUNNING
    commands._on_step(event)

    assert [s.status.state for s in commands.sent] == [
        RunState.IDLE,
        RunState.RUNNING,
    ]


def test_every_speed_preset_is_a_speed_the_terminal_accepts() -> None:
    """The window sends `speed <X>` with the preset's value, and `inf` is what the terminal calls as fast as possible."""
    assert [f"{speed:g}" for _, speed in SPEED_PRESETS][-1] == "inf"
    assert all(speed > 0 for _, speed in SPEED_PRESETS)


def test_the_windows_session_section_says_what_the_terminal_says() -> None:
    snapshot = MojoStatusSnapshot(
        a_status(
            state=RunState.PAUSED,
            playback_speed=float("inf"),
            last_duration=1.234,
            last_outcome=Outcome.FAILED,
            last_detail="division by zero",
        ),
        has_runtime=True,
    )

    rows = {row.label: row for row in snapshot.rows}

    assert rows["State"].value.endswith("PAUSED")
    assert rows["State"].color is LINK
    assert rows["Speed"].value == "inf"
    assert rows["Last command"].value == "run"
    assert rows["Last run"].value.endswith("1.23s failed")
    assert rows["Last run"].color is DANGER
    assert rows["Why"].value == "division by zero"


def test_the_window_reads_out_the_time_and_step_the_run_is_at() -> None:
    rows = MojoStatusSnapshot(
        a_status(state=RunState.RUNNING), has_runtime=True, position=(12.3456, 61728)
    ).rows

    shown = {row.label: row.value for row in rows}

    assert shown["Time"] == "12.346 s"
    assert shown["Step"] == "61,728"


def test_reloadeds_window_is_sent_where_the_run_is(controls: FakeControls) -> None:
    commands = RecordingCommands(controls)
    event = a_step()

    commands._on_step(event)
    controls.position = (0.5, 250)
    commands._on_step(event)

    assert [s.position for s in commands.sent] == [(0.0, 0), (0.5, 250)]


def test_the_last_run_shows_only_once_there_has_been_one() -> None:
    rows = MojoStatusSnapshot(a_status(), has_runtime=True).rows

    assert {row.label for row in rows} == {
        "State",
        "Time",
        "Step",
        "Speed",
        "Last command",
    }


def test_a_run_that_ended_without_a_reason_has_no_why() -> None:
    rows = MojoStatusSnapshot(
        a_status(last_duration=1.0, last_outcome=Outcome.SUCCESS), has_runtime=True
    ).rows

    assert "Why" not in {row.label for row in rows}


@pytest.mark.parametrize(
    ("available", "columns", "width"),
    [
        (340.0, 5, 60.0),
        (200.0, 3, 60.0),
        (220.0, 3, 200 / 3),
        (30.0, 1, 50.0),
    ],
    ids=["all on one line", "exact fit", "stretched", "narrower than a cell"],
)
def test_buttons_are_laid_in_equal_cells_that_fill_the_width(
    available: float, columns: int, width: float
) -> None:
    assert fit_grid(5, 50.0, available, 10.0) == (columns, pytest.approx(width))


@pytest.mark.parametrize(
    ("until", "value", "command"),
    [
        (None, "", "run"),
        (None, "junk", "run"),
        ("time", "2.5", "run until time 2.5"),
        ("step", "500", "run until step 500"),
        ("step", "2.5", None),
        ("time", "", None),
        ("time", "-1", None),
    ],
)
def test_the_run_button_types_a_target_only_the_terminal_would_take(
    until: str | None, value: str, command: str | None
) -> None:
    assert run_command(until, value) == command


def test_every_choice_of_where_to_pause_is_a_word_run_until_takes() -> None:
    assert [word for _, word, _ in UNTIL_CHOICES] == [None, "time", "step"]


@pytest.mark.parametrize("choice", range(len(UNTIL_CHOICES)))
def test_reloadeds_window_draws_with_every_place_to_pause(
    imgui_frame: None, choice: int
) -> None:
    panel = MojoPanel()
    panel._until = choice
    panel._until_value = "2.5"
    panel._on_status(MojoStatusSnapshot(a_status(), has_runtime=True))

    panel._on_build_gui(messages.BuildGuiEvent())


def test_a_field_set_to_fill_reaches_the_edge_of_its_row(imgui_frame: None) -> None:
    """A width that rounds to 0 in Dear ImGui's 32-bit floats once drew every such field 0 wide."""
    imgui.SetNextWindowSize(imgui.Vec2(300, 300))
    imgui.Begin("fill")
    available = imgui.GetContentRegionAvail().x
    imgui.SetNextItemWidth(_FILL)
    imgui.InputText("##field", "", 0)
    drawn = imgui.GetItemRectSize().x
    imgui.End()

    assert drawn == pytest.approx(available)


@pytest.mark.parametrize(
    ("typed", "step", "seed", "trial"),
    [
        ("3", "step 3", "seed 3", "trial 3"),
        ("0", None, "seed 0", "trial 0"),
        ("", None, "seed none", None),
        ("1.5", None, None, None),
    ],
)
def test_the_windows_fields_type_what_the_terminal_takes(
    typed: str, step: str | None, seed: str | None, trial: str | None
) -> None:
    assert step_command(typed) == step
    assert seed_command(typed) == seed
    assert trial_command(typed) == trial


@pytest.fixture
def imgui_frame() -> Iterator[None]:
    """A Dear ImGui frame with nothing drawing it, so a window's widgets can be submitted without a viewer."""
    previous = imgui.GetCurrentContext()
    context = imgui.CreateContext()
    io = imgui.GetIO()
    io.DisplaySize = imgui.Vec2(800, 600)
    # the font atlas is built by the renderer, which a frame with none behind it has to claim
    io.BackendFlags = int(imgui.BackendFlags.RendererHasTextures)
    imgui.NewFrame()
    try:
        yield
        imgui.Render()
    finally:
        imgui.DestroyContext(context)
        imgui.SetCurrentContext(previous)


@pytest.mark.parametrize(
    "status",
    [
        None,
        a_status(),
        a_status(state=RunState.RUNNING, playback_speed=2.0),
        a_status(
            state=RunState.PAUSED,
            playback_speed=0.3,
            last_duration=2.0,
            last_outcome=Outcome.STOPPED,
        ),
        a_status(
            last_duration=2.0,
            last_outcome=Outcome.FAILED,
            last_detail="a long reason that has to wrap " * 5,
        ),
    ],
)
@pytest.mark.parametrize("width", [None, 80.0], ids=["default width", "narrow"])
def test_reloadeds_window_draws_in_every_state(
    imgui_frame: None, status: ControllerStatus | None, width: float | None
) -> None:
    panel = MojoPanel()
    panel._width = width
    if status is not None:
        panel._on_status(MojoStatusSnapshot(status, has_runtime=True))

    panel._on_build_gui(messages.BuildGuiEvent())


def an_arrow() -> ArrowConfig:
    return ArrowConfig(
        pos=np.zeros(3),
        vec=np.array([0.0, 0.0, 1.0]),
        color=np.array([1.0, 0.0, 0.0, 1.0]),
        is_torque=False,
    )


def a_line() -> LineConfig:
    return LineConfig(
        pos1=np.zeros(3),
        pos2=np.ones(3),
        color=np.array([0.0, 1.0, 0.0, 1.0]),
        width=2.0,
    )


@pytest.fixture
def model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string("<mujoco/>")


def test_arrows_and_lines_become_extra_geoms_in_the_viewer(
    model: mujoco.MjModel,
) -> None:
    overlay = MojoOverlay()
    extra: list[mujoco.MjvGeom] = []

    overlay._on_overlay(MojoOverlaySnapshot((an_arrow(),), (a_line(),)))
    overlay.refresh(extra, model)

    assert [g.type for g in extra] == [
        mujoco.mjtGeom.mjGEOM_ARROW,
        mujoco.mjtGeom.mjGEOM_CYLINDER,
    ]
    assert np.allclose(extra[0].rgba, (1, 0, 0, 1))
    assert np.allclose(extra[1].rgba, (0, 1, 0, 1))


def test_an_overlay_that_has_not_changed_is_not_made_again(
    model: mujoco.MjModel,
) -> None:
    overlay = MojoOverlay()
    extra: list[mujoco.MjvGeom] = []
    overlay._on_overlay(MojoOverlaySnapshot((an_arrow(),), ()))
    overlay.refresh(extra, model)
    first = list(extra)

    overlay.refresh(extra, model)

    assert extra == first
    assert extra[0] is first[0]


def test_a_new_overlay_replaces_the_old_one_and_leaves_other_plugins_geoms(
    model: mujoco.MjModel,
) -> None:
    overlay = MojoOverlay()
    foreign = mujoco.MjvGeom()
    extra = [foreign]
    overlay._on_overlay(MojoOverlaySnapshot((an_arrow(), an_arrow()), ()))
    overlay.refresh(extra, model)
    assert len(extra) == 3

    overlay._on_overlay(MojoOverlaySnapshot((), (a_line(),)))
    overlay.refresh(extra, model)

    assert len(extra) == 2
    assert extra[0] is foreign
    assert extra[1].type == mujoco.mjtGeom.mjGEOM_CYLINDER


def test_an_empty_overlay_clears_what_was_drawn(model: mujoco.MjModel) -> None:
    overlay = MojoOverlay()
    extra: list[mujoco.MjvGeom] = []
    overlay._on_overlay(MojoOverlaySnapshot((an_arrow(),), (a_line(),)))
    overlay.refresh(extra, model)

    overlay._on_overlay(MojoOverlaySnapshot())
    overlay.refresh(extra, model)

    assert extra == []


def test_a_new_model_makes_the_overlay_draw_again_because_the_viewer_emptied_its_geoms(
    model: mujoco.MjModel,
) -> None:
    overlay = MojoOverlay()
    extra: list[mujoco.MjvGeom] = []
    overlay._on_overlay(MojoOverlaySnapshot((an_arrow(),), ()))
    overlay.refresh(extra, model)

    extra.clear()
    overlay._on_post_model(
        messages.PostModelEvent(model=model, data=mujoco.MjData(model), path="b.xml")
    )
    overlay.refresh(extra, model)

    assert len(extra) == 1


def test_shapes_past_what_the_viewer_can_draw_drop_the_oldest_trail_segments_with_a_warning(
    model: mujoco.MjModel,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(
        "mujoco_mojo.utils.layers.reloaded.backends.studio_plugins.MAX_OVERLAY_GEOMS", 3
    )
    overlay = MojoOverlay()
    extra: list[mujoco.MjvGeom] = []
    oldest = LineConfig(
        pos1=np.array([0.0, 0.0, 0.0]),
        pos2=np.array([0.0, 0.0, 1.0]),
        color=np.array([0.0, 1.0, 0.0, 1.0]),
        width=2.0,
    )
    newest = LineConfig(
        pos1=np.array([0.0, 0.0, 5.0]),
        pos2=np.array([0.0, 0.0, 6.0]),
        color=np.array([0.0, 1.0, 0.0, 1.0]),
        width=2.0,
    )
    overlay._on_overlay(MojoOverlaySnapshot((an_arrow(), an_arrow()), (oldest, newest)))

    overlay.refresh(extra, model)

    assert len(extra) == 3
    # both arrows are kept, and of the two trail segments the one nearest the present
    assert [g.type for g in extra[:2]] == [mujoco.mjtGeom.mjGEOM_ARROW] * 2
    assert extra[2].type == mujoco.mjtGeom.mjGEOM_CYLINDER
    # a cylinder is placed at the middle of its segment
    assert extra[2].pos[2] == pytest.approx(5.5)
    assert "3 extra shapes and 4 were asked for" in caplog.text


# --- the backend, with the browser viewer for real ---


@dataclass
class ViewerSpy:
    """Wraps the handle `launch_web.launch` returns, to count syncs and keep what is sent to the viewer."""

    handle: Any = None
    syncs: int = 0
    sent: list[Any] = field(default_factory=list)

    def launch(self, real: Any) -> Any:
        def launch(*args: Any, **kwargs: Any) -> Any:
            handle = real(*args, **kwargs)
            self.handle = handle
            real_sync, real_send = handle.sync, handle.send_to_viewer

            def sync(model: Any, data: Any) -> Any:
                self.syncs += 1
                return real_sync(model, data)

            def send(message: Any) -> None:
                self.sent.append(message)
                real_send(message)

            handle.sync, handle.send_to_viewer = sync, send
            return handle

        return launch


@pytest.mark.skipif(
    not studio_module.web_client_available(),
    reason="this MuJoCo build has no Studio browser viewer (e.g. the 4.0.0 Windows wheel)",
)
# Studio's web server leaves one loopback socket open after it is closed, whatever the caller does
@pytest.mark.filterwarnings(
    "ignore::ResourceWarning",
    "ignore::pytest.PytestUnraisableExceptionWarning",
)
def test_the_browser_viewer_comes_up_stays_alive_and_goes_away_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    controls: FakeControls,
    capfd: pytest.CaptureFixture[str],
) -> None:
    # the server's log records carry tracebacks that hold on to its connections, and this test is about the
    # lifecycle. routing the logs has a test of its own
    monkeypatch.setattr(studio_module, "route_web_server_logs", lambda: None)
    monkeypatch.delenv("SSH_CONNECTION", raising=False)
    monkeypatch.delenv("SSH_CLIENT", raising=False)
    monkeypatch.delenv("SSH_TTY", raising=False)
    spy = ViewerSpy()
    monkeypatch.setattr(launch_web, "launch", spy.launch(launch_web.launch))
    backend = StudioBackend(
        xml_path=lambda: tmp_path / "model.xml", web=True, port=8100
    )
    backend.attach(controls)
    state = make_state()

    backend.start(state)
    try:
        info = backend.connection_info()
        assert info is not None
        port = int(info.url.rstrip("/").rsplit(":", 1)[1])
        assert port >= 8100
        assert info.tunnel_command is None
        # it listens on this machine only, so there is nothing to warn about
        assert info.warning is None
        assert backend.is_running()
        assert backend.failure is None
        # Studio's own box of addresses is held back, since Reloaded says where to go itself
        assert "MuJoCo Web Viewer" not in capfd.readouterr().out

        # nothing is stepping, yet the viewer is kept alive
        before = spy.syncs
        time.sleep(0.3)
        assert spy.syncs - before >= 5

        # a runtime calling the hook at a thousand steps a second is thinned out
        before = spy.syncs
        end = time.monotonic() + 0.3
        calls = 0
        while time.monotonic() < end:
            backend.sync_hook(state, [an_arrow()], [a_line()])
            calls += 1
            time.sleep(0.001)
        assert calls > 100
        assert 5 <= spy.syncs - before <= 70
        overlays = [m for m in spy.sent if isinstance(m, MojoOverlaySnapshot)]
        assert (
            overlays and len(overlays[-1].arrows) == 1 and len(overlays[-1].lines) == 1
        )

        # what the viewer's buttons send reaches the controller
        spy.handle.dispatch(slider(paused=True))
        spy.handle.dispatch(messages.SingleStepEvent())
        spy.handle.dispatch(messages.ResetEvent())
        assert controls.calls == [("pause", ""), ("step", "1"), ("rerun", "")]

        # and a change made from the terminal reaches the viewer's widgets
        controls.paused = True
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and not any(
            isinstance(m, messages.StepControlSnapshot) and m.pause_state == PAUSED
            for m in spy.sent
        ):
            time.sleep(0.01)
        assert any(
            isinstance(m, messages.StepControlSnapshot) and m.pause_state == PAUSED
            for m in spy.sent
        )

        # the runtime's physics and the viewer's syncs never overlap
        lock = backend.viewer_lock
        assert lock is not None
        with lock():
            held = spy.syncs
            time.sleep(0.15)
            assert spy.syncs == held
    finally:
        backend.close()

    assert not backend.is_running()
    with socket.socket() as probe:
        probe.settimeout(0.3)
        assert probe.connect_ex(("127.0.0.1", port)) != 0
    assert not [t for t in threading.enumerate() if t.name == "studio-pump"]
    # so the leak is reported here, where it is allowed, and not at some later test
    spy.handle = None
    gc.collect()


# --- the backend, with a stand-in for the viewer ---


@dataclass
class FakeHandle:
    """Stands in for the handle `launch_*` returns, so the backend's handling of a viewer that fails can be tried without one."""

    error: Exception | None = None
    """Raised by `is_running`, as the viewer thread's exception is."""
    sync_error: Exception | None = None
    replace_model: bool = False
    models: list[tuple[Any, str, Any]] = field(default_factory=list)
    syncs: int = 0
    sent: list[Any] = field(default_factory=list)
    configs: list[Any] = field(default_factory=list)
    """What the viewer was launched with, one `ViewerConfig` per launch."""
    closed: bool = False

    def is_running(self) -> bool:
        if self.error is not None:
            raise self.error
        return not self.closed

    def close(self) -> None:
        self.closed = True

    def set_model(self, model: Any, path: str = "", data: Any = None) -> None:
        self.models.append((model, path, data))

    def sync(self, model: Any, data: Any) -> tuple[Any, Any]:
        self.syncs += 1
        if self.sync_error is not None:
            raise self.sync_error
        if self.replace_model:
            return mujoco.MjModel.from_xml_string("<mujoco/>"), data
        return model, data

    def send_to_viewer(self, message: Any) -> None:
        self.sent.append(message)


@pytest.fixture
def listener() -> Iterator[int]:
    """A port that something is listening on, which is all the backend asks of a browser viewer that has come up."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        yield int(sock.getsockname()[1])


@pytest.fixture
def fake_viewer(monkeypatch: pytest.MonkeyPatch, listener: int) -> Iterator[FakeHandle]:
    handle = FakeHandle()

    def launch(*args: Any, **kwargs: Any) -> FakeHandle:
        handle.configs.append(args[0])
        print("MuJoCo Web Viewer running at: http://localhost/")
        return handle

    monkeypatch.setattr(launch_web, "launch", launch)
    monkeypatch.setattr(launch_native, "launch", launch)
    # the fake stands in for the browser client too, so these run on MuJoCo builds that do not ship one
    monkeypatch.setattr(studio_module, "web_client_available", lambda: True)
    monkeypatch.setattr(studio_module, "find_free_port", lambda host, start: listener)
    monkeypatch.delenv("SSH_CONNECTION", raising=False)
    monkeypatch.delenv("SSH_CLIENT", raising=False)
    monkeypatch.delenv("SSH_TTY", raising=False)
    yield handle


def started_backend(
    controls: FakeControls,
    tmp_path: Path,
    web: bool = True,
    gfx: StudioGraphics = StudioGraphics.DEFAULT,
) -> StudioBackend:
    backend = StudioBackend(xml_path=lambda: tmp_path / "model.xml", web=web, gfx=gfx)
    backend.attach(controls)
    return backend


def test_a_viewer_that_cannot_start_ends_the_start_with_its_own_reason(
    fake_viewer: FakeHandle,
    controls: FakeControls,
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
) -> None:
    fake_viewer.error = RuntimeError(
        "Port 8095 is already in use, is another web viewer running?"
    )
    backend = started_backend(controls, tmp_path)

    with pytest.raises(ViewerUnavailableError, match="already in use"):
        backend.start(make_state())

    assert fake_viewer.closed
    assert not backend.is_running()
    assert not [t for t in threading.enumerate() if t.name == "studio-pump"]


def test_the_browser_viewer_listens_on_this_machine_only_unless_told_otherwise(
    fake_viewer: FakeHandle,
    controls: FakeControls,
    tmp_path: Path,
    listener: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probed: list[str] = []

    def find_free_port(host: str, start: int) -> int:
        probed.append(host)
        return listener

    monkeypatch.setattr(studio_module, "find_free_port", find_free_port)
    backend = started_backend(controls, tmp_path)

    backend.start(make_state())
    info = backend.connection_info()
    backend.close()

    # the viewer is asked to be private, and the port is probed on the address it will listen on
    assert fake_viewer.configs[0].private is True
    assert probed == ["127.0.0.1"]
    assert info is not None and info.warning is None


def test_the_browser_viewer_is_open_to_the_network_only_when_asked_and_says_so(
    fake_viewer: FakeHandle,
    controls: FakeControls,
    tmp_path: Path,
    listener: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probed: list[str] = []

    def find_free_port(host: str, start: int) -> int:
        probed.append(host)
        return listener

    monkeypatch.setattr(studio_module, "find_free_port", find_free_port)
    backend = StudioBackend(
        xml_path=lambda: tmp_path / "model.xml", web=True, host="0.0.0.0"
    )
    backend.attach(controls)

    backend.start(make_state())
    info = backend.connection_info()
    backend.close()

    assert fake_viewer.configs[0].private is False
    assert probed == ["0.0.0.0"]
    assert info is not None and info.warning == studio_module.WEB_WARNING
    assert "open to the network" in info.warning


@pytest.mark.parametrize("host", ["192.168.1.5", "", "example.com"])
def test_an_address_the_browser_viewer_cannot_listen_on_is_refused(
    fake_viewer: FakeHandle, controls: FakeControls, tmp_path: Path, host: str
) -> None:
    backend = StudioBackend(
        xml_path=lambda: tmp_path / "model.xml", web=True, host=host
    )
    backend.attach(controls)

    with pytest.raises(ViewerUnavailableError, match="every network interface"):
        backend.start(make_state())

    # nothing was launched
    assert fake_viewer.configs == []


def test_the_default_host_keeps_the_browser_viewer_on_this_machine() -> None:
    from mujoco_mojo.settings import GeneralSettings

    assert GeneralSettings().default_host == studio_module.LOOPBACK_HOST


def test_the_command_line_probes_the_port_only_for_the_browser_viewer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mujoco_mojo.utils.layers import cli

    probed: list[tuple[str, int]] = []
    monkeypatch.setattr(
        cli, "find_free_port", lambda host, port: probed.append((host, port)) or port
    )

    assert cli._web_viewer_port(UserInterface.OPENGL, "127.0.0.1", 8000) is None
    assert probed == []
    assert cli._web_viewer_port(UserInterface.WEB, "127.0.0.1", 8000) == 8000
    assert probed == [("127.0.0.1", 8000)]


def test_the_command_line_refuses_a_host_the_browser_viewer_cannot_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import typer

    from mujoco_mojo.utils.layers import cli

    monkeypatch.setattr(cli, "find_free_port", lambda host, port: port)

    with pytest.raises(typer.Exit):
        cli._web_viewer_port(UserInterface.WEB, "192.168.1.5", 8000)


@pytest.mark.parametrize("web", [True, False], ids=["web", "native"])
def test_the_studio_settings_decide_what_shows_when_studio_opens(
    fake_viewer: FakeHandle,
    controls: FakeControls,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    web: bool,
) -> None:
    plugins: list[Any] = []

    def spy(launcher: Any) -> Any:
        def launch(*args: Any, **kwargs: Any) -> Any:
            plugins.extend(kwargs["plugins"])
            return launcher(*args, **kwargs)

        return launch

    monkeypatch.setattr(launch_web, "launch", spy(launch_web.launch))
    monkeypatch.setattr(launch_native, "launch", spy(launch_native.launch))
    backend = StudioBackend(
        xml_path=lambda: tmp_path / "model.xml",
        web=web,
        studio=ReloadedStudioSettings(show_console=True, show_inspector=False),
    )
    backend.attach(controls)

    backend.start(make_state())

    app = next(p for p in plugins if isinstance(p, studio_app.App))
    assert app.config.show_console is True
    assert app.config.show_inspector is False
    # whatever was not set keeps Studio's own default
    assert app.config.show_options is True
    assert app.config.show_info is False
    backend.close()


def test_studio_opens_as_it_always_did_when_nothing_is_set(
    fake_viewer: FakeHandle,
    controls: FakeControls,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plugins: list[Any] = []
    launcher = launch_web.launch

    def launch(*args: Any, **kwargs: Any) -> Any:
        plugins.extend(kwargs["plugins"])
        return launcher(*args, **kwargs)

    monkeypatch.setattr(launch_web, "launch", launch)
    backend = started_backend(controls, tmp_path)

    backend.start(make_state())

    app = next(p for p in plugins if isinstance(p, studio_app.App))
    assert app.config == studio_app.Config()
    backend.close()


def test_a_viewer_that_dies_mid_run_stops_the_backend_and_keeps_its_reason(
    fake_viewer: FakeHandle, controls: FakeControls, tmp_path: Path
) -> None:
    backend = started_backend(controls, tmp_path)
    state = make_state()
    backend.start(state)
    assert backend.is_running()

    fake_viewer.error = RuntimeError("the viewer thread died")

    assert not backend.is_running()
    assert backend.failure == "the viewer thread died"
    # the runtime may still be stepping, so none of this may raise
    backend.sync_hook(state, [], [])
    backend.pump()
    backend.on_reload(state)
    backend.close()


def test_a_sync_that_fails_stops_the_backend_without_raising_into_the_runtime(
    fake_viewer: FakeHandle, controls: FakeControls, tmp_path: Path
) -> None:
    backend = started_backend(controls, tmp_path)
    backend.start(make_state())
    fake_viewer.sync_error = ValueError("boom")

    backend.pump()

    assert backend.failure == "boom"
    assert not backend.is_running()
    backend.close()


def test_over_ssh_the_connection_includes_the_command_that_forwards_the_port(
    fake_viewer: FakeHandle,
    controls: FakeControls,
    tmp_path: Path,
    listener: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SSH_CONNECTION", "10.0.0.2 5000 10.0.0.1 22")
    backend = started_backend(controls, tmp_path)
    backend.start(make_state())

    info = backend.connection_info()
    backend.close()

    assert info is not None
    assert info.url == f"http://localhost:{listener}/"
    assert info.tunnel_command is not None
    assert info.tunnel_command.startswith(f"ssh -L {listener}:localhost:{listener} ")


@pytest.mark.parametrize("gfx", list(StudioGraphics))
def test_the_native_window_is_drawn_in_the_mode_asked_for(
    fake_viewer: FakeHandle, controls: FakeControls, tmp_path: Path, gfx: StudioGraphics
) -> None:
    backend = started_backend(controls, tmp_path, web=False, gfx=gfx)

    backend.start(make_state())

    # Studio reads an empty mode as its own default
    expected = "" if gfx is StudioGraphics.DEFAULT else gfx.value
    assert fake_viewer.configs[0].gfx == expected
    backend.close()


def test_the_browser_viewer_ignores_the_graphics_mode(
    fake_viewer: FakeHandle, controls: FakeControls, tmp_path: Path
) -> None:
    backend = started_backend(
        controls, tmp_path, web=True, gfx=StudioGraphics.OPENGL_SOFTWARE
    )

    backend.start(make_state())

    assert fake_viewer.configs[0].gfx == "web"
    backend.close()


def test_the_native_window_needs_no_address_and_no_port(
    fake_viewer: FakeHandle, controls: FakeControls, tmp_path: Path
) -> None:
    backend = started_backend(controls, tmp_path, web=False)

    backend.start(make_state())

    assert backend.connection_info() is None
    assert backend.is_running()
    backend.close()
    assert fake_viewer.closed


def test_a_new_model_is_published_under_the_path_of_its_file_and_the_same_one_is_synced(
    fake_viewer: FakeHandle, controls: FakeControls, tmp_path: Path
) -> None:
    backend = started_backend(controls, tmp_path)
    first = make_state()
    backend.start(first)

    backend.on_reload(first)
    second = make_state()
    backend.on_reload(second)
    backend.close()

    assert [(model, path, data) for model, path, data in fake_viewer.models] == [
        (first.model, str(tmp_path / "model.xml"), first.data),
        (second.model, str(tmp_path / "model.xml"), second.data),
    ]
    # an unchanged model is shown by syncing it, which is also what the end of a run does
    assert fake_viewer.syncs >= 1
    assert any(isinstance(m, MojoOverlaySnapshot) for m in fake_viewer.sent)


def test_the_web_servers_messages_go_through_reloadeds_logging_not_the_terminal(
    caplog: pytest.LogCaptureFixture, capfd: pytest.CaptureFixture[str]
) -> None:
    """The server's own handler writes to the terminal's stdout, which scribbles over the terminal UI and is never seen."""
    import logging

    from mujoco.studio.web import web_server

    web_logger = logging.getLogger("WebServer")
    saved = (list(web_logger.handlers), web_logger.level)
    try:
        studio_module.route_web_server_logs()
        studio_module.route_web_server_logs()
        forwarders = [
            h
            for h in web_logger.handlers
            if isinstance(h, studio_module._ForwardToRoot)
        ]
        assert len(forwarders) == 1
        assert not [h for h in web_logger.handlers if type(h) is logging.StreamHandler]

        with caplog.at_level(logging.DEBUG):
            web_server.logger.info("Browser connected (1 total)")
            web_server.logger.debug("Controller slot taken; rejecting new browser")

        messages_seen = [r.getMessage() for r in caplog.records]
        assert "Browser connected (1 total)" in messages_seen
        assert "Controller slot taken; rejecting new browser" in messages_seen
        assert "Browser connected" not in capfd.readouterr().out
    finally:
        web_logger.handlers[:] = saved[0]
        web_logger.setLevel(saved[1])


def test_routing_the_web_servers_logs_leaves_its_own_logging_setup_in_place() -> None:
    """The server sets up its logger when it is first imported, and gives up if the logger already has a handler. Adding ours first used to leave it noisy: every page load logged a line, and so did harmless handshake errors."""
    code = (
        "import logging\n"
        "import mujoco_mojo.utils.layers.reloaded.backends.studio as studio\n"
        "studio.route_web_server_logs()\n"
        "print(logging.getLogger('websockets').level)\n"
        "print([type(f).__name__ for f in logging.getLogger('websockets.server').filters])\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    level, filters = result.stdout.strip().splitlines()[-2:]
    assert int(level) == logging.WARNING
    assert "_HandshakeNoiseFilter" in filters


def test_a_model_swapped_by_the_viewer_is_ignored_with_one_warning(
    fake_viewer: FakeHandle,
    controls: FakeControls,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    backend = started_backend(controls, tmp_path)
    state = make_state()
    backend.start(state)
    fake_viewer.replace_model = True

    backend.pump()
    backend.pump()
    backend.close()

    assert caplog.text.count("replaced the model it was shown") == 1


def test_the_viewer_cannot_be_started_without_the_controls_for_its_buttons(
    tmp_path: Path,
) -> None:
    backend = StudioBackend(xml_path=lambda: tmp_path / "model.xml", web=True)

    with pytest.raises(ViewerUnavailableError, match="controls"):
        backend.start(make_state())


@pytest.fixture
def web_bindings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Makes the browser viewer's native bindings importable, whichever MuJoCo build this really is."""
    name = "mujoco.studio.web.state_payload"
    monkeypatch.setitem(sys.modules, name, ModuleType(name))


def find_spec_of(*found: str) -> Callable[[str], ModuleSpec | None]:
    """Stands in for `importlib.util.find_spec` on a MuJoCo build where only the modules named in `found` exist."""

    def find_spec(name: str) -> ModuleSpec | None:
        return ModuleSpec(name, None) if name in found else None

    return find_spec


@pytest.mark.usefixtures("web_bindings")
def test_the_browser_client_is_found_where_the_override_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", find_spec_of())
    monkeypatch.setenv("MUJOCO_WEB_VIEWER_DIST", str(tmp_path))
    assert studio_module.web_client_available()

    monkeypatch.setenv("MUJOCO_WEB_VIEWER_DIST", str(tmp_path / "missing"))
    assert not studio_module.web_client_available()


@pytest.mark.usefixtures("web_bindings")
def test_the_browser_client_is_found_in_the_wasm_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MuJoCo 4.0.1 and later ship the client as `mujoco-studio-wasm`, not inside `mujoco.studio.web`."""
    monkeypatch.delenv("MUJOCO_WEB_VIEWER_DIST", raising=False)
    monkeypatch.setattr(importlib.util, "find_spec", find_spec_of())
    assert not studio_module.web_client_available()

    monkeypatch.setattr(importlib.util, "find_spec", find_spec_of("mujoco_studio_wasm"))
    assert studio_module.web_client_available()


@pytest.mark.usefixtures("web_bindings")
def test_the_browser_client_is_found_inside_the_web_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Earlier releases built the client into `mujoco.studio.web`, as a `dist` folder."""
    monkeypatch.delenv("MUJOCO_WEB_VIEWER_DIST", raising=False)
    spec = ModuleSpec("mujoco.studio.web", None, is_package=True)
    spec.submodule_search_locations = [str(tmp_path)]
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: spec if name == "mujoco.studio.web" else None,
    )
    assert not studio_module.web_client_available()

    (tmp_path / "dist").mkdir()
    assert studio_module.web_client_available()


def test_a_client_is_no_use_without_the_browser_viewers_bindings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the bindings are imported, so a None entry is how a build without them looks
    monkeypatch.setitem(sys.modules, "mujoco.studio.web.state_payload", None)
    monkeypatch.setenv("MUJOCO_WEB_VIEWER_DIST", str(tmp_path))
    assert not studio_module.web_client_available()
