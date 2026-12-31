# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

import importlib
import json
import logging
import re
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, fields
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import mujoco
import mujoco.viewer
import numpy as np
import pytest
import typer
from reloaded_fakes import FakeBackend, make_state
from typer.testing import CliRunner

import mujoco_mojo.utils.layers.cli as cli_module
import mujoco_mojo.utils.layers.reloaded as reloaded_package
import mujoco_mojo.utils.layers.reloaded.backends.studio as studio_module
import mujoco_mojo.utils.layers.reloaded.session as session_module
import mujoco_mojo.runtime as rt
from mujoco_mojo.runtime import RunTarget, TargetKind
from mujoco_mojo.stochas import NamedValueDict
from mujoco_mojo.utils.defaults import NAMED_VALUES_FNAME
from mujoco_mojo.utils.layers.reloaded.named_values import pinned_value
from mujoco_mojo.utils.layers.reloaded.session import UNRECORDED_DIR
from mujoco_mojo.settings import (
    ReloadedKeySettings,
    ReloadedSettings,
    ReloadedStudioSettings,
)
from mujoco_mojo.typing import StudioGraphics, UserInterface
from mujoco_mojo.utils.layers.cli import cli_app
from mujoco_mojo.utils.layers.reloaded import MojoReloaded
from mujoco_mojo.utils.layers.reloaded.backends import (
    OpenGLBackend,
    StudioBackend,
    ViewerUnavailableError,
)
from mujoco_mojo.utils.layers.reloaded.tui import LogBuffer
from mujoco_mojo.utils.statusing import JOB_STATUS_FNAME, TRIAL_STATUS_FNAME
from mujoco_mojo.visualization import ArrowConfig, LineConfig

_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")


def make_session(
    tmp_path: Path,
    ui: UserInterface,
    gfx: StudioGraphics = StudioGraphics.DEFAULT,
) -> MojoReloaded:
    return MojoReloaded(
        generator="pkg.module:generate",
        runtime=None,
        workdir=tmp_path / "work",
        ui=ui,
        gfx=gfx,
        overrides_path=None,
        config_path=None,
        trial_num=0,
        seed=None,
        model_config_name=None,
        xml_name="model.xml",
        args=[],
        kwargs={},
        port=8080,
    )


@pytest.fixture(autouse=True)
def studio_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Released MuJoCo has no Studio, but a build from source does, and these tests must not depend on which one is installed."""
    monkeypatch.setattr(studio_module, "studio_available", lambda: False)
    monkeypatch.setattr(studio_module, "display_problem", lambda: None)


def test_the_viewers_to_choose_from_are_opengl_studio_and_web() -> None:
    assert {ui.value for ui in UserInterface} == {"opengl", "studio", "web"}


@pytest.mark.parametrize("removed", ["viser", "mjviser", "VISER", "MjViser"])
def test_a_settings_file_naming_a_removed_viewer_now_means_web(removed: str) -> None:
    with pytest.warns(UserWarning, match="was removed"):
        settings = ReloadedSettings.model_validate({"ui": removed})

    assert settings.ui is UserInterface.WEB


@pytest.mark.parametrize("ui", list(UserInterface))
def test_a_current_viewer_in_settings_is_accepted_without_a_warning(
    ui: UserInterface,
) -> None:
    assert ReloadedSettings.model_validate({"ui": ui.value}).ui is ui


def test_an_unknown_viewer_in_settings_is_still_an_error() -> None:
    with pytest.raises(ValueError):
        ReloadedSettings.model_validate({"ui": "hologram"})


@pytest.mark.parametrize("removed", ["viser", "mjviser"])
def test_the_command_line_rejects_a_removed_viewer(removed: str) -> None:
    result = CliRunner().invoke(cli_app, ["reloaded", "-ui", removed])

    assert result.exit_code == 2
    output = _ANSI_ESCAPE.sub("", result.output)
    for choice in ("opengl", "studio", "web"):
        assert choice in output


def test_opengl_is_shown_in_the_classic_viewer(tmp_path: Path) -> None:
    backend = make_session(tmp_path, UserInterface.OPENGL)._create_backend()

    assert isinstance(backend, OpenGLBackend)


@pytest.mark.parametrize("ui", [UserInterface.STUDIO, UserInterface.WEB])
def test_studio_viewers_explain_that_they_need_studio(
    tmp_path: Path, ui: UserInterface
) -> None:
    session = make_session(tmp_path, ui)

    with pytest.raises(ViewerUnavailableError) as raised:
        session._create_backend()

    message = str(raised.value)
    assert f"`{ui.value}`" in message
    assert mujoco.__version__ in message
    assert "-ui opengl" in message


def test_the_graphics_mode_goes_to_the_studio_viewer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(studio_module, "studio_available", lambda: True)

    backend = make_session(
        tmp_path, UserInterface.STUDIO, StudioGraphics.OPENGL_SOFTWARE
    )._create_backend()

    assert isinstance(backend, StudioBackend)
    assert backend.gfx is StudioGraphics.OPENGL_SOFTWARE


def test_studio_graphics_default_to_studios_own_choice() -> None:
    assert ReloadedSettings().gfx is StudioGraphics.DEFAULT


def test_a_settings_file_can_choose_the_studio_graphics() -> None:
    settings = ReloadedSettings.model_validate({"gfx": "opengl_software"})

    assert settings.gfx is StudioGraphics.OPENGL_SOFTWARE
    with pytest.raises(ValueError):
        ReloadedSettings.model_validate({"gfx": "hologram"})


def test_the_studio_settings_default_to_the_options_studio_opens_with() -> None:
    """The defaults are Studio's own, so nothing changes until someone sets one."""
    studio_config = pytest.importorskip("mujoco.studio.app").Config
    studios = {f.name: f.default for f in fields(studio_config)}

    mine = ReloadedStudioSettings().model_dump()

    assert {name: mine[name] for name in studios if name in mine} == {
        name: studios[name] for name in studios if name in mine
    }


def test_every_option_studio_can_open_with_has_a_setting() -> None:
    """A Studio that adds an option fails this, which is the cue to add the setting."""
    studio_config = pytest.importorskip("mujoco.studio.app").Config
    # these place the windows of a plugin's `HostedGui`, and Reloaded's plugins have none
    hosted_gui_options = {"hosted_guis", "hosted_gui_default_dock"}

    assert {f.name for f in fields(studio_config)} - hosted_gui_options <= set(
        ReloadedStudioSettings.model_fields
    )


def test_a_settings_file_can_choose_what_studio_opens_with() -> None:
    settings = ReloadedSettings.model_validate(
        {"studio": {"show_console": True, "show_inspector": False}}
    )

    assert settings.studio.show_console is True
    assert settings.studio.show_inspector is False
    assert settings.studio.show_options is True
    with pytest.raises(ValueError):
        ReloadedSettings.model_validate({"studio": {"show_nothing": True}})


def test_the_studio_settings_go_to_the_studio_viewer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(studio_module, "studio_available", lambda: True)
    session = make_session(tmp_path, UserInterface.STUDIO)
    session.studio = ReloadedStudioSettings(show_console=True)

    backend = session._create_backend()

    assert isinstance(backend, StudioBackend)
    assert backend.studio is session.studio


def test_the_command_line_rejects_an_unknown_graphics_mode() -> None:
    result = CliRunner().invoke(cli_app, ["reloaded", "--gfx", "hologram"])

    assert result.exit_code == 2
    output = _ANSI_ESCAPE.sub("", result.output)
    for choice in ("default", "opengl_software", "vulkan_software"):
        assert choice in output


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ([], StudioGraphics.DEFAULT),
        (["--gfx", "opengl_software"], StudioGraphics.OPENGL_SOFTWARE),
        (["--gfx", "VULKAN"], StudioGraphics.VULKAN),
    ],
)
def test_the_command_line_passes_the_graphics_mode_on(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    arguments: list[str],
    expected: StudioGraphics,
) -> None:
    created: list[dict[str, Any]] = []

    def fake_session(**kwargs: Any) -> SimpleNamespace:
        created.append(kwargs)
        return SimpleNamespace(run=lambda: None)

    monkeypatch.setattr(reloaded_package, "MojoReloaded", fake_session)
    # the real one opens log files, and nothing here needs them
    monkeypatch.setattr(
        cli_module, "_setup_cli_logging", lambda **kwargs: logging.getLogger("test")
    )
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(
        cli_app,
        [
            "reloaded",
            "-g",
            "pkg.module:generate",
            "-w",
            str(tmp_path / "work"),
            *arguments,
        ],
    )

    assert result.exit_code == 0, result.output
    assert created[0]["gfx"] is expected


def test_studio_is_chosen_when_the_installed_mujoco_has_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(studio_module, "studio_available", lambda: True)
    monkeypatch.setattr(studio_module, "web_client_available", lambda: True)

    native = make_session(tmp_path, UserInterface.STUDIO)._create_backend()
    web = make_session(tmp_path, UserInterface.WEB)._create_backend()

    assert isinstance(native, StudioBackend) and not native.web
    assert isinstance(web, StudioBackend) and web.web
    assert web.port == 8080


def test_the_native_window_explains_that_the_display_does_not_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Studio's own window code ends the whole process when it cannot open the display, so this has to be caught first."""
    monkeypatch.setattr(studio_module, "studio_available", lambda: True)
    monkeypatch.setattr(studio_module, "web_client_available", lambda: True)
    monkeypatch.setattr(
        studio_module,
        "display_problem",
        lambda: "nothing answers on the display `localhost:10.0`",
    )

    with pytest.raises(ViewerUnavailableError) as raised:
        make_session(tmp_path, UserInterface.STUDIO)._create_backend()

    message = str(raised.value)
    assert "localhost:10.0" in message
    assert "~/.bashrc" in message
    assert "-ui web" in message
    # a browser needs no display on this machine
    assert make_session(tmp_path, UserInterface.WEB)._create_backend()


def test_the_browser_viewer_explains_that_it_needs_the_browser_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(studio_module, "studio_available", lambda: True)
    monkeypatch.setattr(studio_module, "web_client_available", lambda: False)

    # the native window needs no client, so only the browser viewer is refused
    assert make_session(tmp_path, UserInterface.STUDIO)._create_backend()
    with pytest.raises(ViewerUnavailableError, match="MUJOCO_WEB_VIEWER_DIST"):
        make_session(tmp_path, UserInterface.WEB)._create_backend()


def test_a_viewer_that_cannot_run_stops_before_the_model_is_generated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = make_session(tmp_path, UserInterface.WEB)
    generated: list[bool] = []
    monkeypatch.setattr(
        session, "generate_construct", lambda **_: generated.append(True)
    )

    with pytest.raises(typer.Exit) as raised:
        session.run()

    assert raised.value.exit_code == 1
    assert generated == []


@dataclass
class LockedBackend(FakeBackend):
    """A backend that, like the classic viewer, makes the runtime hold a lock while it steps."""

    @property
    def viewer_lock(self) -> Callable[[], AbstractContextManager[Any]] | None:
        return nullcontext


@dataclass
class AppProbe:
    """Stands in for `ReloadedApp` in the session module. It notes what the session looked like while the app was running, since that is when the viewer must be wired up."""

    session: MojoReloaded
    backend: FakeBackend | None = None
    keys: ReloadedKeySettings | None = None
    subtitle: str = ""
    logs: LogBuffer | None = None
    sensai: bool = False
    search_index: bool = False
    fail_with: Exception | None = None
    seen: dict[str, object] = field(default_factory=dict)

    def __call__(
        self,
        controller: object,
        backend: FakeBackend,
        keys: ReloadedKeySettings | None = None,
        subtitle: str = "",
        logs: LogBuffer | None = None,
        sensai: bool = False,
        search_index: bool = False,
    ) -> "AppProbe":
        self.backend = backend
        self.keys = keys
        self.subtitle = subtitle
        self.logs = logs
        self.sensai = sensai
        self.search_index = search_index
        return self

    def run(self) -> None:
        assert self.backend is not None
        self.seen = {
            "started": self.backend.started,
            "closed": self.backend.closed,
            "sync_hook": self.session._sync_hook,
            "viewer_lock": self.session._viewer_lock,
            "pump": self.session.run_control.pump,
        }
        if self.fail_with is not None:
            raise self.fail_with


@pytest.fixture
def probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppProbe:
    probe = AppProbe(make_session(tmp_path, UserInterface.OPENGL))
    monkeypatch.setattr(session_module, "ReloadedApp", probe)
    return probe


def test_the_viewer_is_open_and_wired_to_the_runtime_while_the_app_runs(
    probe: AppProbe,
) -> None:
    backend = LockedBackend()

    probe.session._run_tui(backend, make_state())

    assert probe.seen["started"] is True
    assert probe.seen["closed"] is False
    assert probe.seen["sync_hook"] == backend.sync_hook
    assert probe.seen["viewer_lock"] is nullcontext
    assert probe.subtitle == f"opengl | {probe.session.workdir}"


def test_the_viewer_is_given_the_controller_before_it_starts(probe: AppProbe) -> None:
    backend = LockedBackend()

    probe.session._run_tui(backend, make_state())

    assert backend.controls is not None
    assert backend.controls_at_start is backend.controls
    assert backend.controls.paused is False
    assert backend.controls.speed == probe.session.playback_speed


def test_a_viewer_that_fails_to_start_ends_the_session_with_its_reason(
    probe: AppProbe, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Whatever stops a viewer from starting (a taken port, no display), the user is told why and gets an exit code, not a traceback, and no terminal UI is opened."""
    session = probe.session
    backend = FakeBackend(
        start_error=ViewerUnavailableError("The viewer could not open.")
    )
    monkeypatch.setattr(session, "_create_backend", lambda: backend)
    monkeypatch.setattr(session, "generate_construct", lambda **_: make_state())

    with pytest.raises(typer.Exit) as raised:
        session.run()

    assert raised.value.exit_code == 1
    # a terminal with color on tints numbers and the like, which splits the text
    assert "The viewer could not open." in _ANSI_ESCAPE.sub("", capsys.readouterr().out)
    assert probe.backend is None


def test_a_viewer_that_stopped_on_its_own_says_why_after_the_app_exits(
    probe: AppProbe, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    session = probe.session
    backend = FakeBackend(failure="the viewer thread died")
    monkeypatch.setattr(session, "_create_backend", lambda: backend)
    monkeypatch.setattr(session, "generate_construct", lambda **_: make_state())

    session.run()

    assert "the viewer thread died" in _ANSI_ESCAPE.sub("", capsys.readouterr().out)


def test_what_the_first_generation_logs_is_handed_to_the_app(
    probe: AppProbe, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The log pane does not exist while the model is first generated, so a warning from the generator would otherwise be lost to the terminal the app then covers."""
    session = probe.session
    monkeypatch.setattr(session, "_create_backend", lambda: FakeBackend())

    def generate(**_: Any) -> Any:
        log = logging.getLogger("early.generation")
        log.warning("Light.directional is deprecated.")
        log.warning("only for the file", extra={"file_only": True})
        return make_state()

    monkeypatch.setattr(session, "generate_construct", generate)

    session.run()

    assert probe.logs is not None
    items, dropped = probe.logs.take(10)
    assert dropped == 0
    assert [i.getMessage() for i in items if isinstance(i, logging.LogRecord)] == [
        "Light.directional is deprecated."
    ]


@pytest.mark.parametrize("fails", [False, True], ids=["generated", "failed"])
def test_the_collector_for_the_first_generation_is_removed_afterwards(
    probe: AppProbe, monkeypatch: pytest.MonkeyPatch, fails: bool
) -> None:
    session = probe.session
    monkeypatch.setattr(session, "_create_backend", lambda: FakeBackend())

    def generate(**_: Any) -> Any:
        if fails:
            raise RuntimeError("the generator broke")
        return make_state()

    monkeypatch.setattr(session, "generate_construct", generate)
    before = list(logging.getLogger().handlers)

    if fails:
        with pytest.raises(typer.Exit):
            session.run()
    else:
        session.run()

    assert logging.getLogger().handlers == before


def test_the_keys_from_settings_reach_the_app(probe: AppProbe) -> None:
    probe.session.keys = ReloadedKeySettings(generate=["f11"])

    probe.session._run_tui(LockedBackend(), make_state())

    assert probe.keys is probe.session.keys


def test_the_app_is_told_to_look_after_the_search_index(probe: AppProbe) -> None:
    probe.session._run_tui(LockedBackend(), make_state())

    assert probe.search_index


def test_the_viewer_is_closed_and_unwired_once_the_app_returns(probe: AppProbe) -> None:
    backend = LockedBackend()

    probe.session._run_tui(backend, make_state())

    assert backend.closed
    assert probe.session._sync_hook is None
    assert probe.session._viewer_lock is None


def test_the_viewer_is_closed_even_when_the_app_crashes(probe: AppProbe) -> None:
    probe.fail_with = RuntimeError("terminal gone")
    backend = LockedBackend()

    with pytest.raises(RuntimeError, match="terminal gone"):
        probe.session._run_tui(backend, make_state())

    assert backend.closed
    assert probe.session._sync_hook is None
    assert probe.session._viewer_lock is None


@dataclass
class FakeSim:
    """The part of the classic viewer that loads a model into the simulation."""

    loads: list[tuple[mujoco.MjModel, mujoco.MjData, str]] = field(default_factory=list)

    def load(self, model: mujoco.MjModel, data: mujoco.MjData, path: str) -> None:
        self.loads.append((model, data, path))


@dataclass
class FakeHandle:
    """The classic viewer's handle, backed by a real scene so overlays are really drawn."""

    user_scn: mujoco.MjvScene
    sim: FakeSim = field(default_factory=FakeSim)
    running: bool = True
    syncs: int = 0

    def lock(self) -> AbstractContextManager[Any]:
        return nullcontext()

    def sync(self) -> None:
        self.syncs += 1

    def is_running(self) -> bool:
        return self.running

    def close(self) -> None:
        self.running = False

    def _get_sim(self) -> FakeSim:
        return self.sim


@pytest.fixture
def handle(monkeypatch: pytest.MonkeyPatch) -> FakeHandle:
    state = make_state()
    handle = FakeHandle(user_scn=mujoco.MjvScene(state.model, maxgeom=20))
    monkeypatch.setattr(
        mujoco.viewer, "launch_passive", lambda model, data, **_: handle
    )
    return handle


@pytest.fixture
def backend(tmp_path: Path) -> OpenGLBackend:
    return OpenGLBackend(xml_path=lambda: tmp_path / "trial_000" / "model.xml")


def an_arrow() -> ArrowConfig:
    return ArrowConfig(
        pos=np.zeros(3),
        vec=np.array([1.0, 0.0, 0.0]),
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


def test_starting_opens_the_viewer_on_the_model_and_the_file_it_came_from(
    backend: OpenGLBackend, handle: FakeHandle, tmp_path: Path
) -> None:
    state = make_state()

    backend.start(state)

    assert backend.is_running()
    assert handle.sim.loads == [
        (state.model, state.data, str(tmp_path / "trial_000" / "model.xml"))
    ]
    assert handle.syncs == 1
    assert backend.viewer_lock == handle.lock


def test_a_reload_shows_the_new_model_and_wipes_the_old_overlays(
    backend: OpenGLBackend, handle: FakeHandle
) -> None:
    backend.start(make_state())
    handle.user_scn.ngeom = 5
    reloaded = make_state()

    backend.on_reload(reloaded)

    assert handle.user_scn.ngeom == 0
    assert handle.sim.loads[-1][:2] == (reloaded.model, reloaded.data)
    assert handle.syncs == 2


def test_arrows_and_lines_are_drawn_in_the_viewer_scene_and_replaced_each_step(
    backend: OpenGLBackend, handle: FakeHandle
) -> None:
    state = make_state()
    backend.start(state)

    backend.sync_hook(state, [an_arrow()], [a_line()])
    drawn = handle.user_scn.ngeom
    backend.sync_hook(state, [an_arrow()], [a_line()])

    assert drawn == 2
    assert handle.user_scn.ngeom == drawn
    assert handle.syncs == 3

    backend.sync_hook(state, [], [])
    assert handle.user_scn.ngeom == 0


def test_the_backend_follows_the_viewer_window(
    backend: OpenGLBackend, handle: FakeHandle
) -> None:
    backend.start(make_state())

    handle.running = False

    assert not backend.is_running()


def test_closing_closes_the_viewer_and_lets_go_of_it(
    backend: OpenGLBackend, handle: FakeHandle
) -> None:
    backend.start(make_state())

    backend.close()

    assert not handle.running
    assert not backend.is_running()
    assert backend.viewer_lock is None
    backend.close()


def test_a_backend_that_was_never_started_is_idle(backend: OpenGLBackend) -> None:
    assert not backend.is_running()
    assert backend.viewer_lock is None
    assert backend.connection_info() is None
    backend.pump()
    backend.close()


def test_the_backend_pump_is_wired_for_the_run_control_while_the_app_runs(
    probe: AppProbe,
) -> None:
    backend = LockedBackend()

    probe.session._run_tui(backend, make_state())

    assert probe.seen["pump"] == backend.pump
    assert probe.session.run_control.pump is None


@pytest.fixture
def stepping_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """A user module whose runtime takes a thousand `step`s, counting them in `progress`."""
    (tmp_path / "pause_sim.py").write_text(
        "progress = {'steps': 0}\n\n"
        "def generate(mojo_model, overrides):\n"
        "    return mojo_model\n\n"
        "def runtime(mojo_model, rm, state):\n"
        "    for _ in range(1000):\n"
        "        rm.step(state)\n"
        "        progress['steps'] += 1\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.chdir(tmp_path)
    yield "pause_sim"
    sys.modules.pop("pause_sim", None)


def steps_taken(module: str) -> int:
    return int(sys.modules[module].progress["steps"])


def test_a_real_run_is_held_and_released_by_the_sessions_run_control(
    tmp_path: Path, stepping_module: str
) -> None:
    """The whole path: the session's `RunControl` reaches the `RuntimeManager` it creates, whose `step` is where the user's loop is held."""
    session = make_session(tmp_path, UserInterface.OPENGL)
    session.generator = f"{stepping_module}.generate"
    session.runtime = f"{stepping_module}.runtime"
    session.playback_speed = 0
    session.run_control.pause()
    run = threading.Thread(
        target=session.generate_construct,
        kwargs={"use_runtime": True, "on_reload_callback": None},
        daemon=True,
    )
    run.start()

    time.sleep(0.3)
    assert steps_taken(stepping_module) == 0

    session.run_control.step(5)
    deadline = time.monotonic() + 5
    while steps_taken(stepping_module) < 5:
        assert time.monotonic() < deadline
        time.sleep(0.005)
    time.sleep(0.2)
    assert steps_taken(stepping_module) == 5

    session.run_control.resume()
    run.join(30)
    assert not run.is_alive()
    assert steps_taken(stepping_module) == 1000


def test_a_real_run_pauses_itself_at_its_target_and_the_controller_is_told(
    tmp_path: Path, stepping_module: str
) -> None:
    session = make_session(tmp_path, UserInterface.OPENGL)
    session.generator = f"{stepping_module}.generate"
    session.runtime = f"{stepping_module}.runtime"
    session.playback_speed = 0
    reasons: list[str | None] = []
    session.run_control.on_hold = reasons.append
    session.run_control.run_until(RunTarget(TargetKind.STEP, 20))
    run = threading.Thread(
        target=session.generate_construct,
        kwargs={"use_runtime": True, "on_reload_callback": None},
        daemon=True,
    )
    run.start()

    deadline = time.monotonic() + 5
    while not session.run_control.paused:
        assert time.monotonic() < deadline
        time.sleep(0.005)
    time.sleep(0.2)

    assert steps_taken(stepping_module) == 20
    assert len(reasons) == 1
    reason = reasons[0]
    assert reason is not None
    assert reason.startswith("reached step 20 (time ")
    session.run_control.resume()
    run.join(30)
    assert not run.is_alive()
    assert steps_taken(stepping_module) == 1000


_KEYED_GENERATOR = """
import mujoco_mojo as mojo


def generate(mojo_model: mojo.MojoModel, *args, **kwargs) -> mojo.MojoModel:
    mojo_model.us = mojo.UnitSystem.si()
    mojo_model.mjcf.worldbody = mojo.WorldBody(
        bodies=[
            mojo.Body(
                name=mojo.BodyName("arm"),
                joints=[mojo.Joint(name=mojo.JointName("hinge"))],
                geoms=[mojo.GeomSphere(size=0.1)],
            )
        ]
    )
    hinge = mojo.JointName("hinge")
    mojo_model.mjcf.keyframes = [
        mojo.Keyframe(
            keys=[
                mojo.Key(
                    name=mojo.KeyName("rest"),
                    initial=True,
                    states=[mojo.JointState(joint=hinge, qpos=0.1)],
                ),
                mojo.Key(
                    name=mojo.KeyName("raised"),
                    states=[mojo.JointState(joint=hinge, qpos=1.2)],
                ),
            ]
        )
    ]
    return mojo_model
"""


def test_a_generation_starts_from_the_session_key_and_records_the_model_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "keyed_generator.py").write_text(_KEYED_GENERATOR)
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    session = make_session(tmp_path, UserInterface.OPENGL)
    session.generator = "keyed_generator.generate"

    state = session.generate_construct(use_runtime=False, on_reload_callback=None)
    assert session.key_names == ("rest", "raised")
    assert session.initial_key == "rest"
    np.testing.assert_allclose(state.data.qpos, (0.1,))

    for start_key in ("raised", "1"):
        session.start_key = start_key
        state = session.generate_construct(use_runtime=False, on_reload_callback=None)
        np.testing.assert_allclose(state.data.qpos, (1.2,))


_ARGUMENT_GENERATOR = """
from pathlib import Path

import mujoco_mojo as mojo


def generate(mojo_model: mojo.MojoModel, overrides, *args, mode="slow") -> mojo.MojoModel:
    Path("seen.txt").write_text(repr((args, mode)))
    mojo_model.us = mojo.UnitSystem.si()
    return mojo_model
"""


def test_arguments_changed_between_runs_reach_the_generator_and_the_job_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "argument_generator.py").write_text(_ARGUMENT_GENERATOR)
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    session = make_session(tmp_path, UserInterface.OPENGL)
    session.generator = "argument_generator.generate"
    session.record = True
    session.args = ["a"]
    session.kwargs = {"mode": "slow"}
    session.generate_construct(use_runtime=False, on_reload_callback=None)

    session.args = ["b", 2]
    session.kwargs = {"mode": "fast"}
    session.generate_construct(use_runtime=False, on_reload_callback=None)

    assert (tmp_path / "seen.txt").read_text() == repr((("b", 2), "fast"))
    status = json.loads((session.workdir / JOB_STATUS_FNAME).read_text())
    assert status["args_used"] == ["b", 2]
    assert status["kwargs_used"] == {"mode": "fast"}


_CHECKED_SIM = """
import polars as pl

import mujoco_mojo as mojo
from mujoco_mojo.utils.defaults import TIME_COLUMN_NAME


def generate(mojo_model, overrides, limit=1.0):
    mojo_model.us = mojo.UnitSystem.si()
    mojo_model.sample_dist(
        mojo.NormalDistribution(
            name=mojo.DistName("gain"), nominal=2.0, mu=2.0, sigma=0.1
        )
    )
    return mojo_model


def ran_long(mojo_model, state, df):
    assert df is not None
    end = df[TIME_COLUMN_NAME].max()
    return end >= 0.1, f"ended at t={end:.3f}"


def runtime(mojo_model, rm, state, limit=1.0):
    rm.add_requirement(ran_long)
    rm.add_requirement(
        lambda m, s, df: (s.data.time < limit, f"t={s.data.time:.3f}"),
        name="under_limit",
        every=1,
        terminate_on_fail=True,
    )
    with rm:
        for _ in range(100):
            rm.step(state)
    mojo_model.sample_dist(
        mojo.NormalDistribution(
            name=mojo.DistName("late"), nominal=1.0, mu=1.0, sigma=0.1
        )
    )


def score(mojo_model, telemetry, state, limit=1.0):
    return float(pl.read_parquet(telemetry)[TIME_COLUMN_NAME].max()) * 10


def measured(mojo_model, rm, state):
    rm.add_metric(lambda m, s, df: s.data.time, name="end_time", upper=1.0)
    with rm:
        for _ in range(10):
            rm.step(state)


def breaks(mojo_model, rm, state):
    mojo_model.sample_dist(
        mojo.NormalDistribution(
            name=mojo.DistName("late"), nominal=1.0, mu=1.0, sigma=0.1
        )
    )
    raise RuntimeError("broke")
"""


@pytest.fixture
def checked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[MojoReloaded]:
    """A session whose runtime takes 100 steps of 2 ms and registers an end-of-trial requirement (`ran_long`) and a live one that ends the run on failing (`under_limit`)."""
    (tmp_path / "checked_sim.py").write_text(_CHECKED_SIM)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.chdir(tmp_path)
    session = make_session(tmp_path, UserInterface.OPENGL)
    session.generator = "checked_sim.generate"
    session.runtime = "checked_sim.runtime"
    yield session
    sys.modules.pop("checked_sim", None)


def run_once(session: MojoReloaded, use_runtime: bool = True) -> None:
    session.generate_construct(use_runtime=use_runtime, on_reload_callback=None)


def trial_status(session: MojoReloaded) -> dict[str, Any]:
    return json.loads((session.trial_dir_for(0) / TRIAL_STATUS_FNAME).read_text())


def test_requirements_are_checked_and_recorded_with_the_trial(
    checked: MojoReloaded,
) -> None:
    checked.record = True
    run_once(checked)

    assert [(r.name, r.passed) for r in checked.requirement_results] == [
        ("ran_long", True),
        ("under_limit", True),
    ]
    status = trial_status(checked)
    assert status["completion"] == "success"
    assert [r["name"] for r in status["requirements"]] == ["ran_long", "under_limit"]


def test_metrics_are_recorded_with_the_trial_and_listed_with_the_requirements(
    checked: MojoReloaded,
) -> None:
    checked.runtime = "checked_sim.measured"
    checked.record = True
    run_once(checked)

    status = trial_status(checked)
    [metric] = status["metrics"]
    assert (metric["name"], metric["value"]) == ("end_time", pytest.approx(0.02))
    assert [(r["name"], r["passed"]) for r in status["requirements"]] == [
        ("end_time", True)
    ]
    assert [s.name for s in checked.requirement_states()] == ["end_time"]


def test_what_a_runtime_draws_is_saved_when_it_raises(checked: MojoReloaded) -> None:
    checked.runtime = "checked_sim.breaks"

    with pytest.raises(RuntimeError, match="broke"):
        run_once(checked)

    saved = json.loads((checked.trial_dir_for(0) / NAMED_VALUES_FNAME).read_text())
    assert "late" in saved
    assert "late" in checked.named_values


def test_a_failing_live_requirement_ends_the_run_and_the_trial_is_terminated(
    checked: MojoReloaded,
) -> None:
    checked.record = True
    checked.kwargs = {"limit": 0.05}

    with pytest.raises(rt.RequirementTerminated):
        run_once(checked)

    failed = {r.name for r in checked.requirement_results if not r.passed}
    assert "under_limit" in failed
    status = trial_status(checked)
    assert status["completion"] == "terminated"
    assert status["step"] == "done"


def test_an_unrecorded_run_still_gives_its_checks_telemetry_and_leaves_the_recorded_trial_alone(
    checked: MojoReloaded,
) -> None:
    telemetry = rt.SignalManager.default_output_name()
    checked.record = True
    run_once(checked)
    recorded = checked.trial_dir_for(0) / telemetry
    before = recorded.read_bytes()

    checked.record = False
    run_once(checked)

    assert recorded.read_bytes() == before
    assert (checked.workdir / UNRECORDED_DIR / telemetry).exists()
    # `ran_long` asserts it was given the telemetry
    assert all(r.passed for r in checked.requirement_results)


def test_the_objective_scores_each_run_from_its_telemetry(
    checked: MojoReloaded,
) -> None:
    checked.objective = "checked_sim.score"

    run_once(checked)
    assert checked.objective_score == pytest.approx(2.0, abs=0.05)

    # generating only runs nothing to score
    run_once(checked, use_runtime=False)
    assert checked.objective_score is None


def test_a_broken_objective_leaves_the_run_unscored_but_finished(
    checked: MojoReloaded, tmp_path: Path
) -> None:
    (tmp_path / "bad_score.py").write_text(
        "def score(mojo_model, telemetry, state):\n    raise RuntimeError('no score')\n"
    )
    checked.objective = "bad_score.score"
    try:
        run_once(checked)
    finally:
        sys.modules.pop("bad_score", None)

    assert checked.objective_score is None
    assert len(checked.requirement_results) == 2


def test_a_pin_outranks_the_overrides_file_and_what_the_runtime_draws_is_saved(
    checked: MojoReloaded, tmp_path: Path
) -> None:
    run_once(checked)
    assert list(checked.named_values) == ["gain", "late"]
    saved = json.loads((checked.trial_dir_for(0) / NAMED_VALUES_FNAME).read_text())
    assert "late" in saved

    overrides = NamedValueDict[Any]()
    overrides.update(
        checked.named_values["gain"].model_copy(
            update={"stored_value": np.array([3.0])}
        )
    )
    checked.overrides_path = tmp_path / "overrides.json"
    checked.overrides_path.write_text(overrides.model_dump_json())
    run_once(checked, use_runtime=False)
    assert np.asarray(checked.named_values["gain"].stored_value).tolist() == [3.0]
    assert checked.file_overrides == frozenset({"gain"})

    checked.pins = {"gain": pinned_value("gain", 5, checked.named_values["gain"])}
    run_once(checked, use_runtime=False)
    assert np.asarray(checked.named_values["gain"].stored_value).tolist() == [5.0]
    # the model draws into what it is given, so the pin itself is left as it was
    assert np.asarray(checked.pins["gain"].stored_value).tolist() == [5.0]


def test_requirement_states_follow_the_last_run(checked: MojoReloaded) -> None:
    assert checked.requirement_states() == []

    run_once(checked)

    states = {s.name: s for s in checked.requirement_states()}
    assert (states["ran_long"].every, states["ran_long"].checked_at) == (None, None)
    under = states["under_limit"]
    assert under.verdict is True
    assert under.checked_at is not None and under.checked_at > 0.1

    run_once(checked, use_runtime=False)
    assert checked.requirement_states() == []


def test_a_reload_follows_a_module_that_is_imported_only_for_a_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "reload_value_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "meta.py").write_text("UNITS = 1\n")
    (package / "table.py").write_text("from .meta import UNITS\n")
    (package / "sim.py").write_text(
        "from .meta import UNITS\nfrom .table import UNITS as T\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        sim = importlib.import_module("reload_value_pkg.sim")

        # table asks for a name that only exists after meta is reloaded
        (package / "meta.py").write_text("UNITS = 1\nNAME = 'table'\n")
        (package / "table.py").write_text("from .meta import NAME, UNITS\n")
        session_module.recursive_reload(sim, tmp_path)

        assert sys.modules["reload_value_pkg.table"].NAME == "table"
    finally:
        for name in [n for n in sys.modules if n.startswith("reload_value_pkg")]:
            del sys.modules[name]


@pytest.mark.parametrize(
    ("name", "is_library"),
    [
        ("mujoco_mojo", True),
        ("mujoco_mojo.utils.layers.cli", True),
        ("stochas", True),
        ("stochas.unit_system", True),
        ("mujoco_mojo.examples", False),
        ("mujoco_mojo.examples.foosball.meta", False),
        ("mujoco_mojo_extras", False),
        ("stochastic_model", False),
        ("foosball.meta", False),
    ],
)
def test_a_reload_treats_mojo_itself_as_a_library_but_not_its_examples(
    name: str, is_library: bool, tmp_path: Path
) -> None:
    source = tmp_path / "module.py"
    source.write_text("")
    module = ModuleType(name)
    module.__file__ = str(source)

    # the file is under the project root, as Mojo's own source is in its checkout
    assert session_module._is_project_module(module, tmp_path) is not is_library


def test_a_reload_does_not_reload_the_mojo_module_that_a_value_came_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "unit_user.py").write_text("US = None\n")
    # a stand-in for `stochas.unit_system`, whose source is under the project root in Mojo's checkout
    units_file = tmp_path / "fake_units.py"
    units_file.write_text("")
    units = ModuleType("stochas.fake_units")
    units.__file__ = str(units_file)
    monkeypatch.setitem(sys.modules, "stochas.fake_units", units)
    monkeypatch.syspath_prepend(str(tmp_path))

    class Descriptor:
        pass

    Descriptor.__module__ = "stochas.fake_units"
    try:
        user = importlib.import_module("unit_user")
        # `US` points at the module of its class, not at the file that made it
        vars(user)["US"] = Descriptor()

        # reloading the stand-in would raise, as it has no spec to be found by
        session_module.recursive_reload(user, tmp_path)

        assert sys.modules["stochas.fake_units"] is units
    finally:
        sys.modules.pop("unit_user", None)


def test_the_functions_are_listed_by_role(checked: MojoReloaded) -> None:
    assert checked.function_paths() == {
        "generator": "checked_sim.generate",
        "runtime": "checked_sim.runtime",
        "objective": None,
    }


def test_a_new_runtime_is_used_by_the_next_run(checked: MojoReloaded) -> None:
    checked.set_function("runtime", "checked_sim.measured")
    run_once(checked)

    assert [r.name for r in checked.requirement_results] == ["end_time"]


def test_a_runtime_can_be_added_to_a_session_that_started_without_one(
    checked: MojoReloaded,
) -> None:
    checked.runtime = None
    run_once(checked)
    assert checked.requirement_results == []

    checked.set_function("runtime", "checked_sim.measured")
    run_once(checked)

    assert [r.name for r in checked.requirement_results] == ["end_time"]


def test_a_new_objective_scores_the_next_run(checked: MojoReloaded) -> None:
    checked.set_function("objective", "checked_sim.score")
    run_once(checked)

    assert checked.objective == "checked_sim.score"
    assert checked.objective_score == pytest.approx(2.0, abs=0.05)


def test_a_new_generator_is_taken(checked: MojoReloaded, tmp_path: Path) -> None:
    (tmp_path / "other_sim.py").write_text(
        "def build(mojo_model, overrides):\n    return mojo_model\n"
    )
    try:
        checked.set_function("generator", "other_sim.build")
    finally:
        sys.modules.pop("other_sim", None)

    assert checked.generator == "other_sim.build"


@pytest.mark.parametrize("role", ["runtime", "objective"])
def test_the_runtime_and_the_objective_can_be_removed(
    checked: MojoReloaded, role: Any
) -> None:
    checked.objective = "checked_sim.score"

    checked.set_function(role, None)

    assert checked.function_paths()[role] is None


def test_the_generator_cannot_be_removed(checked: MojoReloaded) -> None:
    with pytest.raises(ValueError, match="generator is needed"):
        checked.set_function("generator", None)

    assert checked.generator == "checked_sim.generate"


def test_a_session_that_loads_a_saved_config_has_no_generator_to_change(
    checked: MojoReloaded, tmp_path: Path
) -> None:
    checked.generator = None
    checked.config_path = tmp_path / "config.json"

    with pytest.raises(ValueError, match="saved config"):
        checked.set_function("generator", "checked_sim.generate")

    assert checked.generator is None


@pytest.mark.parametrize(
    ("path", "reason"),
    [
        ("no_such_module.fn", "Could not find module"),
        ("checked_sim.no_such_function", "not found"),
        ("checked_sim.TIME_COLUMN_NAME", "not callable"),
        ("checked_sim", "Could not find module"),
    ],
)
def test_a_path_that_does_not_load_is_refused_and_changes_nothing(
    checked: MojoReloaded,
    path: str,
    reason: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    before = checked.function_paths()

    with pytest.raises(ValueError, match=reason):
        checked.set_function("objective", path)

    assert checked.function_paths() == before
    # a refused path is reported to the caller, not printed or turned into an exit
    assert capsys.readouterr().out == ""


def test_a_module_that_fails_to_import_is_refused_with_its_error(
    checked: MojoReloaded, tmp_path: Path
) -> None:
    (tmp_path / "broken_sim.py").write_text("raise RuntimeError('does not import')\n")
    try:
        with pytest.raises(ValueError, match="does not import"):
            checked.set_function("runtime", "broken_sim.runtime")
    finally:
        sys.modules.pop("broken_sim", None)

    assert checked.runtime == "checked_sim.runtime"


def test_a_path_in_use_by_another_function_is_refused(checked: MojoReloaded) -> None:
    with pytest.raises(ValueError, match="assigned to both"):
        checked.set_function("objective", "checked_sim.runtime")

    assert checked.objective is None


def test_giving_a_function_the_path_it_already_has_is_allowed(
    checked: MojoReloaded,
) -> None:
    checked.set_function("runtime", "checked_sim.runtime")

    assert checked.runtime == "checked_sim.runtime"


def test_two_functions_with_one_path_fail_validation() -> None:
    with pytest.raises(ValueError, match="assigned to both 'runtime' and 'objective'"):
        session_module.check_distinct_functions(
            {"generator": "a.b", "runtime": "a.c", "objective": "a.c"}
        )

    session_module.check_distinct_functions(
        {"generator": "a.b", "runtime": None, "objective": None}
    )


def test_a_job_status_names_the_functions_the_last_run_used(
    checked: MojoReloaded,
) -> None:
    checked.record = True
    checked.set_function("runtime", "checked_sim.measured")
    run_once(checked)

    status = json.loads((checked.workdir / JOB_STATUS_FNAME).read_text())
    assert status["runtime"][0] == "measured"
