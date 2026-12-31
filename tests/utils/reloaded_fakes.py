# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Stand-ins for the session and viewer, so the Reloaded controller and terminal UI can be driven without a model, a physics run, or a window."""

import threading
import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
from numpydantic import NDArray

import mujoco_mojo.runtime as rt

from mujoco_mojo.mj_state import MjState
from mujoco_mojo.stochas import NamedValue
from mujoco_mojo.utils.layers.reloaded.backends.base import (
    ConnectionInfo,
    ViewerControls,
)
from mujoco_mojo.utils.layers.reloaded.controller import (
    ControllerEvent,
    FunctionRole,
    LogEvent,
    ReloadedController,
    RunState,
)
from mujoco_mojo.utils.layers.reloaded.session import OnReloadCallback
from mujoco_mojo.utils.statusing import MetricResult, RequirementResult
from mujoco_mojo.visualization import ArrowConfig, LineConfig


def make_state() -> MjState:
    model = mujoco.MjModel.from_xml_string("<mujoco/>")
    return MjState(model=model, data=mujoco.MjData(model))


@dataclass
class FakeSession:
    """Satisfies `ReloadedSession`. `generation_behavior` runs inside `generate_construct` once the model is published, and `behavior` stands in for the runtime, which like the real session only runs when asked for and a runtime exists."""

    runtime: str | None = "sim.runtime"
    workdir: Path = Path("workdir")
    seed: int | None = None
    trial_num: int = 0
    watch: bool = False
    record: bool = False
    playback_speed: float = 1.0
    stop_event: threading.Event = field(default_factory=threading.Event)
    run_control: rt.RunControl = field(default_factory=rt.RunControl)
    output_sink: Callable[[str], None] | None = None
    start_key: str | None = None
    overrides_path: Path | None = None
    key_names: tuple[str, ...] = ()
    initial_key: str | None = None
    args: list[Any] = field(default_factory=list)
    kwargs: dict[str, Any] = field(default_factory=dict)
    generator: str | None = "sim.generate"
    objective: str | None = None
    function_error: str | None = None
    """When set, `set_function` refuses with this reason, as the real session does for a path that does not import."""
    pins: dict[str, NamedValue[NDArray]] = field(default_factory=dict)
    named_values: dict[str, NamedValue[NDArray]] = field(default_factory=dict)
    file_overrides: frozenset[str] = frozenset()
    requirement_results: list[RequirementResult] = field(default_factory=list)
    metric_results: list[MetricResult] = field(default_factory=list)
    objective_score: float | None = None
    live_requirements: list[rt.RequirementState] = field(default_factory=list)
    """What `requirement_states` gives, which a test sets as a run goes."""

    generation_behavior: Callable[["FakeSession"], object] | None = None
    behavior: Callable[["FakeSession"], object] | None = None
    calls: list[bool] = field(default_factory=list)
    """The `use_runtime` flag of every call, in order."""
    started_from: list[str | None] = field(default_factory=list)
    """The `start_key` each call was made with, in order."""
    started: threading.Event = field(default_factory=threading.Event)
    """Set each time a call has published its model."""

    def requirement_states(self) -> list[rt.RequirementState]:
        return list(self.live_requirements)

    def set_function(self, role: FunctionRole, path: str | None) -> None:
        if self.function_error is not None:
            raise ValueError(self.function_error)
        if path is None and role == "generator":
            raise ValueError("A generator is needed to build the model.")
        setattr(self, role, path)

    def generate_construct(
        self, use_runtime: bool, on_reload_callback: OnReloadCallback | None
    ) -> MjState:
        # like the real session, the results are the current run's
        self.requirement_results = []
        self.metric_results = []
        self.objective_score = None
        self.live_requirements = []
        self.calls.append(use_runtime)
        self.started_from.append(self.start_key)
        state = make_state()
        if on_reload_callback is not None:
            on_reload_callback(state)
        self.started.set()
        if self.generation_behavior is not None:
            self.generation_behavior(self)
        if use_runtime and self.runtime and self.behavior is not None:
            self.behavior(self)
        return state


@dataclass
class SteppingRuntime:
    """Stands in for a runtime function: it takes steps the way `RuntimeManager.step` does, asking the run control before each one, so a test can pause it, step it, and stop it."""

    limit: int = 1_000_000
    step_time: float = 0.01
    """How much simulation time each step adds."""
    steps: int = 0
    """How many steps have been taken."""

    def __call__(self, session: FakeSession) -> None:
        for _ in range(self.limit):
            session.run_control.wait_while_paused(
                session.stop_event, self.steps * self.step_time, self.steps
            )
            if session.stop_event.is_set():
                raise rt.SimulationStopped("stopped")
            self.steps += 1
            time.sleep(0.001)


@dataclass
class FakeBackend:
    """Satisfies `ViewerBackend` and records what it was asked to show."""

    info: ConnectionInfo | None = None
    reloads: list[MjState] = field(default_factory=list)
    started: bool = False
    closed: bool = False
    controls: ViewerControls | None = None
    """What the viewer's buttons were handed."""
    controls_at_start: ViewerControls | None = None
    """What the viewer had been handed by the time it started."""
    failure: str | None = None
    start_error: Exception | None = None
    """Raised by `start`, as a viewer that cannot come up would."""

    def attach(self, controls: ViewerControls) -> None:
        self.controls = controls

    def start(self, state: MjState) -> None:
        if self.start_error is not None:
            raise self.start_error
        self.controls_at_start = self.controls
        self.started = True
        self.reloads.append(state)

    def close(self) -> None:
        self.closed = True

    def is_running(self) -> bool:
        return not self.closed

    def on_reload(self, state: MjState) -> None:
        self.reloads.append(state)

    def sync_hook(
        self, state: MjState, arrows: list[ArrowConfig], lines: list[LineConfig]
    ) -> None:
        pass

    @property
    def viewer_lock(self) -> Callable[[], AbstractContextManager[Any]] | None:
        return None

    def pump(self) -> None:
        pass

    def connection_info(self) -> ConnectionInfo | None:
        return self.info


@dataclass
class EventLog:
    """Thread safe sink that remembers every controller event and lets a test wait for one."""

    events: list[ControllerEvent] = field(default_factory=list)
    _condition: threading.Condition = field(
        default_factory=threading.Condition, init=False, repr=False
    )

    def __call__(self, event: ControllerEvent) -> None:
        with self._condition:
            self.events.append(event)
            self._condition.notify_all()

    def wait_for(
        self,
        predicate: Callable[[list[ControllerEvent]], bool],
        timeout: float = 5.0,
    ) -> bool:
        with self._condition:
            return self._condition.wait_for(
                lambda: predicate(self.events), timeout=timeout
            )

    def messages(self) -> list[str]:
        with self._condition:
            return [e.message for e in self.events if isinstance(e, LogEvent)]


def wait_idle(controller: ReloadedController, timeout: float = 5.0) -> None:
    """Blocks until the controller has no job running, failing if it takes longer than `timeout`."""
    deadline = time.monotonic() + timeout
    while controller.status().state is not RunState.IDLE:
        if time.monotonic() > deadline:
            raise TimeoutError("controller did not return to idle")
        time.sleep(0.01)
