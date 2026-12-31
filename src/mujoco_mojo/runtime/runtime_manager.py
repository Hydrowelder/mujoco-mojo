# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The manager that steps a simulation with its loads, recordings and requirements."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, nullcontext
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Protocol, Self, runtime_checkable

import mujoco

from mujoco_mojo.mj_state import MjState
from mujoco_mojo.runtime.load import Load
from mujoco_mojo.runtime.metric import MetricFn
from mujoco_mojo.runtime.requirement import RequirementSpec
from mujoco_mojo.runtime.requirements_manager import (
    RequirementFn,
    RequirementsManager,
    SimulationStopped,
)
from mujoco_mojo.runtime.run_control import RunControl
from mujoco_mojo.runtime.signal_manager import SignalManager
from mujoco_mojo.runtime.stage_loads import StagedLoads
from mujoco_mojo.runtime.tracer import Tracer
from mujoco_mojo.runtime.video_recorder import VideoRecorder
from mujoco_mojo.stochas import BaseDict, UnitDescriptor
from mujoco_mojo.typing import Direction
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.proximity import Proximity
from mujoco_mojo.utils.statusing import MetricResult, RequirementResult
from mujoco_mojo.visualization import ArrowConfig, LineConfig

if TYPE_CHECKING:
    from mujoco_mojo.mojo_model import MojoModel

logger = get_logger(__name__)

__all__ = ["RuntimeManager", "SimulationStopped"]

_current: ContextVar[RuntimeManager] = ContextVar("_current_runtime_manager")


@runtime_checkable
class SyncHook(Protocol):
    """What a live viewer gives a `RuntimeManager` to be called with after every step."""

    def __call__(
        self,
        state: MjState,
        arrows: list[ArrowConfig],
        lines: list[LineConfig],
    ) -> Any: ...


@dataclass
class RuntimeManager:
    """Drives a simulation: each `step` applies the loads, records telemetry and video, advances the physics and runs the live requirements. Use it as a context manager, which saves what was recorded and runs the end-of-trial checks on exit."""

    signal_manager: SignalManager | None = None
    """Records telemetry each step and writes it to disk. `None` records none, and the requirements and metrics are then given no telemetry."""

    results_dir: Path | None = None
    """The folder the end-of-trial `requirements.json` and `metrics.json` are written to. `None` uses the folder of the signal manager's file, and with neither the results are kept in memory only."""

    loads: list[Load] = field(default_factory=list)
    """Forces and controls applied each step, in the order they were registered."""

    proximities: list[Proximity] = field(default_factory=list)
    """Proximity checks, whose lines are drawn on videos and in a live viewer."""

    tracers: list[Tracer] = field(default_factory=list)
    """Trails drawn behind objects on videos and in a live viewer."""

    video_recorders: list[VideoRecorder] = field(default_factory=list)
    """Videos captured as the run goes and saved when the `with` block exits."""

    requirements: RequirementsManager = field(default_factory=RequirementsManager)
    """The pass/fail checks and metrics of this run, and their results."""

    playback_speed: float = 1.0
    """How much simulation time `step` lets pass per second of wall time, sleeping to hold the run back, whether or not a viewer is attached. 1 is real time for a model in seconds, and 0 runs as fast as possible."""

    _start_wall_time: float = field(default_factory=time.time, init=False)
    """The wall time that pacing measures from, which pairs with `_start_sim_time`."""

    _start_sim_time: float = field(default=0.0, init=False)
    """The simulation time that pacing measures from."""

    _sync_hook: SyncHook | None = None
    """Called after each step with the state and the overlays to draw, which keeps a live viewer up to date."""

    _viewer_lock: Callable[[], AbstractContextManager[Any]] | None = None
    """Gives the lock held while `step` changes the model and data, since a viewer's thread may read them at any time."""

    _skip_recording: bool = False
    """Turns off the capture of telemetry and video frames. See `recording`."""

    _needs_telemetry: bool = False
    """Captures telemetry while `_skip_recording` is set, for an objective that reads it once the run ends. Registered requirements and metrics do the same on their own."""

    _stop_event: threading.Event | None = None
    """Set from another thread to make the next `step` raise `SimulationStopped`."""

    _run_control: RunControl | None = None
    """Pause, step and speed requests from a user interface, read at the start of every `step`."""

    _resolved: bool = False
    """Whether the loads' IDs have been resolved against the compiled model."""

    _context_token: Token[RuntimeManager] | None = field(
        default=None, init=False, repr=False
    )
    """Restores the previous `RuntimeManager.current()` when the `with` block exits."""

    _mojo_model: MojoModel | None = field(default=None, init=False, repr=False)
    """The trial's model, which requirements and metrics are given. They are not evaluated while it is `None`."""

    _last_state: MjState | None = field(default=None, init=False, repr=False)
    """The state of the latest `step`, which end-of-trial evaluation reads and a speed change anchors to."""

    _steps_taken: int = field(default=0, init=False, repr=False)
    """The number of physics steps taken, which a `RunTarget` in steps is compared against."""

    # --- backward-compat shims (thin delegation to self.requirements) ---

    @property
    def _requirements(self) -> BaseDict[RequirementSpec]:
        return self.requirements._requirements

    @property
    def requirement_results(self) -> list[RequirementResult]:
        """The results of the requirements."""
        return self.requirements.results

    @property
    def metric_results(self) -> list[MetricResult]:
        """The results of the metrics."""
        return self.requirements.metric_results

    @property
    def recording(self) -> bool:
        """Whether telemetry and video frames are currently being captured (the `reloaded` `record` setting flips this via `_skip_recording`). Runtime code can check this before doing optional recording work that `step()` doesn't already gate, e.g. registering a `VideoRecorder` or calling `snapshot`."""
        return not self._skip_recording

    @property
    def _capturing_telemetry(self) -> bool:
        """Whether this step's signals are captured: while recording, and otherwise when something reads them once the run ends, as end-of-trial requirements, metrics, and an objective do."""
        return (
            self.recording
            or self._needs_telemetry
            or self.requirements.has_end_of_trial_checks
        )

    def set_playback_speed(self, speed: float) -> None:
        """Changes the speed of a run in progress. Pacing is anchored again at the current simulation time, so the run carries on at the new speed from here rather than racing or stalling to make up for the old one."""
        if self._last_state is not None:
            self._start_sim_time = self._last_state.data.time
            self._start_wall_time = time.time()
        self.playback_speed = speed

    # --- context manager ---

    def __enter__(self) -> Self:
        """Prime the model and prepare results. Also makes this instance available via `RuntimeManager.current()` for the duration of the `with` block."""
        self._context_token = _current.set(self)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Ensure all telemetry is flushed even if the simulation crashed.

        Also saves recordings

        Raises:
            RuntimeError: If it was never entered.

        """
        if self._context_token is None:
            raise RuntimeError("The runtime manager was exited without being entered")
        _current.reset(self._context_token)
        self._context_token = None

        if self.signal_manager:
            self.signal_manager.close()

        if self.video_recorders:
            self.save_recordings()

        controlled_exit = exc_type is None or (
            exc_type is not None and issubclass(exc_type, SimulationStopped)
        )
        if (
            controlled_exit
            and self.requirements.has_end_of_trial_checks
            and self._mojo_model is not None
            and self._last_state is not None
        ):
            self.requirements.run_end_of_trial_evaluation(
                self._last_state,
                signal_manager=self.signal_manager,
                mojo_model=self._mojo_model,
                results_dir=self.results_dir,
            )

    @classmethod
    def current(cls) -> RuntimeManager:
        """Returns the `RuntimeManager` of the innermost enclosing `with` block. Raises if called outside of one."""
        try:
            return _current.get()
        except LookupError:
            msg = "No active RuntimeManager context. Call this from within a `with runtime_manager as rm:` block, or pass the runtime_manager/signal_manager explicitly."
            logger.error(msg)
            raise RuntimeError(msg) from None

    def save_recordings(self) -> None:
        """Writes the videos that have frames."""
        # a recorder can be registered without ever capturing a frame (e.g. this
        # run had recording disabled) - save()/close() below are no-ops for those,
        # but the log shouldn't claim work was done that wasn't
        n_with_frames = sum(1 for r in self.video_recorders if r.frame_count > 0)
        if n_with_frames:
            logger.info(f"Saving {n_with_frames} videos in parallel...")

        # each renderer's GL context is current on this thread, the one that ran the simulation, so it
        # has to be freed here and not on the pool's threads. encoding below never touches the renderer
        for recorder in self.video_recorders:
            recorder.close_renderer()

        def _save_and_close(recorder: VideoRecorder) -> None:
            recorder.save()
            recorder.close()

        with ThreadPoolExecutor() as executor:
            for recorder in self.video_recorders:
                executor.submit(_save_and_close, recorder)

        if n_with_frames:
            logger.info("All video encoding tasks complete.")

    def resolve(self, state: MjState) -> None:
        """Call this once after mj_loadXML to prime the caches."""
        for load in self.loads:
            load.resolve_ids(state)
        self._resolved = True

    def add_load(self, load: Load) -> None:
        """Registers a load to apply each step."""
        for _l in self.loads:
            if load.name == _l.name:
                logger.warning(
                    f"Load with name {load.name} has already been registered"
                )
        self.loads.append(load)

    def add_proximity(self, proximity: Proximity) -> None:
        """Registers a proximity to measure each step."""
        if any(p.name == proximity.name for p in self.proximities):
            logger.warning(
                f"A proximity named {proximity.name} has already been registered, so the two log to the same signals. Give one a `name`"
            )

        self.proximities.append(proximity)

    def add_video_recorder(self, video_recorder: VideoRecorder) -> None:
        """Registers a video recorder."""
        self.video_recorders.append(video_recorder)

    def remove_video_recorder(self, video_recorder: VideoRecorder) -> None:
        """Takes a registered recorder out, so it no longer captures frames or saves a file. Raises `ValueError` if it was not registered here."""
        # by identity, since two recorders that are equal field for field are still two recorders
        for index, registered in enumerate(self.video_recorders):
            if registered is video_recorder:
                del self.video_recorders[index]
                return
        raise ValueError(
            "This video recorder is not registered to this runtime manager."
        )

    def add_tracer(self, tracer: Tracer) -> None:
        """Registers a tracer."""
        self.tracers.append(tracer)

    # --- requirements API ---

    def add_requirement(
        self,
        fn: RequirementFn,
        *,
        name: str | None = None,
        comment: str = "",
        use_docstring: bool = True,
        every: int | None = None,
        terminate_on_fail: bool = False,
        terminate_on_pass: bool = False,
        latch_on_fail: bool = True,
        latch_on_pass: bool = False,
        post_result: bool = True,
    ) -> None:
        """Register a named pass/fail check evaluated at end of trial and optionally during simulation.

        Args:
            fn: Callable `(MojoModel, MjState, MojoDataFrame | None) -> (passed, message)` where `passed` is `True`, `False`, or `None` (undetermined; only meaningful during live checks).
            name: Label for this check in results and telemetry. Defaults to `fn.__name__` when omitted or empty.
            comment: What the check is for, in markdown. The Dojo shows it beside the requirement's name when you pick the requirement. Left empty it is the function's docstring.
            use_docstring: Whether the function's docstring is the comment when none is given. A `comment` that is given always wins. Turn it off for a docstring that is not meant to be shown.
            every: If `None` (default), the check runs once at end of trial. If set to N, the check also runs every N steps during simulation, posting a telemetry signal under `Requirements/{name}:result`. N below 1 raises `ValueError`.
            terminate_on_fail: When `every` is set, a failing live check raises `RequirementTerminated` and the trial is marked `TERMINATED` (a requirement failure).
            terminate_on_pass: When `every` is set, a passing live check raises `RequirementSatisfied` and the trial completes early as a normal success (subject to the other requirements).
            latch_on_fail: When `every` is set, once a live check fails, `fn` is never called again (live or end-of-trial); the failing verdict is replayed. Defaults to `True` since it's a pure compute-saving option: a live failure already dooms the trial regardless of anything that happens afterward, so nothing about the outcome changes. Pass `False` to keep calling `fn` after a failure anyway (e.g. for logging/telemetry from later steps).
            latch_on_pass: When `every` is set, once a live check passes, `fn` is never called again; the passing verdict is replayed for the rest of the trial. Unlike `latch_on_fail`, this changes the outcome: without it, a later `False` would still fail the requirement even after an earlier `True` (any live failure is sticky); with it, no evaluation after the pass can ever produce that later failure. Defaults to `False` for this reason.
            post_result: Post a telemetry column to the signal manager after evaluating the requirement if True.

        """
        self.requirements.add(
            fn,
            name=name,
            comment=comment,
            use_docstring=use_docstring,
            every=every,
            terminate_on_fail=terminate_on_fail,
            terminate_on_pass=terminate_on_pass,
            latch_on_fail=latch_on_fail,
            latch_on_pass=latch_on_pass,
            post_result=post_result,
        )

    def requirement(
        self,
        name: str | None = None,
        *,
        comment: str = "",
        use_docstring: bool = True,
        every: int | None = None,
        terminate_on_fail: bool = False,
        terminate_on_pass: bool = False,
        latch_on_fail: bool = True,
        latch_on_pass: bool = False,
        post_result: bool = True,
    ) -> Callable[[RequirementFn], RequirementFn]:
        """Registers a pass/fail check that runs automatically when the trial ends. Results are collected in `requirements.results` and written to `requirements.json` alongside the trial telemetry.

        The decorated function must accept `(mojo_model: MojoModel, state: MjState, df: MojoDataFrame | None)` and return `(passed, message)` where `passed` is `True`, `False`, or `None` (undetermined yet; a no-op during live checks, a failure if still undetermined at end of trial). `mojo_model` provides access to user data and named values. `state` is the last simulation state. `df` is the full trial telemetry parquet at end-of-trial, or `None` during live evaluations (see `every`).

        Args:
            name: Label for this check in results and telemetry. Defaults to the function's `__name__`.
            comment: What the check is for, in markdown, as in `add_requirement`. Left empty it is the function's docstring.
            use_docstring: Whether the function's docstring is the comment when none is given. A `comment` that is given always wins.
            every: When set, the check also runs inside `step()` every N steps, posting `1.0` (pass) or `0.0` (fail) under `Requirements/{name}:result` in the telemetry parquet. `df` is `None` during these live calls; use `state` instead. N below 1 raises `ValueError`.
            terminate_on_fail: When `every` is set, a failing live check raises `RequirementTerminated`, unwinds the simulation, and marks the trial `TERMINATED`.
            terminate_on_pass: When `every` is set, a passing live check raises `RequirementSatisfied`, unwinds the simulation, and lets the trial complete early as a normal success (subject to the other requirements).
            latch_on_fail: When `every` is set, once a live check fails, `fn` is never called again; the failing verdict is replayed for free. Defaults to `True`, purely a compute-saving option, since the trial's outcome is already identical to the default sticky-failure behavior regardless of latching. Pass `False` to keep calling `fn` after a failure anyway.
            latch_on_pass: When `every` is set, once a live check passes, `fn` is never called again; the passing verdict is replayed for the rest of the trial. This is the only way to get "once passed, stays passed" semantics without ending the whole simulation via `terminate_on_pass`. Defaults to `False` since, unlike `latch_on_fail`, it changes the outcome (a later failure would otherwise still be observed and would still fail the requirement).
            post_result: Post a telemetry column to the signal manager after evaluating the requirement if True.

        Returns:
            The decorator, which gives the function back unchanged.

        Example:
            `@rm.requirement(every=100, terminate_on_fail=True)`
            `def upright(mojo_model, state, df): return state.data.qpos[2] > 0.1, "ok"`

        """
        return self.requirements.decorator(
            name,
            comment=comment,
            use_docstring=use_docstring,
            every=every,
            terminate_on_fail=terminate_on_fail,
            terminate_on_pass=terminate_on_pass,
            latch_on_fail=latch_on_fail,
            latch_on_pass=latch_on_pass,
            post_result=post_result,
        )

    # --- metrics API ---

    def add_metric(
        self,
        fn: MetricFn,
        *,
        name: str | None = None,
        unit: UnitDescriptor | None = None,
        lower: float | None = None,
        upper: float | None = None,
        direction: Direction | None = None,
        comment: str = "",
        use_docstring: bool = True,
        every: int | None = None,
        terminate_on_fail: bool = False,
        terminate_on_pass: bool = False,
        latch_on_fail: bool = True,
        latch_on_pass: bool = False,
        post_result: bool = True,
    ) -> None:
        """Register a number measured at the end of the trial, and optionally during simulation. Results are collected in `metric_results` and written to `metrics.json` alongside the trial telemetry. A metric with a limit is also a requirement, so its verdict is in `requirement_results` too and everything `add_requirement` says about live checks holds for it.

        Args:
            fn: Callable `(MojoModel, MjState, MojoDataFrame | None) -> float | None` returning the number in model units, or `None` when there is none to give. It can return `(value, message)` instead, and the message is saved with the result and, for a metric with limits, is the requirement's message. `state` is the last simulation state and `df` the full trial telemetry, or `None` during live checks.
            name: Label for this metric in results. Defaults to `fn.__name__` when omitted or empty. No requirement or other metric may have it.
            unit: Unit the value and limits are recorded in, such as `mojo_model.us.inch`. Mojo converts them from model units, so `fn`, `lower` and `upper` stay in model units. The unit's dimension is not checked against the number. `None` records the numbers as they are.
            lower: Least passing value, in model units.
            upper: Greatest passing value, in model units.
            direction: Which way is better for this number, `Direction.MINIMIZE` or `Direction.MAXIMIZE`. It is recorded for the Dojo, which compares metrics by it unless told otherwise, and changes neither the verdict nor an optimization's search.
            comment: What the number measures, in markdown. The Dojo shows it beside the metric's name when you pick the metric. Left empty it is the function's docstring.
            use_docstring: Whether the function's docstring is the comment when none is given. Turn it off for a docstring that is not meant to be shown.
            every: If `None` (default), the metric is measured once at end of trial. If set to N, it is also measured every N steps during simulation, posting `Requirements/{name}:value` and, with limits, `Requirements/{name}:result`. N below 1 raises `ValueError`.
            terminate_on_fail: As in `add_requirement`.
            terminate_on_pass: As in `add_requirement`.
            latch_on_fail: As in `add_requirement`, except that a latch freezes only the verdict: the number is still measured, live and at end of trial.
            latch_on_pass: As in `add_requirement`, with the same exception.
            post_result: Whether the live checks post telemetry signals.

        """
        self.requirements.add_metric(
            fn,
            name=name,
            unit=unit,
            lower=lower,
            upper=upper,
            direction=direction,
            comment=comment,
            use_docstring=use_docstring,
            every=every,
            terminate_on_fail=terminate_on_fail,
            terminate_on_pass=terminate_on_pass,
            latch_on_fail=latch_on_fail,
            latch_on_pass=latch_on_pass,
            post_result=post_result,
            unit_system=None if self._mojo_model is None else self._mojo_model.us,
        )

    def metric(
        self,
        name: str | None = None,
        *,
        unit: UnitDescriptor | None = None,
        lower: float | None = None,
        upper: float | None = None,
        direction: Direction | None = None,
        comment: str = "",
        use_docstring: bool = True,
        every: int | None = None,
        terminate_on_fail: bool = False,
        terminate_on_pass: bool = False,
        latch_on_fail: bool = True,
        latch_on_pass: bool = False,
        post_result: bool = True,
    ) -> Callable[[MetricFn], MetricFn]:
        """Decorator form of `add_metric`, which documents the arguments.

        Returns:
            The decorator, which gives the function back unchanged.

        Example:
            `@rm.metric(unit=us.inch, upper=12 * us.inch)`
            `def peak_height(mojo_model, state, df): return df["Bodies/Robot/xpos:z"].max()`

        """

        def _wrap(fn: MetricFn) -> MetricFn:
            self.add_metric(
                fn,
                name=name,
                unit=unit,
                lower=lower,
                upper=upper,
                direction=direction,
                comment=comment,
                use_docstring=use_docstring,
                every=every,
                terminate_on_fail=terminate_on_fail,
                terminate_on_pass=terminate_on_pass,
                latch_on_fail=latch_on_fail,
                latch_on_pass=latch_on_pass,
                post_result=post_result,
            )
            return fn

        return _wrap

    def last_passed(
        self, name_or_fn: str | RequirementFn | MetricFn, state: MjState
    ) -> bool | None:
        """Returns the cached live-check result for a requirement or metric at the current sim time, or `None` if there is no verdict yet.

        Accepts either its name or the function itself. The decorator returns the original function unchanged, so the reference from `@rm.requirement(...)` can be passed directly instead of retyping its name. Passing a function that was never registered raises `ValueError`.

        `None` covers two cases callers can't tell apart: the check hasn't run at this exact sim time (`every > 1` only evaluates on some steps), or it ran and explicitly returned undetermined (`None`). Either way, treat `None` as "no verdict yet", not as failure.

        Example:
            ```python
            if rm.last_passed("upright", state) is False:
                apply_recovery()

            if rm.last_passed(upright, state) is False:  # or pass the function itself
                apply_recovery()
            ```

        """
        return self.requirements.last_passed(name_or_fn, state)

    def last_value(self, name_or_fn: str | MetricFn) -> float | None:
        """Returns the number from the latest live check of a metric, in the metric's `unit`, or `None` before the first one.

        Only a metric with `every` set has live checks. Accepts either its name or the function itself. A check that gave no number leaves the one before it.

        Example:
            ```python
            height_now = rm.last_value(height)  # or rm.last_value("height")
            ```

        """
        return self.requirements.last_value(name_or_fn)

    def _evaluate_requirements(self) -> None:
        if self._mojo_model is None or self._last_state is None:
            raise RuntimeError("There is no finished run to evaluate")
        self.requirements.run_end_of_trial_evaluation(
            self._last_state,
            signal_manager=self.signal_manager,
            mojo_model=self._mojo_model,
            results_dir=self.results_dir,
        )

    def step(
        self,
        state: MjState,
        clear_xfrc_applied: bool = True,
        clear_qfrc_applied: bool = True,
        clear_ctrl: bool = True,
    ) -> None:
        """Calculates forces, integratess physics, and handles telemetry.

        Args:
            state: The paired MuJoCo model and data instance.
            clear_xfrc_applied: If True, zero `xfrc_applied` (external forces) before applying loads.
            clear_qfrc_applied: If True, zero `qfrc_applied` (user-defined forces) before applying loads.
            clear_ctrl: If True, zero `ctrl` (actuator controls) before applying loads. Set to False if controls are set externally and should persist across steps, e.g. when not driven by an `ActuatorControl` every timestep.

        Raises:
            SimulationStopped: If a stop was requested.

        """
        # the three debug lines of a step format lazily, since they run every timestep
        logger.debug("Computing simulation step t=%.6f", state.data.time)

        if self._run_control is not None:
            # held here while paused. the time spent is added to the wall clock anchor so pacing does not
            # take it as time to make up, and a speed asked for meanwhile applies from this step on
            self._start_wall_time += self._run_control.wait_while_paused(
                self._stop_event, state.data.time, self._steps_taken
            )
            requested_speed = self._run_control.take_speed()
            if requested_speed is not None:
                self.set_playback_speed(requested_speed)

        if self._stop_event is not None and self._stop_event.is_set():
            logger.debug("'stop_event' is set; raising SimulationStopped")
            raise SimulationStopped("Simulation stopped by user request.")

        # while a live viewer is attached, its GUI thread can read model/data at any
        # time (e.g. re-rendering when the user interacts with the view), so all
        # physics mutations happen under the viewer lock. released again before the
        # sync hook and the pacing sleep so the GUI thread is never starved
        viewer_lock = (
            self._viewer_lock() if self._viewer_lock is not None else nullcontext()
        )
        with viewer_lock:
            # clear buffers for next timestep
            if clear_xfrc_applied:
                state.data.xfrc_applied.fill(0)  # external forces
            if clear_qfrc_applied:
                state.data.qfrc_applied.fill(0)  # user-defined forces
            if clear_ctrl:
                state.data.ctrl.fill(0)  # actuator forces

            # sync state variables and clear render buffer
            # invalidate first: mj_forward changes qacc, which cfrc_int/cacc are derived from
            state.begin_step()
            mujoco.mj_forward(state.model, state.data)

            if state.data.time <= 0.0 or self._start_sim_time <= 0.0:
                self._start_sim_time = state.data.time
                self._start_wall_time = time.time()

            # resolve IDs and initial distances
            # it is critical this is done after mj_forward to update site positions
            if not self._resolved:
                logger.debug("First step; resolving load IDs")
                self.resolve(state)

            # apply user forcing functions. under RK4 the forces among them are evaluated again at each stage
            staged = StagedLoads.of(state, self.loads)
            if staged is None:
                for load in self.loads:
                    load.apply_load(state)
            else:
                staged.apply()

            # record data
            if self.signal_manager and self._capturing_telemetry:
                # only a step that takes a sample needs the forward pass, which the physics step below runs again anyway
                if self.signal_manager.samples_next:
                    # invalidate first: loads may have changed qfrc_applied/xfrc_applied since the last mj_forward
                    state.invalidate_rne_post_constraint()
                    mujoco.mj_forward(state.model, state.data)
                self.signal_manager.record(state)

            # record any frames which are due
            all_arrows: list[ArrowConfig] = []
            all_lines: list[LineConfig] = []
            all_traces: list[LineConfig] = []
            recording_video = bool(self.video_recorders) and self.recording

            # overlays are only worked out for what draws this step: a live viewer, which draws every step, or a video with a frame due
            live = self._sync_hook is not None
            due = (
                [r for r in self.video_recorders if r.is_due(state)]
                if recording_video
                else []
            )

            if live or due:
                for load in self.loads:
                    all_arrows.extend(load.get_visuals(state))

            if live or any(r.show_proximities for r in due):
                for proximity in self.proximities:
                    visual = proximity.get_visuals(state, self.signal_manager)
                    if visual is not None:
                        all_lines.append(visual)

            # a trail needs its positions from the steps between frames too
            if live or (
                recording_video and any(r.show_traces for r in self.video_recorders)
            ):
                draw_traces = live or any(r.show_traces for r in due)
                for tracer in self.tracers:
                    tracer.update(state)
                    if draw_traces:
                        all_traces.extend(tracer.get_visuals(state))

            if recording_video:
                # every recorder is called, due or not, so that one paused by its trigger keeps its schedule
                for recorder in self.video_recorders:
                    recorder.capture_frame(
                        state=state,
                        custom_arrows=all_arrows,
                        custom_lines=all_lines,
                        custom_traces=all_traces,
                    )

            # integrate physics and advance the time
            if staged is None:
                state.invalidate_rne_post_constraint()
                mujoco.mj_step(state.model, state.data)
            else:
                staged.step()
            self._steps_taken += 1
            logger.debug("Physics integrated; new t=%.6f", state.data.time)

        if self._sync_hook:
            # the live-viewer sync hook has no per-category toggle, so just merge everything it should draw
            self._sync_hook(state, all_arrows, all_lines + all_traces)

        # track last state and evaluate live requirements
        self._last_state = state
        self.requirements.step(
            state,
            signal_manager=self.signal_manager,
            mojo_model=self._mojo_model,
        )

        if self.playback_speed > 0:
            sim_elapsed = state.data.time - self._start_sim_time

            # how much time we want to have passed
            target_wall_elapsed = sim_elapsed / self.playback_speed

            # how much time has actually passed
            actual_wall_elapsed = time.time() - self._start_wall_time

            sleep_time = target_wall_elapsed - actual_wall_elapsed
            if sleep_time > 0:
                logger.debug(
                    f"Pacing sleep {sleep_time:.4f}s "
                    f"(sim={sim_elapsed:.6f}s, wall={actual_wall_elapsed:.6f}s)"
                )
                if self._stop_event is not None:
                    # use wait() instead of sleep() so a stop request interrupts
                    # the pacing delay immediately, rather than after it elapses
                    self._stop_event.wait(timeout=sleep_time)
                else:
                    time.sleep(sleep_time)
