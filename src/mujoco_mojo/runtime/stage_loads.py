# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Loads that are evaluated at every stage of an RK4 step.

MuJoCo's RK4 integrator evaluates the model's own forces (joint damping, springs, contacts, actuators) at four states inside each step. A force written into `qfrc_applied` or `xfrc_applied` before `mj_step` is an input that MuJoCo holds fixed through all four, so a load that depends on position, velocity, or time is integrated with the first-order accuracy of an Euler step. `StagedLoads` makes a load see each stage's state instead, from the one hook MuJoCo calls at every stage, the control callback.

The first stage is the state the loads were already applied at, so they are applied once there and re-evaluated at the other three. The force buffers are put back as they were at the start of the step afterwards, so what reads them after the step sees what it always did.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Self

import mujoco
import numpy as np

from mujoco_mojo.mj_state import MjState

if TYPE_CHECKING:
    from mujoco_mojo.runtime.load import Load

__all__ = ["RK4_STAGES", "StagedLoads"]

RK4_STAGES = 4
"""How many times MuJoCo evaluates the model in one RK4 step."""

_RK4 = int(mujoco.mjtIntegrator.mjINT_RK4)
"""The integrator's number, since comparing it to the enum is twice as slow and this is checked every step."""

_lock = threading.RLock()
_handlers: dict[int, Callable[[], None]] = {}
"""The stage handler of each `MjData` that is inside `mj_step`, by its address."""

_previous: Callable[[mujoco.MjModel, mujoco.MjData], None] | None = None
"""The control callback that was installed when ours was, which is still called."""


def _dispatch(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """The one control callback of the process: runs the handler of the data being stepped, then whatever callback was there before."""
    handler = _handlers.get(data._address)
    if handler is not None:
        handler()
    if _previous is not None:
        _previous(model, data)


@contextmanager
def _on_each_stage(data: mujoco.MjData, handler: Callable[[], None]) -> Generator[None]:
    """Calls `handler` each time MuJoCo evaluates `data` while the block runs.

    The control callback is global to the process, so one dispatcher is installed for every simulation that is inside this block at once and each is found by the address of its data. The callback that was there is called as well and is put back when the last one leaves.
    """
    global _previous
    key = data._address
    with _lock:
        if not _handlers:
            _previous = mujoco.get_mjcb_control()
            mujoco.set_mjcb_control(_dispatch)
        _handlers[key] = handler
    try:
        yield
    finally:
        with _lock:
            del _handlers[key]
            if not _handlers:
                mujoco.set_mjcb_control(_previous)
                _previous = None


@dataclass
class _Forces:
    """A copy of the buffers a load writes its forces into."""

    qfrc_applied: np.ndarray
    xfrc_applied: np.ndarray

    @classmethod
    def of(cls, data: mujoco.MjData) -> Self:
        return cls(data.qfrc_applied.copy(), data.xfrc_applied.copy())

    def restore(self, data: mujoco.MjData) -> None:
        data.qfrc_applied[:] = self.qfrc_applied
        data.xfrc_applied[:] = self.xfrc_applied


@dataclass
class StagedLoads:
    """Applies loads and steps the physics so that each load that is `evaluated_per_stage` sees the state of every RK4 stage.

    Use `StagedLoads.of` to get one for a step. It is `None` when nothing needs it, which is every integrator but RK4 and any set of loads that are all sampled once per step.
    """

    state: MjState
    """The model and data that are stepped."""

    loads: Sequence[Load]
    """Every load of the run, in the order they were registered."""

    held: list[Load] = field(init=False, repr=False)
    """The loads that are applied once per step."""

    staged: list[Load] = field(init=False, repr=False)
    """The loads that are evaluated at each stage."""

    base: _Forces | None = field(default=None, init=False, repr=False)
    """The forces once the held loads are applied, which each stage starts again from."""

    calls: int = field(default=0, init=False)
    """How many times MuJoCo has evaluated the model in this step."""

    def __post_init__(self) -> None:
        """Splits the loads into the held and the staged ones."""
        self.held = [load for load in self.loads if not load.evaluated_per_stage]
        self.staged = [load for load in self.loads if load.evaluated_per_stage]

    @classmethod
    def of(cls, state: MjState, loads: Sequence[Load]) -> Self | None:
        """The staged loads of a step, or `None` when the loads are applied once as always.

        Returns:
            The staged loads, or `None`.

        Raises:
            ValueError: The model disables actuation, where MuJoCo never calls the hook that evaluates the stages, so the loads would silently be held at the start of the step.

        """
        if state.model.opt.integrator != _RK4:
            return None
        if not any(load.evaluated_per_stage for load in loads):
            return None
        if state.model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_ACTUATION:
            msg = 'Loads cannot be evaluated at each stage of an RK4 step while the model disables actuation (`<flag actuation="disable"/>`): MuJoCo then never calls the control callback they are evaluated from. Enable actuation or use another integrator.'
            raise ValueError(msg)
        return cls(state, loads)

    def apply(self) -> None:
        """Applies the loads at the state the step starts from. Loads sampled once go first, so what they write is what the stages start again from."""
        state = self.state
        for load in self.held:
            load.apply_load(state)
        self.base = _Forces.of(state.data)
        for load in self.staged:
            load.apply_load(state)

    def step(self) -> None:
        """Integrates one step, evaluating the staged loads at each stage after the first, then restores the forces to what `apply` wrote.

        Raises:
            RuntimeError: MuJoCo did not evaluate the model four times.

        """
        state = self.state
        # reaction forces that a load read at the start are held for the stages, so they are computed here
        if state.reactions_requested:
            state.ensure_rne_post_constraint()
        start = _Forces.of(state.data)
        self.calls = 0
        with _on_each_stage(state.data, self._on_stage):
            mujoco.mj_step(state.model, state.data)
        start.restore(state.data)
        state.invalidate_rne_post_constraint()

        if self.calls != RK4_STAGES:
            msg = f"MuJoCo evaluated the model {self.calls} times in an RK4 step, not {RK4_STAGES}, so the loads were not evaluated at each stage."
            raise RuntimeError(msg)

    def _on_stage(self) -> None:
        self.calls += 1
        if self.calls == 1:
            # the state the loads were applied at
            return

        state = self.state
        if self.base is None:
            raise RuntimeError("There is no saved state to restore")
        self.base.restore(state.data)
        with state.rk4_stage():
            for load in self.staged:
                load.apply_load(state)
