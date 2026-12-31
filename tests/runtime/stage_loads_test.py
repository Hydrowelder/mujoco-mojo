# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Loads under RK4: forces are evaluated at each stage of a step, controls once."""

import math
from collections.abc import Callable, Iterator

import mujoco
import numpy as np
import pytest

from mujoco_mojo.mj_state import MjState
from mujoco_mojo.mjcf.mujoco_attr.actuator_attr.motor import ActuatorMotor
from mujoco_mojo.mjcf.mujoco_attr.body_attr.joint import Joint
from mujoco_mojo.runtime.load import ActuatorControl, JointFriction, Load
from mujoco_mojo.runtime.runtime_manager import RuntimeManager
from mujoco_mojo.typing import ActuatorName, JointName

DAMPING = 20.0
"""Viscous coefficient, so the velocity decays as `exp(-DAMPING * t)` for a unit mass."""

DURATION = 0.2


def _slider_xml(integrator: str, flags: str = "") -> str:
    return f"""
    <mujoco>
        <option gravity="0 0 0" integrator="{integrator}" timestep="0.01">{flags}</option>
        <worldbody>
            <body name="mass">
                <joint name="slide" type="slide" axis="1 0 0"/>
                <geom type="sphere" size="0.1" mass="1"/>
            </body>
        </worldbody>
        <actuator>
            <motor joint="slide" name="motor"/>
        </actuator>
    </mujoco>
    """


def _state(integrator: str = "RK4", dt: float = 0.01, flags: str = "") -> MjState:
    model = mujoco.MjModel.from_xml_string(_slider_xml(integrator, flags))
    model.opt.timestep = dt
    data = mujoco.MjData(model)
    data.qvel[0] = 1.0
    mujoco.mj_forward(model, data)
    return MjState(model, data)


def _slide() -> Joint:
    return Joint(name=JointName("slide"))


def _run(state: MjState, *loads: Load, seconds: float = DURATION) -> float:
    """Steps the loads through the runtime manager and returns the final velocity."""
    manager = RuntimeManager()
    for load in loads:
        load.register_to_rm(manager)
    for _ in range(round(seconds / state.model.opt.timestep)):
        manager.step(state)
    return float(state.data.qvel[0])


def _decay_error(integrator: str, dt: float) -> float:
    state = _state(integrator, dt)
    load = JointFriction.viscous_simple(name="drag", joint=_slide(), damping=DAMPING)
    return abs(_run(state, load) - math.exp(-DAMPING * DURATION))


@pytest.fixture(autouse=True)
def _no_control_callback() -> Iterator[None]:
    """A test that leaves the process-wide callback installed would change every test after it."""
    mujoco.set_mjcb_control(None)
    yield
    mujoco.set_mjcb_control(None)


class TestAccuracy:
    def test_a_velocity_dependent_load_is_integrated_to_fourth_order_by_rk4(
        self,
    ) -> None:
        coarse = _decay_error("RK4", 0.01)
        fine = _decay_error("RK4", 0.005)

        # a load held at the start of the step gives 7e-3 here and an order of 1
        assert coarse < 1e-5
        assert math.log2(coarse / fine) == pytest.approx(4.0, abs=0.5)

    def test_it_matches_the_same_damping_written_in_the_model(self) -> None:
        in_model = _state()
        in_model.model.dof_damping[0] = DAMPING
        expected = _run(in_model)

        as_load = _state()
        load = JointFriction.viscous_simple(
            name="drag", joint=_slide(), damping=DAMPING
        )

        assert _run(as_load, load) == pytest.approx(expected, abs=1e-9)

    @pytest.mark.parametrize("integrator", ["Euler", "implicitfast"])
    def test_other_integrators_are_unchanged(self, integrator: str) -> None:
        # they evaluate the model once per step, so there is nothing to evaluate again
        assert _decay_error(integrator, 0.01) == pytest.approx(7e-3, rel=0.2)

    def test_a_constant_load_beside_a_staged_one_holds_at_every_stage(self) -> None:
        """What a load that is evaluated once writes is there at each stage, not only the first."""
        push = 2.0

        class Push(Load):
            def resolve_ids(self, state: MjState) -> None:
                pass

            def apply_load(self, state: MjState) -> None:
                state.data.qfrc_applied[0] += push

        assert Push.evaluated_per_stage is False
        state = _state()
        drag = JointFriction.viscous_simple(
            name="drag", joint=_slide(), damping=DAMPING
        )

        speed = _run(state, Push(name="push"), drag)

        steady = push / DAMPING
        exact = steady + (1.0 - steady) * math.exp(-DAMPING * DURATION)
        assert speed == pytest.approx(exact, abs=1e-5)


class TestEvaluation:
    def test_a_force_is_evaluated_at_the_time_and_state_of_each_stage(self) -> None:
        seen: list[tuple[float, float]] = []

        def friction(vel: np.ndarray, state: MjState) -> np.ndarray:
            seen.append((state.data.time, float(vel[0])))
            return np.zeros_like(vel)

        state = _state(dt=0.01)
        _run(
            state,
            JointFriction(name="f", joint=_slide(), friction_func=friction),
            seconds=0.01,
        )

        times = [time for time, _ in seen]
        assert times == pytest.approx([0.0, 0.005, 0.005, 0.01])

    def test_one_evaluation_per_step_with_another_integrator(self) -> None:
        calls: list[float] = []

        def friction(vel: np.ndarray, state: MjState) -> np.ndarray:
            calls.append(state.data.time)
            return np.zeros_like(vel)

        _run(
            _state("Euler"),
            JointFriction(name="f", joint=_slide(), friction_func=friction),
            seconds=0.05,
        )

        assert len(calls) == 5

    def test_the_first_stage_is_not_evaluated_twice(self) -> None:
        calls: list[float] = []

        def friction(vel: np.ndarray, state: MjState) -> np.ndarray:
            calls.append(state.data.time)
            return np.zeros_like(vel)

        _run(
            _state(),
            JointFriction(name="f", joint=_slide(), friction_func=friction),
            seconds=0.05,
        )

        assert len(calls) == 5 * 4

    def test_the_forces_afterwards_are_those_the_step_started_with(self) -> None:
        state = _state()
        manager = RuntimeManager()
        JointFriction.viscous_simple(
            name="drag", joint=_slide(), damping=DAMPING
        ).register_to_rm(manager)

        manager.step(state)

        assert state.data.qfrc_applied[0] == pytest.approx(-DAMPING * 1.0)

    def test_a_control_is_sampled_once_per_step(self) -> None:
        calls: list[float] = []

        def control(ud: object, state: MjState) -> float:
            calls.append(state.data.time)
            return 0.0

        _run(
            _state(),
            ActuatorControl(
                name="drive",
                actuator=ActuatorMotor(name=ActuatorName("motor")),
                control_func=control,
            ),
            seconds=0.05,
        )

        assert len(calls) == 5


class TestTheCallback:
    def test_the_callback_that_was_there_is_still_called_and_put_back(self) -> None:
        calls: list[int] = []

        def mine(model: mujoco.MjModel, data: mujoco.MjData) -> None:
            calls.append(1)

        state = _state()
        load = JointFriction.viscous_simple(
            name="drag", joint=_slide(), damping=DAMPING
        )
        mujoco.set_mjcb_control(mine)
        manager = RuntimeManager()
        load.register_to_rm(manager)

        manager.step(state)

        # the forward pass the manager makes before the step, then the step's four stages
        assert len(calls) == 5
        assert mujoco.get_mjcb_control() is mine

    def test_it_is_removed_when_a_load_fails_in_a_stage(self) -> None:
        def friction(vel: np.ndarray, state: MjState) -> np.ndarray:
            if state.data.time > 0:
                raise ZeroDivisionError("in a stage")
            return np.zeros_like(vel)

        load = JointFriction(name="f", joint=_slide(), friction_func=friction)

        with pytest.raises(ZeroDivisionError):
            _run(_state(), load, seconds=0.01)

        assert mujoco.get_mjcb_control() is None

    def test_a_simulation_stepped_inside_a_stage_is_not_evaluated_as_this_one(
        self,
    ) -> None:
        other = _state("RK4")
        calls: list[float] = []

        def friction(vel: np.ndarray, state: MjState) -> np.ndarray:
            calls.append(state.data.time)
            if state.data.time > 0:
                mujoco.mj_step(other.model, other.data)
            return np.zeros_like(vel)

        _run(
            _state(),
            JointFriction(name="f", joint=_slide(), friction_func=friction),
            seconds=0.01,
        )

        assert len(calls) == 4
        assert other.data.time == pytest.approx(3 * 0.01)

    def test_a_model_that_disables_actuation_is_refused(self) -> None:
        state = _state(flags='<flag actuation="disable"/>')
        load = JointFriction.viscous_simple(
            name="drag", joint=_slide(), damping=DAMPING
        )

        with pytest.raises(ValueError, match="disables actuation"):
            _run(state, load, seconds=0.01)

    def test_actuation_may_be_disabled_when_no_load_is_staged(self) -> None:
        state = _state(flags='<flag actuation="disable"/>')

        assert _run(state, seconds=0.01) == pytest.approx(1.0)


class TestReactionForces:
    HINGE = """
    <mujoco>
        <option integrator="RK4" timestep="0.01"/>
        <worldbody>
            <body name="rotor">
                <joint name="hinge" type="hinge" axis="0 1 0"/>
                <geom type="sphere" size="0.1" pos="0.3 0 0" mass="1"/>
            </body>
        </worldbody>
    </mujoco>
    """

    def _state(self) -> MjState:
        model = mujoco.MjModel.from_xml_string(self.HINGE)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        return MjState(model, data)

    @staticmethod
    def _friction(
        read: Callable[[MjState], None],
    ) -> JointFriction:
        def func(vel: np.ndarray, state: MjState) -> np.ndarray:
            read(state)
            return np.zeros_like(vel)

        return JointFriction(
            name="f", joint=Joint(name=JointName("hinge")), friction_func=func
        )

    def test_reaction_forces_are_the_ones_from_the_start_of_the_step_at_every_stage(
        self,
    ) -> None:
        joint = Joint(name=JointName("hinge"))
        seen: list[np.ndarray] = []

        def read(state: MjState) -> None:
            seen.append(np.array(joint.rt_cfrc_int(state)))

        _run(self._state(), self._friction(read), seconds=0.01)

        assert len(seen) == 4
        for later in seen[1:]:
            assert later == pytest.approx(seen[0])

    def test_a_bearing_friction_runs_under_rk4(self) -> None:
        state = self._state()
        load = JointFriction.karnopp(
            name="k",
            joint=Joint(name=JointName("hinge")),
            mu_kinetic=0.1,
            mu_static=0.2,
            velocity_threshold=0.01,
        )

        _run(state, load, seconds=0.05)

        assert state.data.time == pytest.approx(0.05)

    def test_reading_them_for_the_first_time_inside_a_stage_is_refused(self) -> None:
        joint = Joint(name=JointName("hinge"))

        def read(state: MjState) -> None:
            if state.data.time > 0:
                joint.rt_cfrc_int(state)

        with pytest.raises(RuntimeError, match="first read inside a stage"):
            _run(self._state(), self._friction(read), seconds=0.01)

        assert mujoco.get_mjcb_control() is None
