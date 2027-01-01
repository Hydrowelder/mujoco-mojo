# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest

from mujoco_mojo.mj_state import MjState
from mujoco_mojo.mjcf.mujoco_attr.actuator_attr.motor import ActuatorMotor
from mujoco_mojo.mjcf.mujoco_attr.body import Body
from mujoco_mojo.mjcf.mujoco_attr.body_attr import SiteSphere
from mujoco_mojo.mjcf.mujoco_attr.body_attr.joint import Joint
from mujoco_mojo.mojo_model import UserData
from mujoco_mojo.runtime.load import (
    ActuatorControl,
    ActuatorGroupControl,
    GeneralLoad,
    JointFriction,
    PointToPointForce,
    ScalarForce,
    ScalarTorque,
    VectorForce,
    VectorTorque,
)
from mujoco_mojo.runtime.runtime_manager import RuntimeManager
from mujoco_mojo.runtime.signal_manager import SignalManager
from mujoco_mojo.stochas import NamedValue, ValueName
from mujoco_mojo.typing import ActuatorName, BodyName, JointName, SiteName
from mujoco_mojo.visualization import ArrowConfig


@pytest.fixture
def basic_mj_setup() -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Creates a minimal model with two sites for testing."""
    xml = """
    <mujoco>
        <worldbody>
            <body name="body1" pos="0 0 0">
                <freejoint/>
                <geom type="sphere" size="0.1"/>
                <site name="site1" pos="0 0 0"/>
            </body>
            <body name="body2" pos="1 0 0">
                <freejoint/>
                <geom type="sphere" size="0.1"/>
                <site name="site2" pos="0 0 0"/>
            </body>
        </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def test_ideal_spring_magnitude(
    basic_mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    model, data = basic_mj_setup
    state = MjState(model, data)
    s1 = SiteSphere(name=SiteName("site1"), size=1)
    s2 = SiteSphere(name=SiteName("site2"), size=1)

    # K=100, Rest=0.5. At distance 1.0, Force should be 100 * (1.0 - 0.5) = 50.
    spring = PointToPointForce.ideal_spring(
        name="test_spring",
        action_site=s1,
        xtion_site=s2,
        stiffness=100.0,
        rest_length=0.5,
    )
    spring.resolve_ids(state)
    force, _ = spring.calculate(state)

    # Distance is 1.0 along X. Unit vector is [1, 0, 0].
    # Restorative force magnitude is -50 (pulling action_site toward reaction_site).
    assert np.allclose(np.asarray(force), [50.0, 0, 0])


def test_tension_only_spring(
    basic_mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    model, data = basic_mj_setup
    state = MjState(model, data)
    s1 = SiteSphere(name=SiteName("site1"), size=1)
    s2 = SiteSphere(name=SiteName("site2"), size=1)

    # Rest=1.5. Currently distance is 1.0 (Compressed/Slack).
    cable = PointToPointForce.tension_spring(
        name="cable", action_site=s1, xtion_site=s2, stiffness=100.0, rest_length=1.5
    )
    cable.resolve_ids(state)

    force, _ = cable.calculate(state)
    assert np.all(force == 0)  # Should be slack


def test_general_force_rotation(
    basic_mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    model, data = basic_mj_setup
    s1 = SiteSphere(name=SiteName("site1"), size=1)

    # Rotate body/site 90 deg around Y so local Z points at world X
    data.qpos[3:7] = [0.7071, 0, 0.7071, 0]  # xyzw or wxyz depending on setup
    mujoco.mj_forward(model, data)
    state = MjState(model, data)

    # Apply a constant 10N in local Z
    thrust = GeneralLoad(
        name="thruster", action_site=s1, fz=lambda ud, s: 10.0, rel_to_site=s1
    )
    thrust.resolve_ids(state)

    f_world, _ = thrust.calculate(state)

    # If local Z is rotated to world X, we expect force in X
    assert np.asarray(f_world)[0] > 9.0
    assert np.allclose(np.asarray(f_world)[1:3], [0, 0], atol=1e-5)


def test_runtime_manager_integration(
    basic_mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    """Verifies that the manager correctly injects forces into MuJoCo."""
    model, data = basic_mj_setup
    state = MjState(model, data)

    # We need a MojoModel to initialize the manager
    mgr = RuntimeManager()

    s1 = SiteSphere(name=SiteName("site1"), size=1)
    s2 = SiteSphere(name=SiteName("site2"), size=1)

    # Setup a spring: k=100, rest=0.5. Dist is 1.0.
    # Force should be 50N pulling bodies together.
    _spring = PointToPointForce.ideal_spring(
        name="test_spring",
        action_site=s1,
        xtion_site=s2,
        stiffness=100.0,
        rest_length=0.5,
    ).register_to_rm(mgr)

    # Apply the step
    mgr.step(state)

    # Check the persistent cache on the spring object
    # Index 0 is the X-component of the calculated world force
    assert _spring._last_f[0] == pytest.approx(50.0)


def test_compression_spring_limit(
    basic_mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    model, data = basic_mj_setup  # mj_forward already called in fixture
    state = MjState(model, data)
    s1 = SiteSphere(name=SiteName("site1"), size=1)
    s2 = SiteSphere(name=SiteName("site2"), size=1)

    # Rest is 0.5, current dist is 1.0 (Extended).
    bumper = PointToPointForce.compression_spring(
        name="bumper", action_site=s1, xtion_site=s2, stiffness=100.0, rest_length=0.5
    )
    bumper.resolve_ids(state)

    force, _ = bumper.calculate(state)
    assert np.all(np.asarray(force) == 0)  # Verified: No force when extended

    # --- MOVEMENT PHASE ---
    # Move Body 2 to x=0.2. Now Body 1 is at 0 and Body 2 is at 0.2.
    data.qpos[7] = 0.2

    # CRITICAL: We changed qpos, so we MUST sync Cartesian positions
    mujoco.mj_forward(model, data)

    force_active, _ = bumper.calculate(state)

    # Logic: Unit vector (p1-p2) points toward -X.
    # Compression should push Body 1 further -X.
    # F_mag = -100 * (0.2 - 0.5) = +30.
    # Force = +30 * [-1, 0, 0] = [-30, 0, 0]
    assert np.asarray(force_active)[0] < 0


def test_body_reaction_physics(
    basic_mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    """Verify that VectorForce applies opposite loads to action and reaction bodies."""
    model, data = basic_mj_setup
    state = MjState(model, data)
    s1 = SiteSphere(name=SiteName("site1"))
    b2 = Body(name=BodyName("body2"))

    # Apply 100N in World X to Site 1 (Body 1), reacting on Body 2
    force = VectorForce(
        name="inter_link", action_site=s1, xtion_body=b2, fx=lambda ud, s: 100.0
    )
    force.resolve_ids(state)

    # Clear buffers and apply
    data.qfrc_applied.fill(0)
    force.apply_load(state)

    # Body 1 is the first freejoint (indices 0-5), Body 2 is the second (indices 6-11)
    # Check X-force component
    assert data.qfrc_applied[0] == pytest.approx(100.0)  # Action
    assert data.qfrc_applied[6] == pytest.approx(-100.0)  # Reaction


def test_scalar_force_orientation_tracking(
    basic_mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    """Verify ScalarForce follows the site's local X-axis as it rotates."""
    model, data = basic_mj_setup
    state = MjState(model, data)
    s1 = SiteSphere(name=SiteName("site1"))

    # Constant 50N thruster
    thruster = ScalarForce(
        name="thruster", action_site=s1, scalar_func=lambda ud, s: 50.0
    )
    thruster.resolve_ids(state)

    # 1. Identity: Local X is World X
    f_world, _ = thruster.calculate(state)
    assert np.allclose(f_world, [50.0, 0, 0])

    # 2. Rotate body 90 deg around Z: Local X is now World Y [0, 1, 0]
    # Quat (w,x,y,z) for 90 deg Z: [0.7071, 0, 0, 0.7071]
    data.qpos[3:7] = [0.7071, 0, 0, 0.7071]
    mujoco.mj_forward(model, data)

    f_world_rot, _ = thruster.calculate(state)
    assert np.allclose(f_world_rot, [0, 50.0, 0], atol=1e-5)


def test_stroke_compression_spring(
    basic_mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    """Verify the three states of a stroke-limited compression spring."""
    model, data = basic_mj_setup
    state = MjState(model, data)
    s1 = SiteSphere(name=SiteName("site1"))
    s2 = SiteSphere(name=SiteName("site2"))

    # Initial dist = 1.0. Set r0 = 1.0, max_stroke = 0.5.
    # Active range is 1.0 to 1.5.
    spring = PointToPointForce.stroke_compression_spring(
        name="limited_spring",
        action_site=s1,
        xtion_site=s2,
        stiffness=100.0,
        preload=10.0,
        max_stroke=0.5,
    )
    spring.resolve_ids(state)  # sets _r0_mag to 1.0

    # State 1: At rest (d=1.0, delta=0). Force = Preload = 10N.
    f, _ = spring.calculate(state)
    assert np.linalg.norm(f) == pytest.approx(10.0)

    # State 2: Mid-stroke (d=1.25, delta=0.25).
    # Force = 10 - (100 * 0.25) = -15. Since return is max(0, f_mag), should be 0.
    # Let's adjust preload to be higher for a better test.
    spring = PointToPointForce.stroke_compression_spring(
        name="stiff_spring",
        action_site=s1,
        xtion_site=s2,
        stiffness=10.0,
        preload=50.0,
        max_stroke=0.5,
    )
    spring.resolve_ids(state)
    data.qpos[7] = 1.25  # Dist = 1.25
    mujoco.mj_forward(model, data)
    f, _ = spring.calculate(state)
    # F = 50 - (10 * 0.25) = 47.5
    assert np.linalg.norm(f) == pytest.approx(47.5)

    # State 3: Out of bounds (d=1.6, delta=0.6). Should be 0.
    data.qpos[7] = 0.6
    mujoco.mj_forward(model, data)
    f, _ = spring.calculate(state)
    assert np.linalg.norm(f) == 0.0


def test_active_toggle_suppression(
    basic_mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    """Ensure that setting active=False suppresses all forces."""
    model, data = basic_mj_setup
    state = MjState(model, data)
    s1 = SiteSphere(name=SiteName("site1"))

    force = ScalarForce(
        name="dead_force",
        action_site=s1,
        active=False,
        scalar_func=lambda ud, s: 100.0,
    )
    force.resolve_ids(state)

    data.qfrc_applied.fill(0)
    force.apply_load(state)

    assert np.all(data.qfrc_applied == 0)
    assert len(force.get_visuals(state)) == 0


def test_scalar_torque_orientation_tracking(
    basic_mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    """Verify ScalarTorque follows the site's local X-axis as it rotates."""
    model, data = basic_mj_setup
    state = MjState(model, data)
    s1 = SiteSphere(name=SiteName("site1"))

    # Constant 10Nm torque along local X
    twister = ScalarTorque(
        name="twister", action_site=s1, scalar_func=lambda ud, s: 10.0
    )
    twister.resolve_ids(state)

    # 1. Identity: Local X is World X
    _, t_world = twister.calculate(state)
    assert np.allclose(t_world, [10.0, 0, 0])

    # 2. Rotate body 90 deg around Y: Local X is now World -Z [0, 0, -1]
    # Quat (w,x,y,z) for 90 deg Y: [0.7071, 0, 0.7071, 0]
    data.qpos[3:7] = [0.7071, 0, 0.7071, 0]
    mujoco.mj_forward(model, data)

    _, t_world_rot = twister.calculate(state)
    assert np.allclose(t_world_rot, [0, 0, -10.0], atol=1e-5)


def test_spring_damping_logic(
    basic_mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    """Verify that damping correctly opposes relative velocity."""
    model, data = basic_mj_setup
    state = MjState(model, data)
    s1 = SiteSphere(name=SiteName("site1"))
    s2 = SiteSphere(name=SiteName("site2"))

    # Spring with NO stiffness, ONLY damping (c=10.0)
    # Dist is 1.0, rest_length is 1.0 (no displacement force)
    damper = PointToPointForce.ideal_spring(
        name="damper", action_site=s1, xtion_site=s2, damping=10.0, rest_length=1.0
    )
    damper.resolve_ids(state)

    # Set Body 1 moving away from Body 2 at 2.0 m/s in X
    # Body 1 is the first freejoint (qvel indices 0-5)
    data.qvel[0] = 2.0
    mujoco.mj_forward(model, data)

    # Logic: vel = 2.0, c = 10.0. F_mag = -1.0 * (0 + 10 * 2) = -20N.
    # Unit vector (p1 - p2) is [1, 0, 0].
    # Result should be [-20, 0, 0] (pulling back against motion).
    f, _ = damper.calculate(state)
    assert np.allclose(f, [-20.0, 0, 0])


def test_torque_reaction_physics(
    basic_mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    """Verify that VectorTorque applies opposite torques to action and reaction bodies."""
    model, data = basic_mj_setup
    state = MjState(model, data)
    s1 = SiteSphere(name=SiteName("site1"))
    b2 = Body(name=BodyName("body2"))

    # Apply 50Nm in World Y to Body 1, reacting on Body 2
    torque = VectorTorque(
        name="torsion_bar", action_site=s1, xtion_body=b2, ty=lambda ud, s: 50.0
    )
    torque.resolve_ids(state)

    data.qfrc_applied.fill(0)
    torque.apply_load(state)

    # Freejoint qfrc mapping: [fx, fy, fz, tx, ty, tz]
    # Body 1 (indices 0-5): Torque is index 4
    assert data.qfrc_applied[4] == pytest.approx(50.0)
    # Body 2 (indices 6-11): Torque is index 10
    assert data.qfrc_applied[10] == pytest.approx(-50.0)


def test_general_force_6dof_application(
    basic_mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    """Verify that GeneralForce applies both F and T correctly in world frame."""
    model, data = basic_mj_setup
    state = MjState(model, data)
    s1 = SiteSphere(name=SiteName("site1"))

    # Apply [10, 20, 30] Force and [1, 2, 3] Torque
    load = GeneralLoad(
        name="complex_load",
        action_site=s1,
        fx=lambda ud, s: 10.0,
        fy=lambda ud, s: 20.0,
        fz=lambda ud, s: 30.0,
        tx=lambda ud, s: 1.0,
        ty=lambda ud, s: 2.0,
        tz=lambda ud, s: 3.0,
    )
    load.resolve_ids(state)

    f_world, t_world = load.calculate(state)

    assert np.allclose(f_world, [10, 20, 30])
    assert np.allclose(t_world, [1, 2, 3])


def test_point_to_point_validation_error() -> None:
    """Verify that PointToPointForce rejects 'rel_to_site' via Pydantic validator."""
    s1 = SiteSphere(name=SiteName("s1"))
    s2 = SiteSphere(name=SiteName("s2"))

    # We use the constructor directly to bypass the factory and hit the validator
    with pytest.raises(ValueError, match="cannot use 'rel_to_site'"):
        PointToPointForce(
            name="err",
            action_site=s1,
            xtion_site=s2,
            rel_to_site=s1,  # This triggers your _validate_frame method
            magnitude_func=lambda ud, s: 0.0,
        )


def test_stochastic_named_value_unwrap(
    basic_mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    """Verify that stiffness/damping work when passed as NamedValues."""
    model, data = basic_mj_setup
    state = MjState(model, data)
    from mujoco_mojo.stochas import NamedValue, ValueName

    # Use a NamedValue for stiffness
    k_stochastic = NamedValue(name=ValueName("random_k"), stored_value=250.0)

    spring = PointToPointForce.ideal_spring(
        name="stoch_spring",
        action_site=SiteSphere(name=SiteName("site1")),
        xtion_site=SiteSphere(name=SiteName("site2")),
        stiffness=k_stochastic,
        rest_length=0.0,
    )
    spring.resolve_ids(state)

    # Dist=1.0, k=250. Force should be 250N.
    f, _ = spring.calculate(state)
    assert np.linalg.norm(f) == pytest.approx(250.0)


def test_scalar_torque_math(
    basic_mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    """Verify ScalarTorque applies torque along the site's local X-axis."""
    model, data = basic_mj_setup
    state = MjState(model, data)
    s1 = SiteSphere(name=SiteName("site1"))

    # Apply 15Nm torque
    torque = ScalarTorque(name="motor", action_site=s1, scalar_func=lambda ud, s: 15.0)
    torque.resolve_ids(state)

    # At identity, local X is world X
    _, t_world = torque.calculate(state)
    assert np.allclose(t_world, [15.0, 0, 0])


def test_body_reaction_force_to_world(
    basic_mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    """Verify that if xtion_body is None, only the action force is applied."""
    model, data = basic_mj_setup
    state = MjState(model, data)
    s1 = SiteSphere(name=SiteName("site1"))

    # xtion_body is None by default in BodyReactionForce
    force = VectorForce(name="gravity_sim", action_site=s1, fz=lambda ud, s: -10.0)
    force.resolve_ids(state)

    data.qfrc_applied.fill(0)
    force.apply_load(state)

    # Body 1 (indices 0-5) should feel the force
    assert data.qfrc_applied[2] == -10.0
    # Body 2 (indices 6-11) should feel NOTHING (no reaction body)
    assert np.all(data.qfrc_applied[6:] == 0)


def test_handle_inactive_clears_cached_force(
    basic_mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    """handle_inactive() zeroes _last_f/_last_t when the load is toggled off with a cached force."""
    model, data = basic_mj_setup
    state = MjState(model, data)
    s1 = SiteSphere(name=SiteName("site1"))

    force = ScalarForce(name="thruster", action_site=s1, scalar_func=lambda ud, s: 50.0)
    force.resolve_ids(state)
    force.apply_load(state)

    # confirm a force was cached
    assert force._last_f[3] > 0

    # deactivate and step again - handle_inactive should fire
    force.active = False
    force.apply_load(state)

    assert np.all(force._last_f == 0)
    assert np.all(force._last_t == 0)


def test_get_visuals_returns_action_arrow_after_force(
    basic_mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    """get_visuals() returns an ArrowConfig for the action force after a non-zero force is applied."""
    model, data = basic_mj_setup
    state = MjState(model, data)
    s1 = SiteSphere(name=SiteName("site1"))

    force = ScalarForce(name="thruster", action_site=s1, scalar_func=lambda ud, s: 50.0)
    force.resolve_ids(state)
    force.apply_load(state)

    visuals = force.get_visuals(state)

    assert len(visuals) == 1
    arrow = visuals[0]
    assert isinstance(arrow, ArrowConfig)
    assert arrow.is_torque is False
    assert np.allclose(arrow.vec, [50.0, 0, 0])


def test_get_visuals_returns_torque_arrow(
    basic_mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    """get_visuals() returns an ArrowConfig with is_torque=True when torque is non-zero."""
    model, data = basic_mj_setup
    state = MjState(model, data)
    s1 = SiteSphere(name=SiteName("site1"))

    twister = ScalarTorque(
        name="twister", action_site=s1, scalar_func=lambda ud, s: 10.0
    )
    twister.resolve_ids(state)
    twister.apply_load(state)

    visuals = twister.get_visuals(state)

    assert len(visuals) == 1
    arrow = visuals[0]
    assert isinstance(arrow, ArrowConfig)
    assert arrow.is_torque is True
    assert np.allclose(arrow.vec, [10.0, 0, 0])


def test_get_visuals_uses_default_scale_of_one_when_not_overridden(
    basic_mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    """get_visuals() falls back to VisualizationSettings' length/width scale (1.0 by default) when the Load doesn't override it."""
    model, data = basic_mj_setup
    state = MjState(model, data)
    s1 = SiteSphere(name=SiteName("site1"))

    twister = ScalarTorque(
        name="twister", action_site=s1, scalar_func=lambda ud, s: 10.0
    )
    twister.resolve_ids(state)
    twister.apply_load(state)

    arrow = twister.get_visuals(state)[0]
    assert arrow.length_scale == 1.0
    assert arrow.width_scale == 1.0


def test_get_visuals_respects_per_load_scale_override(
    basic_mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    """A Load's own torque_length_scale/torque_width_scale override the global VisualizationSettings default."""
    model, data = basic_mj_setup
    state = MjState(model, data)
    s1 = SiteSphere(name=SiteName("site1"))

    twister = ScalarTorque(
        name="twister",
        action_site=s1,
        scalar_func=lambda ud, s: 10.0,
        torque_length_scale=2.5,
        torque_width_scale=0.5,
    )
    twister.resolve_ids(state)
    twister.apply_load(state)

    arrow = twister.get_visuals(state)[0]
    assert arrow.length_scale == 2.5
    assert arrow.width_scale == 0.5


def test_ptp_get_visuals_includes_reaction_arrow(
    basic_mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    """PointToPointForce.get_visuals() includes a reaction arrow at xtion_site with negated direction."""
    model, data = basic_mj_setup
    state = MjState(model, data)
    s1 = SiteSphere(name=SiteName("site1"), size=1)
    s2 = SiteSphere(name=SiteName("site2"), size=1)

    spring = PointToPointForce.ideal_spring(
        name="spring", action_site=s1, xtion_site=s2, stiffness=100.0, rest_length=0.5
    )
    spring.resolve_ids(state)
    spring.apply_load(state)

    visuals = spring.get_visuals(state)

    # action arrow + reaction arrow = 2 visuals
    assert len(visuals) == 2
    reaction = visuals[1]
    assert isinstance(reaction, ArrowConfig)
    assert reaction.is_torque is False
    # reaction arrow points opposite to the action force
    assert np.dot(reaction.vec, visuals[0].vec) < 0


def test_load_request_posts_xyzm_signals(
    basic_mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
    tmp_path: Path,
) -> None:
    """request() registers a sampler that posts x/y/z/m for force and torque to signal_manager."""
    model, data = basic_mj_setup
    state = MjState(model, data)
    s1 = SiteSphere(name=SiteName("site1"))

    sm = SignalManager(export_path=tmp_path / "tel.parquet")
    force = ScalarForce(name="thruster", action_site=s1, scalar_func=lambda ud, s: 30.0)
    force.resolve_ids(state)
    force.apply_load(state)

    # register the sampler
    force.request(sm, channels=["force"])

    # trigger samplers
    sm.record(state)

    # the sampler should have posted 4 values (x, y, z, m) for force
    assert "Loads/thruster/force:x" in sm._key_to_idx
    assert "Loads/thruster/force:m" in sm._key_to_idx
    # x-component should match the cached force
    x_idx: int = sm._key_to_idx["Loads/thruster/force:x"]
    assert sm._data_buffer[0, x_idx] == pytest.approx(30.0)


def test_load_request_tags_builtin_dimension_metadata(
    basic_mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
    tmp_path: Path,
) -> None:
    """request() tags force as force-dimension and torque as torque-dimension."""
    model, data = basic_mj_setup
    state = MjState(model, data)
    s1 = SiteSphere(name=SiteName("site1"))

    sm = SignalManager(export_path=tmp_path / "tel.parquet")
    force = ScalarForce(name="thruster", action_site=s1, scalar_func=lambda ud, s: 30.0)
    force.resolve_ids(state)
    force.apply_load(state)

    force.request(sm, channels=["force", "torque"])
    sm.record(state)

    assert sm._column_metadata["Loads/thruster/force:x"].model_dump() == {
        "description": "Force applied by load thruster in the world frame",
        "dimension": "[mass] * [length] / [time] ** 2",
        "transform_type": "vector",
    }
    assert sm._column_metadata["Loads/thruster/torque:x"].model_dump() == {
        "description": "Torque applied by load thruster in the world frame",
        "dimension": "[length] ** 2 * [mass] / [time] ** 2",
        "quantity": "torque",
        "transform_type": "vector",
    }


def test_load_request_metadata_override(
    basic_mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
    tmp_path: Path,
) -> None:
    """A caller-supplied metadata dict extends the built-in default for a channel."""
    model, data = basic_mj_setup
    state = MjState(model, data)
    s1 = SiteSphere(name=SiteName("site1"))

    sm = SignalManager(export_path=tmp_path / "tel.parquet")
    force = ScalarForce(name="thruster", action_site=s1, scalar_func=lambda ud, s: 30.0)
    force.resolve_ids(state)
    force.apply_load(state)

    force.request(sm, channels={"force": {"display_name": "Thrust"}})
    sm.record(state)

    assert sm._column_metadata["Loads/thruster/force:x"].model_dump() == {
        "description": "Force applied by load thruster in the world frame",
        "dimension": "[mass] * [length] / [time] ** 2",
        "transform_type": "vector",
        "display_name": "Thrust",
    }


def test_ptp_apply_load_inactive_does_not_apply_reaction(
    basic_mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    """PointToPointForce.apply_load with active=False skips both action and reaction forces."""
    model, data = basic_mj_setup
    state = MjState(model, data)
    s1 = SiteSphere(name=SiteName("site1"), size=1)
    s2 = SiteSphere(name=SiteName("site2"), size=1)

    spring = PointToPointForce.ideal_spring(
        name="spring", action_site=s1, xtion_site=s2, stiffness=100.0, rest_length=0.5
    )
    spring.active = False
    spring.resolve_ids(state)

    data.qfrc_applied.fill(0)
    spring.apply_load(state)

    assert np.all(data.qfrc_applied == 0)


def test_ptp_get_visuals_inactive_returns_empty(
    basic_mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    """PointToPointForce.get_visuals returns [] when active=False."""
    model, data = basic_mj_setup
    state = MjState(model, data)
    s1 = SiteSphere(name=SiteName("site1"), size=1)
    s2 = SiteSphere(name=SiteName("site2"), size=1)

    spring = PointToPointForce.ideal_spring(
        name="spring", action_site=s1, xtion_site=s2, stiffness=100.0, rest_length=0.5
    )
    spring.active = False
    spring.resolve_ids(state)

    visuals: list[ArrowConfig] = spring.get_visuals(state)
    assert visuals == []


def test_tension_spring_produces_force_when_extended(
    basic_mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    """tension_spring() returns a non-zero force when dist > rest_length."""
    model, data = basic_mj_setup
    state = MjState(model, data)
    s1 = SiteSphere(name=SiteName("site1"), size=1)
    s2 = SiteSphere(name=SiteName("site2"), size=1)

    # dist = 1.0, rest_length = 0.5 → extended → force active
    cable = PointToPointForce.tension_spring(
        name="cable", action_site=s1, xtion_site=s2, stiffness=100.0, rest_length=0.5
    )
    cable.resolve_ids(state)
    force, _ = cable.calculate(state)

    assert np.linalg.norm(force) == pytest.approx(50.0, abs=1e-4)


# JointFriction fixtures and helpers


HINGE_XML = """
<mujoco>
    <worldbody>
        <body name="rotor">
            <joint name="hinge" type="hinge" axis="0 0 1"/>
            <geom type="sphere" size="0.1"/>
        </body>
    </worldbody>
</mujoco>
"""

SLIDE_XML = """
<mujoco>
    <worldbody>
        <body name="slider">
            <joint name="slide" type="slide" axis="1 0 0"/>
            <geom type="sphere" size="0.1"/>
        </body>
    </worldbody>
</mujoco>
"""


def _hinge_state(vel: float = 0.0) -> MjState:
    model = mujoco.MjModel.from_xml_string(HINGE_XML)
    data = mujoco.MjData(model)
    data.qvel[0] = vel
    mujoco.mj_forward(model, data)
    return MjState(model, data)


def _slide_state(vel: float = 0.0) -> MjState:
    model = mujoco.MjModel.from_xml_string(SLIDE_XML)
    data = mujoco.MjData(model)
    data.qvel[0] = vel
    mujoco.mj_forward(model, data)
    return MjState(model, data)


def _hinge_joint() -> Joint:
    return Joint(name=JointName("hinge"))


def _slide_joint() -> Joint:
    return Joint(name=JointName("slide"))


# coulomb_simple


def test_coulomb_opposes_positive_velocity() -> None:
    state = _hinge_state(vel=2.0)
    fric = JointFriction.coulomb_simple(name="c", joint=_hinge_joint(), magnitude=5.0)
    fric.resolve_ids(state)
    fric.apply_load(state)
    assert state.data.qfrc_applied[0] == pytest.approx(-5.0)


def test_coulomb_opposes_negative_velocity() -> None:
    state = _hinge_state(vel=-3.0)
    fric = JointFriction.coulomb_simple(name="c", joint=_hinge_joint(), magnitude=5.0)
    fric.resolve_ids(state)
    fric.apply_load(state)
    assert state.data.qfrc_applied[0] == pytest.approx(5.0)


def test_coulomb_zero_at_standstill() -> None:
    state = _hinge_state(vel=0.0)
    fric = JointFriction.coulomb_simple(name="c", joint=_hinge_joint(), magnitude=5.0)
    fric.resolve_ids(state)
    fric.apply_load(state)
    assert state.data.qfrc_applied[0] == pytest.approx(0.0)


# viscous_simple


def test_viscous_proportional_to_velocity() -> None:
    state = _slide_state(vel=4.0)
    fric = JointFriction.viscous_simple(name="v", joint=_slide_joint(), damping=3.0)
    fric.resolve_ids(state)
    fric.apply_load(state)
    # -3.0 * 4.0 = -12.0
    assert state.data.qfrc_applied[0] == pytest.approx(-12.0)


def test_viscous_zero_at_standstill() -> None:
    state = _slide_state(vel=0.0)
    fric = JointFriction.viscous_simple(name="v", joint=_slide_joint(), damping=10.0)
    fric.resolve_ids(state)
    fric.apply_load(state)
    assert state.data.qfrc_applied[0] == pytest.approx(0.0)


# coulomb_viscous_simple


def test_coulomb_viscous_combined() -> None:
    state = _hinge_state(vel=2.0)
    fric = JointFriction.coulomb_viscous_simple(
        name="cv", joint=_hinge_joint(), coulomb=3.0, viscous=1.0
    )
    fric.resolve_ids(state)
    fric.apply_load(state)
    # coulomb term = -3.0, viscous term = -1.0 * 2.0 = -2.0 → total = -5.0
    assert state.data.qfrc_applied[0] == pytest.approx(-5.0)


def test_coulomb_viscous_zero_velocity_no_coulomb() -> None:
    state = _hinge_state(vel=0.0)
    fric = JointFriction.coulomb_viscous_simple(
        name="cv", joint=_hinge_joint(), coulomb=10.0, viscous=5.0
    )
    fric.resolve_ids(state)
    fric.apply_load(state)
    # below threshold: no coulomb; viscous = -5.0 * 0.0 = 0
    assert state.data.qfrc_applied[0] == pytest.approx(0.0)


# stribeck_simple


def test_stribeck_static_greater_than_kinetic() -> None:
    """At low velocity the Stribeck curve produces more friction than the kinetic floor."""
    coulomb, static, vs = 1.0, 5.0, 0.1
    low_vel, high_vel = 1e-4, 10.0

    low_vel_state = _hinge_state(vel=low_vel)
    high_vel_state = _hinge_state(vel=high_vel)
    joint = _hinge_joint()

    fric_low = JointFriction.stribeck_simple(
        name="s", joint=joint, coulomb=coulomb, static=static, stribeck_velocity=vs
    )
    fric_high = JointFriction.stribeck_simple(
        name="s", joint=joint, coulomb=coulomb, static=static, stribeck_velocity=vs
    )

    fric_low.resolve_ids(low_vel_state)
    fric_low.apply_load(low_vel_state)

    fric_high.resolve_ids(high_vel_state)
    fric_high.apply_load(high_vel_state)

    expected_low = -(coulomb + (static - coulomb) * np.exp(-low_vel / vs))
    expected_high = -(coulomb + (static - coulomb) * np.exp(-high_vel / vs))

    assert low_vel_state.data.qfrc_applied[0] == pytest.approx(expected_low, rel=1e-6)
    assert high_vel_state.data.qfrc_applied[0] == pytest.approx(expected_high, rel=1e-6)


def test_stribeck_formula_exact() -> None:
    """F = -(coulomb + (static-coulomb)*exp(-|v|/vs) + viscous*|v|)*sign(v)."""
    vel = 1.0
    coulomb, static, vs, viscous = 2.0, 5.0, 0.5, 0.3
    state = _hinge_state(vel=vel)
    fric = JointFriction.stribeck_simple(
        name="s",
        joint=_hinge_joint(),
        coulomb=coulomb,
        static=static,
        stribeck_velocity=vs,
        viscous=viscous,
    )
    fric.resolve_ids(state)
    fric.apply_load(state)

    expected = -(coulomb + (static - coulomb) * np.exp(-vel / vs) + viscous * vel)
    assert state.data.qfrc_applied[0] == pytest.approx(expected, rel=1e-6)


def test_stribeck_zero_at_standstill() -> None:
    state = _hinge_state(vel=0.0)
    fric = JointFriction.stribeck_simple(
        name="s", joint=_hinge_joint(), coulomb=3.0, static=6.0, stribeck_velocity=0.1
    )
    fric.resolve_ids(state)
    fric.apply_load(state)
    assert state.data.qfrc_applied[0] == pytest.approx(0.0)


# karnopp


DRIVEN_HINGE_XML = """
<mujoco>
    <worldbody>
        <body name="rotor">
            <joint name="hinge" type="hinge" axis="0 1 0"/>
            <geom type="sphere" size="0.1" pos="0.3 0 0" mass="1"/>
        </body>
    </worldbody>
</mujoco>
"""

UNDRIVEN_HINGE_XML = """
<mujoco>
    <worldbody>
        <body name="rotor">
            <joint name="hinge" type="hinge" axis="0 0 1"/>
            <geom type="sphere" size="0.1" mass="1"/>
        </body>
    </worldbody>
</mujoco>
"""

DRIVEN_SLIDE_XML = """
<mujoco>
    <worldbody>
        <body name="slide">
            <joint name="slide" type="slide" axis="1 0 0" stiffness="50"/>
            <geom type="sphere" size="0.1" mass="1"/>
        </body>
    </worldbody>
</mujoco>
"""


def _driven_hinge_state(vel: float = 0.0) -> MjState:
    """Hinge with an offset mass: gravity both drives rotation (qfrc_smooth) and loads the bearing (cfrc_int), with no active limit/equality constraint."""
    model = mujoco.MjModel.from_xml_string(DRIVEN_HINGE_XML)
    data = mujoco.MjData(model)
    data.qvel[0] = vel
    mujoco.mj_forward(model, data)
    mujoco.mj_rnePostConstraint(model, data)
    return MjState(model, data)


def _undriven_hinge_state(vel: float = 0.0) -> MjState:
    """Hinge whose mass sits exactly on the rotation axis: gravity loads the bearing (translation is rigid) but drives no rotation (zero torque about the axis)."""
    model = mujoco.MjModel.from_xml_string(UNDRIVEN_HINGE_XML)
    data = mujoco.MjData(model)
    data.qvel[0] = vel
    mujoco.mj_forward(model, data)
    mujoco.mj_rnePostConstraint(model, data)
    return MjState(model, data)


def _driven_slide_state(qpos: float = 0.0, vel: float = 0.0) -> MjState:
    """Horizontal slider with gravity (radial load) and a spring along its own free axis."""
    model = mujoco.MjModel.from_xml_string(DRIVEN_SLIDE_XML)
    data = mujoco.MjData(model)
    data.qpos[0] = qpos
    data.qvel[0] = vel
    mujoco.mj_forward(model, data)
    mujoco.mj_rnePostConstraint(model, data)
    return MjState(model, data)


def test_rt_bearing_load_hinge_uses_full_reaction_force() -> None:
    """For a hinge, rt_bearing_load is the full cfrc_int force magnitude (no limit needed since qfrc_constraint is zero here)."""
    state = _driven_hinge_state(vel=0.0)
    joint = _hinge_joint()
    assert state.data.qfrc_constraint[0] == pytest.approx(0.0)
    expected = float(np.linalg.norm(state.data.cfrc_int[1][3:6]))
    assert joint.rt_bearing_load(state) == pytest.approx(expected, rel=1e-6)
    assert expected > 0.0  # sanity check: gravity is actually loading the bearing


def test_rt_bearing_load_slide_excludes_axial_component() -> None:
    """For a slide joint, rt_bearing_load excludes the component along the (frictionless-by-definition) slide axis."""
    state = _driven_slide_state(qpos=0.2, vel=0.0)
    joint = Joint(name=JointName("slide"))
    force = state.data.cfrc_int[1][3:6]
    assert (
        abs(force[0]) > 0.0
    )  # sanity check: the spring is contributing along the axis
    expected_radial = float(np.linalg.norm(force[1:3]))  # perpendicular to axis (1,0,0)
    assert joint.rt_bearing_load(state) == pytest.approx(expected_radial, rel=1e-6)


def test_karnopp_stuck_with_no_driving_force_is_zero() -> None:
    """Stuck (below velocity_threshold) with nothing pushing on the joint produces no friction, even though the bearing itself is loaded."""
    state = _undriven_hinge_state(vel=0.0)
    bearing_load = float(np.linalg.norm(state.data.cfrc_int[1][3:6]))
    assert (
        bearing_load > 0.0
    )  # sanity check: the bearing is loaded (gravity), just not driving rotation
    assert state.data.qfrc_smooth[0] == pytest.approx(0.0)

    fric = JointFriction.karnopp(
        name="k",
        joint=_hinge_joint(),
        mu_kinetic=0.5,
        mu_static=0.9,
        velocity_threshold=0.01,
    )
    fric.resolve_ids(state)
    fric.apply_load(state)
    assert state.data.qfrc_applied[0] == pytest.approx(0.0)


def test_karnopp_holds_when_static_limit_sufficient() -> None:
    """Stuck, with a driving force and a static limit well above it: friction exactly cancels the driving force."""
    state = _driven_hinge_state(vel=0.0)
    driving = float(state.data.qfrc_smooth[0])
    assert abs(driving) > 0.0  # sanity check: gravity is actually driving the joint

    fric = JointFriction.karnopp(
        name="k",
        joint=_hinge_joint(),
        mu_kinetic=0.1,
        mu_static=10.0,
        velocity_threshold=0.01,
    )
    fric.resolve_ids(state)
    fric.apply_load(state)
    assert state.data.qfrc_applied[0] == pytest.approx(-driving, rel=1e-6)


def test_karnopp_breaks_away_when_static_limit_insufficient() -> None:
    """Stuck, with a driving force exceeding the static limit: friction saturates at the limit instead of fully holding."""
    mu_static = 0.01
    state = _driven_hinge_state(vel=0.0)
    driving = float(state.data.qfrc_smooth[0])
    bearing_load = float(np.linalg.norm(state.data.cfrc_int[1][3:6]))
    max_static = mu_static * bearing_load
    assert max_static < abs(
        driving
    )  # sanity check: the limit can't hold the driving force

    fric = JointFriction.karnopp(
        name="k",
        joint=_hinge_joint(),
        mu_kinetic=0.1,
        mu_static=mu_static,
        velocity_threshold=0.01,
    )
    fric.resolve_ids(state)
    fric.apply_load(state)
    assert abs(state.data.qfrc_applied[0]) == pytest.approx(max_static, rel=1e-6)
    # friction opposes the driving force, not just any arbitrary direction
    assert np.sign(state.data.qfrc_applied[0]) == -np.sign(driving)


def test_karnopp_sliding_uses_kinetic_coefficient() -> None:
    """Sliding (at or above velocity_threshold) uses mu_kinetic, ignoring mu_static entirely."""
    mu_kinetic = 0.3
    state = _driven_hinge_state(vel=2.0)
    bearing_load = float(np.linalg.norm(state.data.cfrc_int[1][3:6]))

    fric = JointFriction.karnopp(
        name="k",
        joint=_hinge_joint(),
        mu_kinetic=mu_kinetic,
        mu_static=10.0,
        velocity_threshold=0.01,
    )
    fric.resolve_ids(state)
    fric.apply_load(state)
    assert state.data.qfrc_applied[0] == pytest.approx(
        -mu_kinetic * bearing_load, rel=1e-6
    )


def test_karnopp_sliding_viscous_term_added() -> None:
    """The viscous term adds -viscous*v on top of the kinetic term while sliding."""
    mu_kinetic, viscous, vel = 0.3, 1.5, 2.0
    state = _driven_hinge_state(vel=vel)
    bearing_load = float(np.linalg.norm(state.data.cfrc_int[1][3:6]))

    fric = JointFriction.karnopp(
        name="k",
        joint=_hinge_joint(),
        mu_kinetic=mu_kinetic,
        mu_static=10.0,
        velocity_threshold=0.01,
        viscous=viscous,
    )
    fric.resolve_ids(state)
    fric.apply_load(state)
    expected = -mu_kinetic * bearing_load - viscous * vel
    assert state.data.qfrc_applied[0] == pytest.approx(expected, rel=1e-6)


def test_karnopp_named_value_runtime_mutation() -> None:
    """Changing the NamedValue mu_kinetic after construction affects the applied force."""
    state = _driven_hinge_state(vel=2.0)
    bearing_load = float(np.linalg.norm(state.data.cfrc_int[1][3:6]))
    mu_kinetic = NamedValue(name=ValueName("mu_kinetic"), stored_value=0.2)
    fric = JointFriction.karnopp(
        name="k",
        joint=_hinge_joint(),
        mu_kinetic=mu_kinetic,
        mu_static=10.0,
        velocity_threshold=0.01,
    )
    fric.resolve_ids(state)
    fric.apply_load(state)
    assert state.data.qfrc_applied[0] == pytest.approx(-0.2 * bearing_load, rel=1e-6)

    mu_kinetic.stored_value = 0.5
    state.data.qfrc_applied.fill(0)
    fric.apply_load(state)
    assert state.data.qfrc_applied[0] == pytest.approx(-0.5 * bearing_load, rel=1e-6)


# named value runtime mutation


def test_coulomb_named_value_runtime_mutation() -> None:
    """Changing the NamedValue after construction affects the applied force."""
    state = _hinge_state(vel=1.0)
    mag = NamedValue(name=ValueName("mag"), stored_value=4.0)
    fric = JointFriction.coulomb_simple(name="c", joint=_hinge_joint(), magnitude=mag)
    fric.resolve_ids(state)
    fric.apply_load(state)
    assert state.data.qfrc_applied[0] == pytest.approx(-4.0)

    mag.stored_value = 9.0
    state.data.qfrc_applied.fill(0)
    fric.apply_load(state)
    assert state.data.qfrc_applied[0] == pytest.approx(-9.0)


# active flag


def test_joint_friction_inactive_produces_no_force() -> None:
    state = _hinge_state(vel=5.0)
    fric = JointFriction.coulomb_simple(name="c", joint=_hinge_joint(), magnitude=10.0)
    fric.active = False
    fric.resolve_ids(state)
    fric.apply_load(state)
    assert state.data.qfrc_applied[0] == pytest.approx(0.0)


# telemetry


def test_joint_friction_request_registers_sampler(tmp_path: Path) -> None:
    state = _hinge_state(vel=2.0)
    sm = SignalManager(export_path=tmp_path / "tel.parquet")
    fric = JointFriction.coulomb_simple(
        name="brake", joint=_hinge_joint(), magnitude=7.0
    )
    fric.resolve_ids(state)
    fric.apply_load(state)
    fric.request(sm)
    sm.record(state)
    # world-frame telemetry: x/y/z components + magnitude
    assert "Loads/brake/friction:x" in sm._key_to_idx
    assert "Loads/brake/friction:z" in sm._key_to_idx
    assert "Loads/brake/friction:m" in sm._key_to_idx
    # hinge axis is (0,0,1) so torque is along Z; x and y should be ~0
    z_idx = sm._key_to_idx["Loads/brake/friction:z"]
    assert sm._data_buffer[0, z_idx] == pytest.approx(-7.0)


def test_joint_friction_request_tags_hinge_with_torque_metadata(tmp_path: Path) -> None:
    """A hinge joint's friction is tagged as torque."""
    state = _hinge_state(vel=2.0)
    sm = SignalManager(export_path=tmp_path / "tel.parquet")
    fric = JointFriction.coulomb_simple(
        name="brake", joint=_hinge_joint(), magnitude=7.0
    )
    fric.resolve_ids(state)
    fric.apply_load(state)
    fric.request(sm)
    sm.record(state)

    assert sm._column_metadata["Loads/brake/friction:x"].model_dump() == {
        "description": "Friction applied to joint hinge by load brake, in the world frame",
        "dimension": "[length] ** 2 * [mass] / [time] ** 2",
        "quantity": "torque",
        "transform_type": "vector",
    }


def test_joint_friction_request_tags_slide_with_force_metadata(tmp_path: Path) -> None:
    """A slide joint's friction is tagged as force."""
    state = _slide_state(vel=2.0)
    sm = SignalManager(export_path=tmp_path / "tel.parquet")
    fric = JointFriction.viscous_simple(name="brake", joint=_slide_joint(), damping=3.0)
    fric.resolve_ids(state)
    fric.apply_load(state)
    fric.request(sm)
    sm.record(state)

    assert sm._column_metadata["Loads/brake/friction:x"].model_dump() == {
        "description": "Friction applied to joint slide by load brake, in the world frame",
        "dimension": "[mass] * [length] / [time] ** 2",
        "transform_type": "vector",
    }


def test_joint_friction_request_metadata_override(tmp_path: Path) -> None:
    """A caller-supplied metadata dict extends the built-in default."""
    state = _hinge_state(vel=2.0)
    sm = SignalManager(export_path=tmp_path / "tel.parquet")
    fric = JointFriction.coulomb_simple(
        name="brake", joint=_hinge_joint(), magnitude=7.0
    )
    fric.resolve_ids(state)
    fric.apply_load(state)
    fric.request(sm, metadata={"friction": {"display_name": "Brake Torque"}})
    sm.record(state)

    assert sm._column_metadata["Loads/brake/friction:x"].model_dump() == {
        "description": "Friction applied to joint hinge by load brake, in the world frame",
        "dimension": "[length] ** 2 * [mass] / [time] ** 2",
        "quantity": "torque",
        "transform_type": "vector",
        "display_name": "Brake Torque",
    }


def test_joint_friction_request_raises_without_joint_name(tmp_path: Path) -> None:
    unnamed = Joint()  # no name
    fric = JointFriction.coulomb_simple(name="c", joint=unnamed, magnitude=1.0)
    sm = SignalManager(export_path=tmp_path / "tel.parquet")
    with pytest.raises(ValueError, match="no name"):
        fric.request(sm)


BALL_XML = """
<mujoco>
    <worldbody>
        <body name="b">
            <joint name="ball" type="ball"/>
            <geom type="sphere" size="0.1"/>
        </body>
    </worldbody>
</mujoco>
"""

FREE_XML = """
<mujoco>
    <worldbody>
        <body name="b">
            <freejoint name="free"/>
            <geom type="sphere" size="0.1"/>
        </body>
    </worldbody>
</mujoco>
"""


def _ball_state(omega: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> MjState:
    model = mujoco.MjModel.from_xml_string(BALL_XML)
    data = mujoco.MjData(model)
    data.qvel[0:3] = omega
    mujoco.mj_forward(model, data)
    return MjState(model, data)


def _ball_joint() -> Joint:
    return Joint(name=JointName("ball"))


def test_joint_friction_rejects_free_joint() -> None:
    """Free joints are not physical constraints; JointFriction rejects them."""
    model = mujoco.MjModel.from_xml_string(FREE_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    state = MjState(model, data)

    fric = JointFriction.coulomb_simple(
        name="c", joint=Joint(name=JointName("free")), magnitude=1.0
    )
    with pytest.raises(ValueError, match="hinge, slide, or ball"):
        fric.resolve_ids(state)


# ball joint friction


def test_ball_coulomb_opposes_velocity_direction() -> None:
    """Coulomb friction on a ball joint produces a torque exactly opposing omega."""
    omega = (1.0, 2.0, 2.0)  # speed = 3.0
    state = _ball_state(omega=omega)
    magnitude = 6.0
    fric = JointFriction.coulomb_simple(
        name="b", joint=_ball_joint(), magnitude=magnitude
    )
    fric.resolve_ids(state)
    fric.apply_load(state)

    omega_arr = np.array(omega)
    speed = float(np.linalg.norm(omega_arr))
    expected = -magnitude * omega_arr / speed
    assert np.allclose(state.data.qfrc_applied[0:3], expected, atol=1e-10)


def test_ball_viscous_proportional_to_velocity() -> None:
    """Viscous friction on a ball joint produces torque proportional to each component."""
    omega = (1.0, -2.0, 3.0)
    damping = 4.0
    state = _ball_state(omega=omega)
    fric = JointFriction.viscous_simple(name="b", joint=_ball_joint(), damping=damping)
    fric.resolve_ids(state)
    fric.apply_load(state)

    expected = -damping * np.array(omega)
    assert np.allclose(state.data.qfrc_applied[0:3], expected, atol=1e-10)


def test_ball_stribeck_opposes_velocity_direction() -> None:
    """Stribeck on a ball joint: friction magnitude from |omega|, direction from -omega_hat."""
    omega = (3.0, 4.0, 0.0)  # speed = 5.0
    coulomb, static, vs = 1.0, 4.0, 1.0
    state = _ball_state(omega=omega)
    fric = JointFriction.stribeck_simple(
        name="b",
        joint=_ball_joint(),
        coulomb=coulomb,
        static=static,
        stribeck_velocity=vs,
    )
    fric.resolve_ids(state)
    fric.apply_load(state)

    speed = float(np.linalg.norm(omega))
    mag = coulomb + (static - coulomb) * np.exp(-speed / vs)
    expected = -mag * np.array(omega) / speed
    assert np.allclose(state.data.qfrc_applied[0:3], expected, atol=1e-10)


# custom friction_func receives state


def test_friction_func_receives_state() -> None:
    """friction_func signature is (vel, state) -> ndarray; state is the live MjState."""
    captured: list[MjState] = []

    def custom_func(vel: np.ndarray, state: MjState) -> np.ndarray:
        captured.append(state)
        return -vel

    state = _hinge_state(vel=3.0)
    fric = JointFriction(
        name="custom",
        joint=_hinge_joint(),
        friction_func=custom_func,
    )
    fric.resolve_ids(state)
    fric.apply_load(state)

    assert len(captured) == 1
    assert captured[0] is state
    assert state.data.qfrc_applied[0] == pytest.approx(-3.0)


# ActuatorControl

ACTUATED_SLIDE_XML = """
<mujoco>
    <worldbody>
        <body name="slider">
            <joint name="slide" type="slide" axis="1 0 0"/>
            <geom type="sphere" size="0.1"/>
        </body>
    </worldbody>
    <actuator>
        <motor joint="slide" name="motor1"/>
    </actuator>
</mujoco>
"""


def _actuated_slide_state() -> MjState:
    model = mujoco.MjModel.from_xml_string(ACTUATED_SLIDE_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return MjState(model, data)


def _motor() -> ActuatorMotor:
    return ActuatorMotor(name=ActuatorName("motor1"))


def test_actuator_load_constant_writes_ctrl() -> None:
    """constant() writes a fixed set point into mjData.ctrl for the resolved actuator."""
    state = _actuated_slide_state()
    load = ActuatorControl.constant(name="drive", actuator=_motor(), value=0.75)
    load.resolve_ids(state)
    load.apply_load(state)

    assert state.data.ctrl[0] == pytest.approx(0.75)


def test_actuator_load_constant_named_value_is_mutable_at_runtime() -> None:
    """constant() unwraps a NamedValue each timestep, picking up live updates."""
    state = _actuated_slide_state()
    set_point = NamedValue(name=ValueName("set_point"), stored_value=0.2)
    load = ActuatorControl.constant(name="drive", actuator=_motor(), value=set_point)
    load.resolve_ids(state)

    load.apply_load(state)
    assert state.data.ctrl[0] == pytest.approx(0.2)

    set_point.force_set_value(0.9, warn=False)
    load.apply_load(state)
    assert state.data.ctrl[0] == pytest.approx(0.9)


def test_actuator_load_custom_control_func_receives_state() -> None:
    """control_func signature is (user_data, state) -> float; state is the live MjState."""
    captured: list[MjState] = []

    def custom_func(ud: UserData | None, state: MjState) -> float:
        captured.append(state)
        return 0.5

    state = _actuated_slide_state()
    load = ActuatorControl(name="drive", actuator=_motor(), control_func=custom_func)
    load.resolve_ids(state)
    load.apply_load(state)

    assert len(captured) == 1
    assert captured[0] is state
    assert state.data.ctrl[0] == pytest.approx(0.5)


def test_actuator_load_inactive_does_not_write_ctrl() -> None:
    """When inactive, apply_load leaves mjData.ctrl untouched and resets cached telemetry to zero."""
    state = _actuated_slide_state()
    state.data.ctrl[0] = 0.4
    load = ActuatorControl.constant(name="drive", actuator=_motor(), value=1.0)
    load.active = False
    load.resolve_ids(state)
    load.apply_load(state)

    assert state.data.ctrl[0] == pytest.approx(0.4)
    assert load._last_ctrl == pytest.approx(0.0)


def test_actuator_load_runtime_manager_integration() -> None:
    """ActuatorControl survives RuntimeManager's default buffer clearing: apply_load runs after the clear, every step."""
    state = _actuated_slide_state()
    mgr = RuntimeManager()

    ActuatorControl.constant(
        name="drive", actuator=_motor(), value=0.75
    ).register_to_rm(mgr)

    mgr.step(state)

    assert state.data.ctrl[0] == pytest.approx(0.75)


def test_actuator_load_request_posts_ctrl_signal(tmp_path: Path) -> None:
    """request() registers a sampler that posts the last applied control value."""
    state = _actuated_slide_state()
    load = ActuatorControl.constant(name="drive", actuator=_motor(), value=0.6)
    load.resolve_ids(state)
    load.apply_load(state)

    sm = SignalManager(export_path=tmp_path / "tel.parquet")
    load.request(sm)
    sm.record(state)

    assert "Loads/drive:ctrl" in sm._key_to_idx
    ctrl_idx: int = sm._key_to_idx["Loads/drive:ctrl"]
    assert sm._data_buffer[0, ctrl_idx] == pytest.approx(0.6)


def test_actuator_load_request_ctrl_has_no_builtin_default(tmp_path: Path) -> None:
    """Ctrl has no built-in unit default (its units depend on gear/dyntype), only the scalar tag."""
    state = _actuated_slide_state()
    load = ActuatorControl.constant(name="drive", actuator=_motor(), value=0.6)
    load.resolve_ids(state)
    load.apply_load(state)

    sm = SignalManager(export_path=tmp_path / "tel.parquet")
    load.request(sm)
    sm.record(state)

    assert sm._column_metadata["Loads/drive:ctrl"].model_dump() == {
        "description": "Control value applied to actuator motor1 by load drive",
        "transform_type": "scalar",
    }


def test_actuator_load_request_metadata_override(tmp_path: Path) -> None:
    """A caller-supplied metadata dict supplies metadata for ctrl since there's no built-in default."""
    state = _actuated_slide_state()
    load = ActuatorControl.constant(name="drive", actuator=_motor(), value=0.6)
    load.resolve_ids(state)
    load.apply_load(state)

    sm = SignalManager(export_path=tmp_path / "tel.parquet")
    load.request(sm, metadata={"ctrl": {"unit": "newton"}})
    sm.record(state)

    assert sm._column_metadata["Loads/drive:ctrl"].model_dump() == {
        "description": "Control value applied to actuator motor1 by load drive",
        "unit": "newton",
        "transform_type": "scalar",
    }


# ActuatorGroupControl

TWO_ACTUATED_SLIDES_XML = """
<mujoco>
    <worldbody>
        <body name="first">
            <joint name="slide1" type="slide" axis="1 0 0"/>
            <geom type="sphere" size="0.1"/>
        </body>
        <body name="second" pos="1 0 0">
            <joint name="slide2" type="slide" axis="1 0 0"/>
            <geom type="sphere" size="0.1"/>
        </body>
    </worldbody>
    <actuator>
        <motor joint="slide1" name="motor1"/>
        <motor joint="slide2" name="motor2"/>
    </actuator>
</mujoco>
"""


def _two_actuated_slides_state() -> MjState:
    model = mujoco.MjModel.from_xml_string(TWO_ACTUATED_SLIDES_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return MjState(model, data)


def _group(
    control_func: Callable[[UserData | None, MjState], Sequence[float] | np.ndarray],
    **fields: Any,
) -> ActuatorGroupControl:
    # the actuators are given in the reverse of the model's order, so the ids are not just 0 and 1
    return ActuatorGroupControl(
        name="both",
        actuators={
            "second_command": ActuatorMotor(name=ActuatorName("motor2")),
            "first_command": ActuatorMotor(name=ActuatorName("motor1")),
        },
        control_func=control_func,
        **fields,
    )


def test_actuator_group_writes_each_value_to_its_actuator() -> None:
    """The values are matched to the actuators by position in `actuators`, not by the model's order."""
    state = _two_actuated_slides_state()
    load = _group(lambda ud, s: [0.25, -0.5])
    load.resolve_ids(state)
    load.apply_load(state)

    assert state.data.ctrl[1] == pytest.approx(0.25)
    assert state.data.ctrl[0] == pytest.approx(-0.5)


def test_actuator_group_calls_the_control_func_once_for_all_actuators() -> None:
    calls: list[MjState] = []

    def control_func(ud: UserData | None, state: MjState) -> np.ndarray:
        calls.append(state)
        return np.array([1.0, 2.0])

    state = _two_actuated_slides_state()
    load = _group(control_func)
    load.resolve_ids(state)
    load.apply_load(state)

    assert calls == [state]


def test_actuator_group_refuses_the_wrong_number_of_values() -> None:
    state = _two_actuated_slides_state()
    load = _group(lambda ud, s: [1.0])
    load.resolve_ids(state)

    with pytest.raises(ValueError, match=r"drives 2 actuators.*returned 1 values"):
        load.apply_load(state)


def test_actuator_group_without_actuators_is_refused() -> None:
    with pytest.raises(ValueError, match="has no actuators"):
        ActuatorGroupControl(name="none", actuators={}, control_func=lambda ud, s: [])


def test_actuator_group_inactive_does_not_write_ctrl() -> None:
    state = _two_actuated_slides_state()
    state.data.ctrl[:] = [0.4, 0.6]
    load = _group(lambda ud, s: [1.0, 1.0], active=False)
    load.resolve_ids(state)
    load.apply_load(state)

    assert list(state.data.ctrl) == pytest.approx([0.4, 0.6])
    assert list(load._last_ctrl) == pytest.approx([0.0, 0.0])


def test_actuator_group_runtime_manager_integration() -> None:
    """The group survives the runtime manager's buffer clearing, as a single `ActuatorControl` does."""
    state = _two_actuated_slides_state()
    manager = RuntimeManager()
    _group(lambda ud, s: [0.75, 0.5]).register_to_rm(manager)

    manager.step(state)

    assert state.data.ctrl[1] == pytest.approx(0.75)
    assert state.data.ctrl[0] == pytest.approx(0.5)


def test_actuator_group_logs_a_signal_for_each_actuator_named_by_its_key(
    tmp_path: Path,
) -> None:
    """Each actuator has the signal an `ActuatorControl` of that name would have had."""
    state = _two_actuated_slides_state()
    load = _group(lambda ud, s: [0.25, -0.5])
    load.resolve_ids(state)
    load.apply_load(state)

    sm = SignalManager(export_path=tmp_path / "tel.parquet")
    load.request(sm)
    sm.record(state)

    assert sm._data_buffer[0, sm._key_to_idx["Loads/second_command:ctrl"]] == (
        pytest.approx(0.25)
    )
    assert sm._data_buffer[0, sm._key_to_idx["Loads/first_command:ctrl"]] == (
        pytest.approx(-0.5)
    )
    assert sm._column_metadata["Loads/first_command:ctrl"].model_dump() == {
        "description": "Control value applied to actuator motor1 by load first_command",
        "transform_type": "scalar",
    }
