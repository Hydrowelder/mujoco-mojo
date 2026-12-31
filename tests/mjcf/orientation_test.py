# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

import mujoco
import numpy as np
import pytest

from mujoco_mojo.mjcf.orientation import AxisAngle, Euler, OrientationType, Quat, XYAxes
from mujoco_mojo.typing import Angle, EulerSeq


def mujoco_quat(euler: np.ndarray, eulerseq: EulerSeq) -> np.ndarray:
    """The orientation MuJoCo compiles from `euler` angles in degrees."""
    angles = " ".join(str(value) for value in euler)
    xml = f'<mujoco><compiler angle="degree" eulerseq="{eulerseq.value}"/><worldbody><body euler="{angles}"><geom size="1"/></body></worldbody></mujoco>'
    return mujoco.MjModel.from_xml_string(xml).body_quat[1]


def same_rotation(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two unit quaternions turn a body the same way, which either sign of one does."""
    return bool(np.isclose(abs(np.dot(a, b)), 1.0, atol=1e-7))


# three different angles about three axes, so an order or convention that is wrong cannot give the same rotation
ANGLES = np.asarray([30.0, 40.0, 50.0])


@pytest.mark.parametrize("seq", list(EulerSeq))
def test_euler_means_what_mujoco_compiles(seq: EulerSeq) -> None:
    quat = Euler(euler=ANGLES, eulerseq=seq).as_quat().quat

    assert same_rotation(np.asarray(quat), mujoco_quat(ANGLES, seq))


@pytest.mark.parametrize("seq", list(EulerSeq))
def test_euler_from_a_rotation_compiles_back_to_it(seq: EulerSeq) -> None:
    rotation = mujoco_quat(ANGLES, EulerSeq.xyz)

    euler = Quat(quat=rotation).as_euler(seq=seq)

    assert same_rotation(mujoco_quat(np.asarray(euler.euler), seq), rotation)


@pytest.mark.parametrize("seq", list(EulerSeq))
def test_euler_written_for_another_compiler_sequence(seq: EulerSeq) -> None:
    value = Euler(euler=ANGLES, eulerseq=EulerSeq.xyz).get_xml_value(
        target_degrees=Angle.DEGREE, target_eulerseq=seq
    )

    assert same_rotation(mujoco_quat(value, seq), mujoco_quat(ANGLES, EulerSeq.xyz))


@pytest.mark.parametrize("target", list(Angle))
@pytest.mark.parametrize("given", list(Angle))
def test_axis_angle_is_written_in_the_compiler_unit(
    given: Angle, target: Angle
) -> None:
    turn = {Angle.DEGREE: 90.0, Angle.RADIAN: np.pi / 2}
    value = AxisAngle(
        axisangle=np.asarray([0.0, 0.0, 1.0, turn[given]]), angle=given
    ).get_xml_value(target_degrees=target, target_eulerseq=EulerSeq.xyz)

    assert np.allclose(value, [0.0, 0.0, 1.0, turn[target]])


def test_axis_angle_with_angle_leaves_the_original_alone() -> None:
    # integers, which would cut 1.5708 to 1 if converted in place
    original = AxisAngle(axisangle=np.asarray([0, 0, 1, 90]), angle=Angle.DEGREE)

    converted = original.with_angle(Angle.RADIAN)

    assert np.allclose(converted.axisangle, [0.0, 0.0, 1.0, np.pi / 2])
    assert np.allclose(original.axisangle, [0.0, 0.0, 1.0, 90.0])


def test_quat_identity() -> None:
    """Verify Quat identity behavior and matrix conversion."""
    q = Quat(quat=np.asarray([1.0, 0.0, 0.0, 0.0]))
    assert np.allclose(q.as_matrix(), np.eye(3))
    assert q.type == OrientationType.QUAT


def test_euler_conversions() -> None:
    """Test Euler to matrix and back, including sequence changes."""
    # 90 degrees around Z
    e = Euler(euler=np.asarray([0, 0, 90]), eulerseq=EulerSeq.xyz, angle=Angle.DEGREE)

    mat = e.as_matrix()
    # Expected: x->y, y->-x, z->z
    expected = np.asarray([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    assert np.allclose(mat, expected, atol=1e-7)

    # Test with_eulerseq (convert xyz 90z to zyx)
    e_zyx = e.with_eulerseq(EulerSeq.zyx)
    assert e_zyx.eulerseq == EulerSeq.zyx
    assert np.allclose(e_zyx.as_matrix(), expected)


def test_axis_angle_with_helpers() -> None:
    """Test AxisAngle and its 'with_' modification methods."""
    aa = AxisAngle(axisangle=np.asarray([0, 0, 1, 90]), angle=Angle.DEGREE)

    # Change axis to X
    aa_x = aa.with_axis(np.asarray([1, 0, 0]))
    assert np.array_equal(np.asarray(aa_x.axisangle)[:3], [1, 0, 0])

    # Change angle value
    aa_180 = aa_x.with_angle_val(180.0)
    assert np.asarray(aa_180.axisangle)[3] == 180.0


def test_composition_and_inversion() -> None:
    """Test self * other and inv()."""
    # R1: 90 deg around X, R2: 90 deg around Y
    r1 = Euler(euler=np.asarray([90, 0, 0]))
    r2 = Euler(euler=np.asarray([0, 90, 0]))

    # Compose
    combined = r1 * r2
    assert isinstance(combined, Quat)  # Base class returns Quat for math

    # Invert
    inv_r1 = r1.inv()
    identity_check = r1 * inv_r1
    assert np.allclose(identity_check.as_matrix(), np.eye(3), atol=1e-7)


def test_angle_between() -> None:
    """Test the geodesic distance between orientations."""
    r1 = Euler(euler=np.asarray([0, 0, 0]))
    r2 = Euler(euler=np.asarray([0, 0, 90]))

    dist = r1.angle_between(r2, angle=Angle.DEGREE)
    assert pytest.approx(dist) == 90.0

    dist_rad = r1.angle_between(r2, angle=Angle.RADIAN)
    assert pytest.approx(dist_rad) == np.pi / 2


def test_look_at_factory() -> None:
    """Verify look_at produces the correct pointing vector."""
    # Look from origin toward +X
    target = [1, 0, 0]
    eye = [0, 0, 0]

    # Camera/Light convention: -Z points at target
    q = Quat.look_at(target=np.asarray(target), eye=np.asarray(eye), negative_z=True)

    # Forward vector in local space is [0, 0, -1]
    # Rotate it to world space; should match the pointing direction [1, 0, 0]
    world_forward = q.apply(np.asarray([0, 0, -1]))
    assert np.allclose(world_forward, [1, 0, 0], atol=1e-7)


def test_look_at_roll_zero_points_x_toward_world_z() -> None:
    """Verify roll=0 places the local X axis as close to world +Z as possible."""
    # Forward (world) = +X, since negative_z=False with target along +X
    q = Quat.look_at(
        target=np.asarray([1, 0, 0]), eye=np.asarray([0, 0, 0]), negative_z=False
    )

    # X axis in world space should be the projection of world +Z onto the
    # plane perpendicular to forward (+X), which is world +Z itself here.
    world_x_axis = q.apply(np.asarray([1, 0, 0]))
    assert np.allclose(world_x_axis, [0, 0, 1], atol=1e-7)


def test_look_at_roll_rotates_about_forward_axis() -> None:
    """Verify a 90 degree roll rotates the secondary axes but not the forward direction."""
    q_no_roll = Quat.look_at(
        target=np.asarray([1, 0, 0]), eye=np.asarray([0, 0, 0]), negative_z=False
    )
    q_rolled = Quat.look_at(
        target=np.asarray([1, 0, 0]),
        eye=np.asarray([0, 0, 0]),
        roll=90,
        negative_z=False,
    )

    # Forward direction is unaffected by roll.
    assert np.allclose(
        q_no_roll.apply(np.asarray([0, 0, 1])), q_rolled.apply(np.asarray([0, 0, 1]))
    )
    # A 90 degree roll moves the old X axis onto the old Y axis.
    assert np.allclose(
        q_rolled.apply(np.asarray([1, 0, 0])),
        q_no_roll.apply(np.asarray([0, 1, 0])),
        atol=1e-7,
    )


def test_look_at_roll_radians() -> None:
    """Verify roll accepts radians when angle=Angle.RADIAN."""
    q_deg = Quat.look_at(
        target=np.asarray([1, 0, 0]),
        eye=np.asarray([0, 0, 0]),
        roll=90,
        angle=Angle.DEGREE,
        negative_z=False,
    )
    q_rad = Quat.look_at(
        target=np.asarray([1, 0, 0]),
        eye=np.asarray([0, 0, 0]),
        roll=np.pi / 2,
        angle=Angle.RADIAN,
        negative_z=False,
    )

    assert np.allclose(q_deg.as_matrix(), q_rad.as_matrix(), atol=1e-7)


def test_look_at_up_overrides_roll() -> None:
    """Verify an explicit up vector takes precedence over roll and matches the legacy convention."""
    q = Quat.look_at(
        target=np.asarray([1, 0, 0]),
        eye=np.asarray([0, 0, 0]),
        up=np.asarray([0, 0, 1]),
        negative_z=False,
    )

    # Legacy convention: X = up x forward, Y = forward x X.
    world_x_axis = q.apply(np.asarray([1, 0, 0]))
    assert np.allclose(world_x_axis, np.cross([0, 0, 1], [1, 0, 0]), atol=1e-7)


def test_look_at_roll_handles_forward_colinear_with_world_z() -> None:
    """Verify look_at falls back gracefully when forward is colinear with world +Z."""
    q = Quat.look_at(
        target=np.asarray([0, 0, 0]), eye=np.asarray([0, 0, 1]), negative_z=True
    )

    assert np.allclose(q.as_matrix(), np.eye(3), atol=1e-7)


def test_universal_casts() -> None:
    """Verify we can pivot between any representation."""
    # Start with XYAxes
    xy = XYAxes(xyaxes=np.asarray([0, 1, 0, -1, 0, 0]))  # Rotated 90 deg around Z

    # Cast to Euler
    e = xy.as_euler(seq=EulerSeq.xyz)
    assert isinstance(e, Euler)
    assert np.allclose(e.as_matrix(), xy.as_matrix())

    # Cast to Quat
    q = e.as_quat()
    assert isinstance(q, Quat)
    assert np.allclose(q.as_matrix(), xy.as_matrix())


def test_vector_rotation() -> None:
    """Test the apply() method."""
    q = Euler(euler=np.asarray([0, 0, 90])).as_quat()
    v = [1, 0, 0]

    v_rot = q.apply(np.asarray(v))
    # 90 deg around Z takes X to Y
    assert np.allclose(v_rot, [0, 1, 0], atol=1e-7)
