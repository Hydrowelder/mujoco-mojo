# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from mujoco_mojo.mjcf.mujoco_attr.body_attr import Inertial
from mujoco_mojo.mjcf.orientation import Euler, Quat
from mujoco_mojo.mjcf.position import Pos
from mujoco_mojo.mojo_model import MojoModel
from mujoco_mojo.stochas import (
    DistName,
    NormalDistribution,
    UniformDistribution,
)
from mujoco_mojo.typing import Angle


@pytest.fixture
def mojo_model() -> MojoModel:
    """Provides a basic MojoModel for sampling tests."""
    return MojoModel().with_seed(42).with_trial_num(1)


@pytest.fixture
def simple_box_inertial() -> Inertial:
    """A standard 1kg, 1x1x1 box at origin."""
    return Inertial(
        mass=1.0,
        pos=Pos(pos=np.asarray([0, 0, 0])),
        diaginertia=np.asarray([1 / 6, 1 / 6, 1 / 6]),
    )


def test_inertia_matrix_calculation(simple_box_inertial: Inertial) -> None:
    """Verify diagonal and full inertia matrix reconstruction."""
    expected = np.diag([1 / 6, 1 / 6, 1 / 6])
    assert np.allclose(simple_box_inertial.inertia_matrix, expected)


def test_parallel_axis_addition(simple_box_inertial: Inertial) -> None:
    """Test adding two identical cubes offset from each other."""
    # Move a second identical cube to [1, 0, 0]
    other = Inertial(
        mass=1.0,
        pos=Pos(pos=np.asarray([1, 0, 0])),
        diaginertia=np.asarray([1 / 6, 1 / 6, 1 / 6]),
    )

    combined = simple_box_inertial + other

    # Combined mass should be 2.0
    assert combined.mass == 2.0
    # Combined CoM should be at [0.5, 0, 0]
    assert np.allclose(combined.pos.pos, [0.5, 0, 0])
    # Verify the I_xx remains the same (axis of rotation passes through both CoMs)
    # Note: Principal axes might rotate, so we check the resulting matrix diagonals
    assert combined.i_xx == pytest.approx(1 / 3)  # (1/6 + 1/6)


def test_inertial_subtraction(simple_box_inertial: Inertial) -> None:
    """Test 'carving out' matter."""
    small_mass = Inertial(
        mass=0.5,
        pos=Pos(pos=np.asarray([0, 0, 0])),
        diaginertia=np.asarray([1 / 12, 1 / 12, 1 / 12]),
    )

    result = simple_box_inertial - small_mass

    assert result.mass == 0.5
    assert result.i_xx == pytest.approx(1 / 6 - 1 / 12)


def test_subtraction_physics_failure(simple_box_inertial: Inertial) -> None:
    """Ensure subtracting a 'larger' inertia than exists raises ValueError."""
    # Impossible: Subtracting more inertia than the base has
    massive_tool = Inertial(
        mass=0.1,
        pos=Pos(pos=np.asarray([0, 0, 0])),
        diaginertia=np.asarray([10, 10, 10]),
    )

    with pytest.raises(ValueError, match="Resulting inertia matrix is non-physical"):
        _ = simple_box_inertial - massive_tool


def test_from_random_vector_draw(mojo_model: MojoModel) -> None:
    """Test sampling mass and position as single distributions."""
    m_dist = NormalDistribution(name=DistName("rand_mass"), mu=1.0, sigma=0.1)
    p1_dist = UniformDistribution(name=DistName("rand_pos_x"), low=-1, high=1)
    p2_dist = UniformDistribution(name=DistName("rand_pos_y"), low=-1, high=1)
    p3_dist = UniformDistribution(name=DistName("rand_pos_z"), low=-1, high=1)

    # We provide a valid diaginertia so physics check passes
    item = Inertial.from_random(
        mojo_model=mojo_model,
        mass=m_dist,
        pos=(p1_dist, p2_dist, p3_dist),
        diaginertia=np.asarray([0.1, 0.1, 0.1]),
    )

    assert item.mass > 0
    assert "rand_mass" in mojo_model.named
    assert "rand_pos_x" in mojo_model.named
    assert "rand_pos_y" in mojo_model.named
    assert "rand_pos_z" in mojo_model.named


def test_from_random_component_draw(mojo_model: MojoModel) -> None:
    """Test sampling individual X, Y, Z components of the position."""
    x_dist = UniformDistribution(name=DistName("pos_x"), low=5, high=6)

    # Mix distribution with static floats
    item = Inertial.from_random(
        mojo_model=mojo_model,
        mass=1.0,
        pos=(x_dist, 0.0, 0.0),
        diaginertia=np.asarray([0.1, 0.1, 0.1]),
    )

    assert isinstance(item.orientation, Quat)
    pos_array = np.asarray(item.pos.pos)
    assert 5 <= pos_array[0] <= 6
    assert pos_array[1] == 0.0
    assert "pos_x" in mojo_model.named


def test_from_random_max_retries(mojo_model: MojoModel) -> None:
    """Verify the retry logic when a distribution is physically impossible."""
    # Force a failure: Mass is positive, but diaginertia is zero/negative
    # (Uniform low=0 effectively creates invalid non-positive-definite matrices)
    bad_dist_x = UniformDistribution(name=DistName("bad_inertia_x"), low=-1.0, high=0.0)
    bad_dist_y = UniformDistribution(name=DistName("bad_inertia_y"), low=-1.0, high=0.0)
    bad_dist_z = UniformDistribution(name=DistName("bad_inertia_z"), low=-1.0, high=0.0)

    with pytest.raises(RuntimeError, match="Failed to generate valid Inertial"):
        Inertial.from_random(
            mojo_model=mojo_model,
            mass=1.0,
            pos=np.asarray([0, 0, 0]),
            diaginertia=(bad_dist_x, bad_dist_y, bad_dist_z),
            max_retries=3,
        )


def test_from_random_duplicate_distribution_name_raises(mojo_model: MojoModel) -> None:
    """Verify that reusing the same distribution name for multiple components raises an error."""
    dup_a = UniformDistribution(name=DistName("dup_inertia"), low=0.1, high=0.2)
    dup_b = UniformDistribution(name=DistName("dup_inertia"), low=0.1, high=0.2)

    with pytest.raises(KeyError, match="already been registered"):
        Inertial.from_random(
            mojo_model=mojo_model,
            mass=1.0,
            pos=np.asarray([0, 0, 0]),
            diaginertia=(dup_a, dup_b, 0.1),
        )


def test_fullinertia_orientation_conflict() -> None:
    """Verify that providing both fullinertia and orientation raises a ValueError."""
    with pytest.raises(
        ValueError, match=r"orientation cannot be provided when using 'fullinertia"
    ):
        Inertial(
            mass=1.0,
            pos=Pos(pos=np.array([0, 0, 0])),
            fullinertia=np.array([1, 1, 1, 0, 0, 0]),
            orientation=Quat(),
        )


def test_missing_inertia_definition() -> None:
    """Ensure at least one inertia type is provided."""
    with pytest.raises(
        ValueError, match="Either diaginertia or fullinertia must be specified"
    ):
        Inertial(mass=1.0, pos=Pos(pos=np.array([0, 0, 0])))


def test_fullinertia_matrix_reconstruction() -> None:
    """Verify the Vec6 symmetry mapping into a 3x3 matrix."""
    # M11=2, M22=2, M33=2, M12=0.1, M13=0.2, M23=0.3
    f_vec = np.array([2, 2, 2, 0.1, 0.2, 0.3])
    item = Inertial(mass=1.0, pos=Pos(pos=np.array([0, 0, 0])), fullinertia=f_vec)

    expected = np.array([[2, 0.1, 0.2], [0.1, 2, 0.3], [0.2, 0.3, 2]])
    assert np.allclose(item.inertia_matrix, expected)


def test_rotated_principal_axes_shift() -> None:
    """Test get_body_frame_inertia with a 90-degree rotation."""
    # Principal axes: I_xx=0.1, I_yy=0.5, I_zz=0.5
    # Rotate 90 deg about Z so local X becomes body Y
    q = Euler(euler=np.array([0, 0, 90]), angle=Angle.DEGREE)
    item = Inertial(
        mass=1.0,
        pos=Pos(pos=np.array([0, 0, 0])),
        orientation=q,
        diaginertia=np.array([0.1, 0.5, 0.5]),
    )

    I_body = item.get_body_frame_inertia()
    # After 90 deg Z rotation, I_xx should now be 0.5 and I_yy should be 0.1
    assert I_body[0, 0] == pytest.approx(0.5)
    assert I_body[1, 1] == pytest.approx(0.1)


def test_from_random_with_euler_tuple(mojo_model: MojoModel) -> None:
    """Test sampling an Euler orientation via the tuple factory."""
    # Target Euler class, list of distributions, and sequence
    roll_dist = UniformDistribution(name=DistName("roll"), low=0, high=10)

    item = Inertial.from_random(
        mojo_model=mojo_model,
        mass=1.0,
        pos=np.array([0, 0, 0]),
        diaginertia=np.array([0.1, 0.1, 0.1]),
        orientation=(Euler, [roll_dist, 0.0, 0.0], None),
    )

    assert isinstance(item.orientation, Euler)
    assert "roll" in mojo_model.named
    assert item.orientation.euler[0] > 0


def test_non_positive_definite_failure() -> None:
    """Ensure non-physical inertia (negative eigenvalues) raises ValueError.

    To hit the model_validator (eigenvalue check), we use fullinertia
    with positive diagonals but a large off-diagonal that makes the
    matrix non-positive-definite.
    """
    # Matrix: [[1, 2, 0], [2, 1, 0], [0, 0, 1]]
    # Diagonals are positive (1, 1, 1), but eigenvalues are (-1, 3, 1)
    bad_full = np.array([1.0, 1.0, 1.0, 2.0, 0.0, 0.0])

    with pytest.raises(ValueError, match="Inertia matrix must be positive definite"):
        Inertial(
            mass=1.0,
            pos=Pos(pos=np.array([0, 0, 0])),
            fullinertia=bad_full,
        )


def test_triangle_inequality_failure_diaginertia() -> None:
    """Ensure a positive-definite diaginertia that violates the triangle inequality raises ValueError."""
    # Eigenvalues are (1, 1, 3); positive definite, but 1 + 1 < 3.
    with pytest.raises(
        ValueError, match="Inertia tensor violates the triangle inequality"
    ):
        Inertial(
            mass=1.0,
            pos=Pos(pos=np.array([0, 0, 0])),
            diaginertia=np.array([1.0, 1.0, 3.0]),
        )


def test_triangle_inequality_failure_fullinertia() -> None:
    """Ensure a positive-definite fullinertia that violates the triangle inequality raises ValueError."""
    # Same eigenvalues as the diaginertia case (1, 1, 3), specified via a diagonal fullinertia.
    bad_full = np.array([1.0, 1.0, 3.0, 0.0, 0.0, 0.0])

    with pytest.raises(
        ValueError, match="Inertia tensor violates the triangle inequality"
    ):
        Inertial(
            mass=1.0,
            pos=Pos(pos=np.array([0, 0, 0])),
            fullinertia=bad_full,
        )
