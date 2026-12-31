# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The ways of giving an orientation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated, ClassVar, Literal, Self, overload

import numpy as np
from pydantic import Field

from mujoco_mojo.mjcf.defaults import DEFAULT_ANGLE, DEFAULT_EULERSEQ
from mujoco_mojo.mjcf.xml_model import XMLModel
from mujoco_mojo.typing import Angle, EulerSeq, Mat3, Vec3, Vec4, Vec6
from mujoco_mojo.utils.log import get_logger

if TYPE_CHECKING:
    from scipy.spatial.transform import Rotation as R

    from .pose import AnyPose, PoseAxisAngle, PoseEuler, PoseQuat, PoseXYAxes, PoseZAxis
    from .position import Pos

logger = get_logger(__name__)

__all__ = [
    "AnyOrientation",
    "AxisAngle",
    "Euler",
    "OrientationType",
    "Quat",
    "XYAxes",
    "ZAxis",
]


class OrientationType(StrEnum):
    """Defines the type field for orientation types (used for discriminated union)."""

    QUAT = "quat"
    """Quaternion type."""

    AXISANGLE = "axisangle"
    """Axis angle type."""

    XYAXES = "xyaxes"
    """XY axes type."""

    ZAXIS = "zaxis"
    """Z axis type."""

    EULER = "euler"
    """Euler angle type."""


class OrientationBase(XMLModel, ABC):
    """Defines the base model for orientations.

    Several model elements have right-handed spatial frames associated with them. These are all the elements defined in the kinematic tree except for joints. A spatial frame is defined by its position and orientation. Specifying 3D positions is straightforward, but specifying 3D orientations can be challenging. This is why MJCF provides several alternative mechanisms. No matter which mechanism the user chooses, the frame orientation is always converted internally to a unit quaternion. Recall that a 3D rotation by angle aa around axis given by the unit vector (x,y,z) corresponds to the quaternion ((cos(a/2),sin(a/2)⋅(x,y,z)). Also recall that every 3D orientation can be uniquely specified by a single 3D rotation by some angle around some axis.

    All MJCF elements that have spatial frames allow the five attributes listed below. The frame orientation is specified using at most one of these attributes. The quat attribute has a default value corresponding to the null rotation, while the others are initialized in the special undefined state. Thus if none of these attributes are specified by the user, the frame is not rotated.
    """

    tag = ""

    # name of the field to convert during XML generation
    _rotation_attr: ClassVar[str] = ""

    @classmethod
    def _xml_variant(cls, attrs: Mapping[str, str]) -> object:
        # each orientation type is named after its XML attribute, and `quat` is the one MuJoCo assumes
        return next(
            (kind for kind in OrientationType if kind in attrs), OrientationType.QUAT
        )

    def as_quat(self) -> Quat:
        # q = [x, y, z, w] from scipy -> [w, x, y, z] for MuJoCo
        q = self.to_rotation().as_quat()
        return Quat(quat=np.array([q[3], q[0], q[1], q[2]]))

    def as_axisangle(self, angle_type: Angle = DEFAULT_ANGLE) -> AxisAngle:
        """Casts any orientation to an AxisAngle object."""
        return AxisAngle.from_matrix(self.as_matrix()).with_angle(angle_type)

    def as_euler(
        self, seq: EulerSeq = DEFAULT_EULERSEQ, angle_type: Angle = DEFAULT_ANGLE
    ) -> Euler:
        """Casts any orientation to an Euler object."""
        return (
            Euler.from_matrix(self.as_matrix())
            .with_eulerseq(seq)
            .with_angle(angle_type)
        )

    def as_xyaxes(self) -> XYAxes:
        """Casts any orientation to an XYAxes object."""
        return XYAxes.from_matrix(self.as_matrix())

    def as_zaxis(self) -> ZAxis:
        """Casts any orientation to a ZAxis object."""
        return ZAxis.from_matrix(self.as_matrix())

    def as_matrix(self) -> np.ndarray:
        """Returns this orientation as a rotation matrix."""
        return self.to_rotation().as_matrix()

    def apply(self, vec: Vec3) -> np.ndarray:
        """Rotates a vector by this orientation."""
        return self.to_rotation().apply(np.asarray(vec, dtype=float))

    def __mul__(self, other: OrientationBase, /) -> Quat:
        """Composes two rotations: self * other and returns a Quat."""
        if not isinstance(other, OrientationBase):
            msg = f"Invalid type {type(other)} for multiplication with orientation"
            logger.error(msg)
            raise TypeError(msg)

        res_mat = self.as_matrix() @ other.as_matrix()
        return Quat.from_matrix(res_mat)

    def inv(self) -> OrientationBase:
        """Returns the inverse orientation.

        This is an orientation of the same kind for the orientation classes. It is typed as `OrientationBase` rather than `Self` because the pose classes also inherit from `PoseBase`, whose `inv` returns the inverse pose as a `PoseQuat` whatever orientation the pose is written in.
        """
        return type(self).from_matrix(self.as_matrix().T)

    def angle_between(
        self, other: OrientationBase, angle: Angle = Angle.DEGREE
    ) -> float:
        """The absolute shortest angular distance."""
        # Geodesic distance: ||log(R1^T @ R2)||
        diff = self.inv() * other
        as_rad = float(np.linalg.norm(diff.to_rotation().as_rotvec()))
        as_rad = max(0.0, as_rad)
        return as_rad if angle == Angle.RADIAN else float(np.degrees(as_rad))

    @overload
    @classmethod
    def look_at(
        cls,
        target: Vec3,
        eye: Vec3 = ...,
        *,
        roll: float = 0.0,
        angle: Angle = DEFAULT_ANGLE,
        negative_z: bool = True,
    ) -> Self: ...

    @classmethod
    @overload
    def look_at(
        cls,
        target: Vec3,
        eye: Vec3 = ...,
        *,
        up: Vec3,
        negative_z: bool = True,
    ) -> Self: ...

    @classmethod
    def look_at(
        cls,
        target: Vec3,
        eye: Vec3 = np.array([0, 0, 0]),
        *,
        roll: float = 0.0,
        angle: Angle = DEFAULT_ANGLE,
        up: Vec3 | None = None,
        negative_z: bool = True,
    ) -> Self:
        """Creates an orientation that points the Z-axis toward/away from a target.

        The secondary (X/Y) axes are controlled either by `roll`, a rotation about the forward axis where `roll=0` places the local X axis as close to world +Z as possible, or by an explicit `up` vector for the rare case where an exact secondary direction is required. Passing `up` overrides `roll`.

        Args:
            target (Vec3): Where the vector should point to.
            eye (Vec3, optional): From where the vector should point. Defaults to np.array([0, 0, 0]).
            roll (float, optional): Rotation about the forward axis, in the units specified by `angle`. Ignored if `up` is given. Defaults to 0.0.
            angle (Angle, optional): Whether `roll` is in degrees or radians. Defaults to DEFAULT_ANGLE.
            up (Vec3, optional): Explicit secondary axis direction, overriding `roll`. Defaults to None.
            negative_z (bool, optional): Whether the z axis should point its plus or minus axis at the target (Cameras and Lights use minus, Geom uses plus). Defaults to True.

        Returns:
            Self: New instance of Orientation.

        Raises:
            ValueError: If `target` and `eye` are the same position.

        """
        target = np.asarray(target, dtype=float)
        eye = np.asarray(eye, dtype=float)

        forward = target - eye
        norm = np.linalg.norm(forward)
        if norm == 0:
            msg = "Target and Eye cannot be at the same position."
            logger.error(msg)
            raise ValueError(msg)

        forward = forward / norm

        if negative_z:
            forward = -forward

        if up is not None:
            x_axis, y_axis = cls._look_at_axes_from_up(
                forward, np.asarray(up, dtype=float)
            )
        else:
            x_axis, y_axis = cls._look_at_axes_from_roll(forward, roll, angle)

        mat = np.column_stack((x_axis, y_axis, forward))
        return cls.from_matrix(mat)

    @staticmethod
    def _look_at_axes_from_up(
        forward: np.ndarray, up: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Computes the (X, Y) axes for look_at from an explicit up vector."""
        right = np.cross(up, forward)
        right_norm = np.linalg.norm(right)

        # handle case where 'up' is colinear with 'forward'
        if right_norm < 1e-10:
            # shift 'up' to an arbitrary axis to break colinearity
            alt_up = (
                np.array([0.0, 1.0, 0.0])
                if abs(forward[2]) > 0.9
                else np.array([0.0, 0.0, 1.0])
            )
            right = np.cross(alt_up, forward)
            right_norm = np.linalg.norm(right)

        right /= right_norm
        return right, np.cross(forward, right)

    @staticmethod
    def _look_at_axes_from_roll(
        forward: np.ndarray, roll: float, angle: Angle
    ) -> tuple[np.ndarray, np.ndarray]:
        """Computes the (X, Y) axes for look_at by rotating a canonical reference frame about the forward axis. At roll=0, X is as close to world +Z as possible."""
        world_z = np.array([0.0, 0.0, 1.0])
        x_ref = world_z - np.dot(world_z, forward) * forward
        x_ref_norm = np.linalg.norm(x_ref)

        # handle case where 'forward' is colinear with world +Z
        if x_ref_norm < 1e-10:
            world_x = np.array([1.0, 0.0, 0.0])
            x_ref = world_x - np.dot(world_x, forward) * forward
            x_ref_norm = np.linalg.norm(x_ref)

        x_ref /= x_ref_norm
        y_ref = np.cross(forward, x_ref)

        roll_rad = np.radians(roll) if angle == Angle.DEGREE else roll
        x_axis = np.cos(roll_rad) * x_ref + np.sin(roll_rad) * y_ref
        return x_axis, np.cross(forward, x_axis)

    @classmethod
    def from_rotation(cls, rot: R) -> Self:
        return cls.from_matrix(rot.as_matrix())

    @abstractmethod
    def to_rotation(self) -> R:
        """Returns the orientation as a `scipy.spatial.transform` `Rotation` object."""
        pass

    @abstractmethod
    def get_xml_value(
        self, target_degrees: Angle, target_eulerseq: EulerSeq
    ) -> np.ndarray:
        """Must return the value (converted to target units) for XML output."""
        pass

    @abstractmethod
    def as_pose(self, pos: Vec3 | Pos) -> AnyPose:
        """Returns the orientation with its equal Pose type."""
        pass

    @classmethod
    @abstractmethod
    def from_matrix(cls, matrix: Mat3) -> Self:
        """Reconstructs the orientation object from a 3x3 matrix."""
        pass


class Quat(OrientationBase):
    """If the quaternion is known, this is the preferred was to specify the frame orientation because it does not involve conversions. Instead it is normalized to unit length and copied into mjModel during compilation. When a model is saved as MJCF, all frame orientations are expressed as quaternions using this attribute."""

    type: Literal[OrientationType.QUAT] = OrientationType.QUAT
    """Which kind of orientation this is."""

    attributes = ("quat",)
    _rotation_attr = "quat"

    quat: Vec4 = np.array((1, 0, 0, 0))
    """Orientation of the frame. See Frame orientations. Defined as (w, x, y, z) quaternion order (the same as MuJoCo convention)."""

    def __eq__(self, other: object) -> bool:
        """Whether both have the same quaternion."""
        if not isinstance(other, Quat):
            return NotImplemented
        return np.array_equal(self.quat, other.quat)

    @classmethod
    def from_matrix(cls, matrix: Mat3) -> Self:
        """Reconstructs the Quat object from a 3x3 matrix."""
        from scipy.spatial.transform import Rotation as R

        rot = R.from_matrix(matrix)
        q = rot.as_quat()

        return cls(quat=np.array([q[3], q[0], q[1], q[2]]))

    def to_rotation(self) -> R:
        """The orientation as a SciPy `Rotation`."""
        # determine the subtype to make a scipy Rotation object
        from scipy.spatial.transform import Rotation as R

        quat = self.quat
        x, y, z, w = quat[1], quat[2], quat[3], quat[0]
        return R.from_quat([x, y, z, w])

    def get_xml_value(
        self, target_degrees: Angle, target_eulerseq: EulerSeq
    ) -> np.ndarray:
        """The values written to the XML."""
        # Quaternions don't care about degrees or eulerseq
        if not isinstance(self.quat, np.ndarray):
            raise TypeError("quat is not an array")
        return self.quat

    def as_pose(self, pos: Vec3 | Pos) -> PoseQuat:
        """A pose at a position with this orientation."""
        from mujoco_mojo.mjcf.pose import PoseQuat

        return PoseQuat(pos=np.asarray(pos, dtype=float), **self.model_dump())


class AxisAngle(OrientationBase):
    """These are the quantities (x,y,z,a) mentioned above. The last number is the angle of rotation, in degrees or radians as specified by the angle attribute of compiler. The first three numbers determine a 3D vector which is the rotation axis. This vector is normalized to unit length during compilation, so the user can specify a vector of any non-zero length. Keep in mind that the rotation is right-handed; if the direction of the vector (x,y,z) is reversed this will result in the opposite rotation. Changing the sign of aa can also be used to specify the opposite rotation."""

    type: Literal[OrientationType.AXISANGLE] = OrientationType.AXISANGLE
    """Which kind of orientation this is."""
    attributes = ("axisangle",)
    non_xml_fields = (
        "angle",
    )  # degrees-vs-radians is passed to to_xml as compiler_degrees instead
    """The fields that are not written to the XML."""
    _rotation_attr = "axisangle"

    axisangle: Vec4 = np.array((1, 0, 0, 0))
    """Orientation of the frame. See Frame orientations."""

    angle: Angle = DEFAULT_ANGLE
    """Whether or not the values expressed here are in degrees or not. This should match the setting for your MuJoCo compiler setting."""

    @property
    def is_degrees(self) -> bool:
        """Whether the angle is in degrees."""
        return self.angle == Angle.DEGREE

    def __eq__(self, other: object) -> bool:
        """Whether both have the same axis and angle."""
        if not isinstance(other, AxisAngle):
            return NotImplemented
        return np.array_equal(self.axisangle, other.axisangle)

    def to_rotation(self) -> R:
        """The orientation as a SciPy `Rotation`."""
        from scipy.spatial.transform import Rotation as R

        axisangle = self.axisangle
        axis = axisangle[:3]
        angle = axisangle[3]
        if not isinstance(axis, np.ndarray):
            raise TypeError("axisangle is not an array")

        if self.is_degrees:
            angle = np.radians(angle)

        # Normalize the axis vector
        norm = np.linalg.norm(axis)
        if norm == 0:
            msg = "Axis vector cannot be zero for AxisAngle orientation."
            logger.error(msg)
            raise ValueError(msg)
        axis = axis / norm

        # Rotation vector = axis * angle (angle should be in radians)
        # If angle is in degrees, convert: np.radians(angle)
        rotvec = axis * angle
        return R.from_rotvec(rotvec)

    def get_xml_value(
        self, target_degrees: Angle, target_eulerseq: EulerSeq
    ) -> np.ndarray:
        """The values written to the XML, in the compiler's angle unit."""
        val = np.array(self.axisangle, dtype=float)
        if self.angle != target_degrees:
            # re-calculate only the 4th element (the angle)
            val[3] = (
                np.degrees(val[3])
                if target_degrees == Angle.DEGREE
                else np.radians(val[3])
            )
        return val

    def with_angle(self, angle: Angle) -> Self:
        """Expresses the AxisAngle in either radians or degrees."""
        if angle == self.angle:
            return self

        if not isinstance(self.axisangle, np.ndarray):
            raise TypeError("axisangle is not an array")
        # a float copy: the original must not change, and an integer array would cut the result
        new_axisangle = self.axisangle.astype(float)
        new_axisangle[3] = (
            np.degrees(new_axisangle[3])
            if angle == Angle.DEGREE
            else np.radians(new_axisangle[3])
        )

        return self.model_copy(update={"axisangle": new_axisangle, "angle": angle})

    def with_axis(self, axis: Vec3) -> Self:
        """Returns a new AxisAngle with a new axis but the same angle."""
        axis = np.asarray(axis, dtype=float)
        axis = axis / np.linalg.norm(axis)
        new_val = np.array([*axis, self.axisangle[3]])
        return self.model_copy(update={"axisangle": new_val})

    def with_angle_val(self, angle: float) -> Self:
        """Returns a new AxisAngle with a new angle value but the same axis."""
        new_val = np.array([*self.axisangle[:3], angle])
        return self.model_copy(update={"axisangle": new_val})

    def as_pose(self, pos: Vec3 | Pos) -> PoseAxisAngle:
        """A pose at a position with this orientation."""
        from mujoco_mojo.mjcf.pose import PoseAxisAngle

        return PoseAxisAngle(pos=np.asarray(pos, dtype=float), **self.model_dump())

    @classmethod
    def from_matrix(cls, matrix: Mat3) -> Self:
        """Reconstructs the AxisAngle from a 3x3 matrix."""
        from scipy.spatial.transform import Rotation as R

        rot = R.from_matrix(matrix)
        rotvec = rot.as_rotvec()
        angle_rad = np.linalg.norm(rotvec)

        # handle zero-rotation case
        if angle_rad < 1e-10:
            return cls(axisangle=np.array([1.0, 0.0, 0.0, 0.0]), angle=DEFAULT_ANGLE)

        axis = rotvec / angle_rad
        # convert to degrees if the class default is Angle.DEGREE
        is_deg = DEFAULT_ANGLE == Angle.DEGREE
        angle_val = np.degrees(angle_rad) if is_deg else angle_rad

        return cls(axisangle=np.array([*axis, angle_val]), angle=DEFAULT_ANGLE)


def _scipy_seq(seq: EulerSeq) -> EulerSeq:
    """The member whose value SciPy reads as MuJoCo reads `seq`."""
    # SciPy reads case the other way round from MuJoCo: uppercase is intrinsic there
    return EulerSeq(seq.value.swapcase())


class Euler(OrientationBase):
    """Rotation angles around three coordinate axes. The sequence of axes around which these rotations are applied is determined by the eulerseq attribute of compiler and is the same for the entire model."""

    type: Literal[OrientationType.EULER] = OrientationType.EULER
    """Which kind of orientation this is."""
    attributes = ("euler",)
    non_xml_fields = (
        "eulerseq",
        "angle",
    )  # passed to to_xml as compiler_eulerseq/compiler_degrees instead
    """The fields that are not written to the XML."""
    _rotation_attr = "euler"

    euler: Vec3 = np.array((0, 0, 0))
    """Orientation of the frame. See Frame orientations. The sequence of axes around which these rotations are applied is determined by the eulerseq attribute of compiler and is the same for the entire model."""

    eulerseq: EulerSeq = DEFAULT_EULERSEQ
    """Euler seqence this orientation object uses."""

    angle: Angle = DEFAULT_ANGLE
    """Whether or not the values expressed here are in degrees or not. This should match the setting for your MuJoCo compiler setting."""

    @property
    def is_degrees(self) -> bool:
        """Whether the angles are in degrees."""
        return self.angle == Angle.DEGREE

    def __eq__(self, other: object) -> bool:
        """Whether both have the same angles."""
        if not isinstance(other, Euler):
            return NotImplemented
        return np.array_equal(self.euler, other.euler)

    def to_rotation(self) -> R:
        """The orientation as a SciPy `Rotation`."""
        from scipy.spatial.transform import Rotation as R

        return R.from_euler(
            _scipy_seq(self.eulerseq).value, self.euler, degrees=self.is_degrees
        )

    def get_xml_value(
        self, target_degrees: Angle, target_eulerseq: EulerSeq
    ) -> np.ndarray:
        """The values written to the XML, in the compiler's angle unit and sequence."""
        # if everything is already a match return early
        if self.angle == target_degrees and self.eulerseq == target_eulerseq:
            if not isinstance(self.euler, np.ndarray):
                raise TypeError("euler is not an array")
            return self.euler

        # convert
        return self.to_rotation().as_euler(
            _scipy_seq(target_eulerseq).value, degrees=target_degrees == Angle.DEGREE
        )

    def as_pose(self, pos: Vec3 | Pos) -> PoseEuler:
        """A pose at a position with this orientation."""
        from mujoco_mojo.mjcf.pose import PoseEuler

        return PoseEuler(pos=np.asarray(pos, dtype=float), **self.model_dump())

    def with_eulerseq(self, seq: EulerSeq) -> Self:
        """Returns a new instance with a different Euler sequence, maintaining the same physical rotation."""
        if seq == self.eulerseq:
            return self

        rot = self.to_rotation()
        new_euler = rot.as_euler(_scipy_seq(seq).value, degrees=self.is_degrees)
        return self.model_copy(update={"euler": new_euler, "eulerseq": seq})

    def with_angle(self, angle: Angle) -> Self:
        """Expresses the AxisAngle in either radians or degrees."""
        if angle == self.angle:
            return self

        new_euler = (
            np.degrees(self.euler) if angle == Angle.DEGREE else np.radians(self.euler)
        )

        return self.model_copy(update={"euler": new_euler, "angle": angle})

    @classmethod
    def from_matrix(cls, matrix: Mat3) -> Self:
        """Reconstructs Euler angles from a 3x3 matrix."""
        from scipy.spatial.transform import Rotation as R

        rot = R.from_matrix(matrix)
        is_deg = DEFAULT_ANGLE == Angle.DEGREE

        # as_euler returns a NumPy array of 3 angles
        angles = rot.as_euler(_scipy_seq(DEFAULT_EULERSEQ).value, degrees=is_deg)

        return cls(euler=angles, eulerseq=DEFAULT_EULERSEQ, angle=DEFAULT_ANGLE)


class XYAxes(OrientationBase):
    """The first 3 numbers are the X axis of the frame. The next 3 numbers are the Y axis of the frame, which is automatically made orthogonal to the X axis. The Z axis is then defined as the cross-product of the X and Y axes."""

    type: Literal[OrientationType.XYAXES] = OrientationType.XYAXES
    """Which kind of orientation this is."""
    attributes = ("xyaxes",)
    _rotation_attr = "xyaxes"

    xyaxes: Vec6 = np.array((1, 0, 0, 0, 1, 0))
    """Orientation of the frame. See Frame orientations."""

    def __eq__(self, other: object) -> bool:
        """Whether both have the same axes."""
        if not isinstance(other, XYAxes):
            return NotImplemented
        return np.array_equal(self.xyaxes, other.xyaxes)

    def to_rotation(self) -> R:
        """The orientation as a SciPy `Rotation`."""
        from scipy.spatial.transform import Rotation as R

        vecs = self.xyaxes
        if not isinstance(vecs, np.ndarray):
            raise TypeError("xyaxes is not an array")
        x = vecs[:3]
        y = vecs[3:]

        # Orthonormalize Y w.r.t X
        x = x / np.linalg.norm(x)
        y = y - np.dot(y, x) * x
        y = y / np.linalg.norm(y)

        z = np.cross(x, y)

        # Build rotation matrix with columns as axes
        rotmat = np.column_stack((x, y, z)).astype(float)
        return R.from_matrix(rotmat)

    def get_xml_value(
        self, target_degrees: Angle, target_eulerseq: EulerSeq | str
    ) -> np.ndarray:
        """The values written to the XML."""
        # XYAxes don't care about degrees or eulerseq
        if not isinstance(self.xyaxes, np.ndarray):
            raise TypeError("xyaxes is not an array")
        return self.xyaxes

    def as_pose(self, pos: Vec3 | Pos) -> PoseXYAxes:
        """A pose at a position with this orientation."""
        from mujoco_mojo.mjcf.pose import PoseXYAxes

        return PoseXYAxes(pos=np.asarray(pos, dtype=float), **self.model_dump())

    @classmethod
    def from_matrix(cls, matrix: np.ndarray) -> Self:
        """Extracts X and Y axes directly from the matrix columns."""
        x_axis = matrix[:, 0]
        y_axis = matrix[:, 1]
        return cls(xyaxes=np.concatenate([x_axis, y_axis]))


class ZAxis(OrientationBase):
    """The Z axis of the frame. The compiler finds the minimal rotation that maps the vector (0,0,1) into the vector specified here. This determines the X and Y axes of the frame implicitly. This is useful for geoms with rotational symmetry around the Z axis, as well as lights - which are oriented along the Z axis of their frame."""

    type: Literal[OrientationType.ZAXIS] = OrientationType.ZAXIS
    """Which kind of orientation this is."""
    attributes = ("zaxis",)
    _rotation_attr = "zaxis"

    zaxis: Vec3 = np.array((0, 0, 1))
    """Orientation of the frame. See Frame orientations."""

    def __eq__(self, other: object) -> bool:
        """Whether both have the same axis."""
        if not isinstance(other, ZAxis):
            return NotImplemented
        return np.array_equal(self.zaxis, other.zaxis)

    def to_rotation(self) -> R:
        """The orientation as a SciPy `Rotation`."""
        from scipy.spatial.transform import Rotation as R

        z = self.zaxis
        if not isinstance(z, np.ndarray):
            raise TypeError("zaxis is not an array")
        z = z / np.linalg.norm(z)

        # Choose arbitrary x-axis that's not colinear with z
        if np.allclose(z, [0, 0, 1]):
            # Already aligned, identity rotation
            return R.identity()
        # pick temp x along world x-axis
        tmp = np.array([1.0, 0.0, 0.0])
        x = np.cross(tmp, z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)

        rotmat = np.column_stack((x, y, z))
        return R.from_matrix(rotmat)

    def get_xml_value(
        self, target_degrees: Angle, target_eulerseq: EulerSeq | str
    ) -> np.ndarray:
        """The values written to the XML."""
        # ZAxis don't care about degrees or eulerseq
        if not isinstance(self.zaxis, np.ndarray):
            raise TypeError("zaxis is not an array")
        return self.zaxis

    def as_pose(self, pos: Vec3 | Pos) -> PoseZAxis:
        """A pose at a position with this orientation."""
        from mujoco_mojo.mjcf.pose import PoseZAxis

        return PoseZAxis(pos=np.asarray(pos, dtype=float), **self.model_dump())

    @classmethod
    def from_matrix(cls, matrix: np.ndarray) -> Self:
        """Extracts the Z axis from the third column of the matrix."""
        z_axis = matrix[:, 2]
        return cls(zaxis=z_axis)


AnyOrientation = Annotated[
    Quat | AxisAngle | Euler | XYAxes | ZAxis,
    Field(discriminator="type"),
]
"""Discriminated union for type hinting the various types of Orientations."""
