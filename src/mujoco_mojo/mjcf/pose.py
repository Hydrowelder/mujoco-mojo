# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""Poses, a position together with an orientation."""

from __future__ import annotations

from abc import ABC
from collections.abc import Mapping
from typing import Annotated, Any, Self, overload

import numpy as np
from pydantic import Field

from mujoco_mojo.mjcf.defaults import DEFAULT_ANGLE, DEFAULT_EULERSEQ
from mujoco_mojo.mjcf.orientation import (
    AxisAngle,
    Euler,
    OrientationBase,
    Quat,
    XYAxes,
    ZAxis,
)
from mujoco_mojo.mjcf.position import Pos
from mujoco_mojo.typing import Angle, EulerSeq, Vec3
from mujoco_mojo.utils.column import Column, pose_column_names, pose_missing_error

__all__ = [
    "AnyPose",
    "PoseAxisAngle",
    "PoseEuler",
    "PoseQuat",
    "PoseXYAxes",
    "PoseZAxis",
]


class PoseBase(Pos, OrientationBase, ABC):
    """Base class for objects representing a full 3D coordinate frame.

    Inherits math logic from Pos and rotation logic from OrientationBase.
    """

    tag = ""
    attributes = (*Pos.attributes, *OrientationBase.attributes)

    def inv(self) -> PoseQuat:
        """Returns the inverse Pose."""
        r_inv = self.as_matrix().T
        p_inv = -(r_inv @ self.pos)
        return Quat.from_matrix(r_inv).as_pose(pos=p_inv)

    def apply(self, vec: Vec3) -> Vec3:
        """Transforms a point from local coordinates to parent coordinates."""
        # v' = R*v + p
        return self.as_matrix() @ np.asarray(vec, dtype=float) + self.pos

    def __mul__(self, other: Any, /) -> Any:
        # point transform
        if isinstance(other, (np.ndarray, list, tuple)) and len(other) == 3:
            return self.apply(np.asarray(other, dtype=float))

        # pose composition
        if isinstance(other, PoseBase):
            return self.compose(other)

        return NotImplemented

    def compose(self, other: PoseBase) -> PoseQuat:
        """Returns the pose that applies `other` first and then this one, which is what `self * other` gives for two poses."""
        new_r = self.as_matrix() @ other.as_matrix()
        new_p = self.as_matrix() @ other.pos + self.pos
        return Quat.from_matrix(new_r).as_pose(pos=new_p)

    def expressed_in(self, target: PoseBase) -> PoseQuat:
        """Returns this pose expressed relative to a target frame."""
        return target.inv().compose(self)

    @property
    def as_pos(self) -> Pos:
        return Pos(self.pos)

    def with_orientation(self, orientation: OrientationBase) -> AnyPose:
        """Returns a copy of this pose with a new orientation, keeping the same position."""
        return orientation.as_pose(pos=self.pos)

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
        """Creates a full Pose that points the Z-axis toward/away from a target.

        The secondary (X/Y) axes are controlled either by `roll`, a rotation about the forward axis where `roll=0` places the local X axis as close to world +Z as possible, or by an explicit `up` vector for the rare case where an exact secondary direction is required. Passing `up` overrides `roll`.

        Args:
            target (Vec3): Where the vector should point to.
            eye (Vec3, optional): From where the vector should point. Defaults to np.array([0, 0, 0]).
            roll (float, optional): Rotation about the forward axis, in the units specified by `angle`. Ignored if `up` is given. Defaults to 0.0.
            angle (Angle, optional): Whether `roll` is in degrees or radians. Defaults to DEFAULT_ANGLE.
            up (Vec3, optional): Explicit secondary axis direction, overriding `roll`. Defaults to None.
            negative_z (bool, optional): Whether the z axis should point its plus or minus axis at the target (Cameras and Lights use minus, Geom uses plus). Defaults to True.

        Returns:
            Self: New instance of Pose.

        """
        if up is not None:
            ori = Quat.look_at(target=target, eye=eye, up=up, negative_z=negative_z)
        else:
            ori = Quat.look_at(
                target=target, eye=eye, roll=roll, angle=angle, negative_z=negative_z
            )
        return cls.from_matrix(ori.as_matrix()).model_copy(update={"pos": eye})

    def as_pose_quat(self) -> PoseQuat:
        """Converts this pose to a PoseQuat representation."""
        # as_quat() returns a Quat; as_pose(pos) turns it back into a Pose
        return self.as_quat().as_pose(pos=self.pos)

    def as_pose_euler(
        self, seq: EulerSeq = DEFAULT_EULERSEQ, angle: Angle = DEFAULT_ANGLE
    ) -> PoseEuler:
        """Converts this pose to a PoseEuler representation."""
        return self.as_euler(seq=seq, angle_type=angle).as_pose(pos=self.pos)

    def as_pose_axisangle(self, angle: Angle = DEFAULT_ANGLE) -> PoseAxisAngle:
        """Converts this pose to a PoseAxisAngle representation."""
        return self.as_axisangle(angle_type=angle).as_pose(pos=self.pos)

    def as_pose_xyaxes(self) -> PoseXYAxes:
        """Converts this pose to a PoseXYAxes representation."""
        return self.as_xyaxes().as_pose(pos=self.pos)

    def as_pose_zaxis(self) -> PoseZAxis:
        """Converts this pose to a PoseZAxis representation."""
        return self.as_zaxis().as_pose(pos=self.pos)


class PoseQuat(PoseBase, Quat):
    """A full pose defined by a position and a quaternion."""

    attributes = (*PoseBase.attributes, *Quat.attributes)

    @classmethod
    def from_row(
        cls,
        row: Mapping[str, Any],
        source: Column | str,
        *,
        pos_channel: str = "xpos",
        quat_channel: str = "quat",
    ) -> Self:
        """Builds the pose of `source` (for example `Sites/A`) from one telemetry row, such as `df.row(i, named=True)`.

        Reads the seven columns `Sites/A/xpos:x` through `Sites/A/quat:z` (the names come from `Column`, the same grammar the writer uses, so they cannot drift) and raises a `ValueError` naming every missing one. The quaternion is taken by column name, so the `w, x, y, z` order is the MJCF one regardless of how the frame is laid out. For a whole trajectory use `MojoNamespace.pose_arrays`, which avoids building a model per row.

        Returns:
            The pose.

        """
        pos_names, quat_names = pose_column_names(source, pos_channel, quat_channel)
        if error := pose_missing_error(source, row, pos_channel, quat_channel):
            raise error
        return cls(
            pos=np.array([row[n] for n in pos_names], dtype=float),
            quat=np.array([row[n] for n in quat_names], dtype=float),
        )


class PoseEuler(PoseBase, Euler):
    """A full pose defined by a position and Euler angles."""

    attributes = (*PoseBase.attributes, *Euler.attributes)


class PoseAxisAngle(PoseBase, AxisAngle):
    """A full pose defined by a position and an axis-angle."""

    attributes = (*PoseBase.attributes, *AxisAngle.attributes)


class PoseXYAxes(PoseBase, XYAxes):
    """A full pose defined by a position and XY axes."""

    attributes = (*PoseBase.attributes, *XYAxes.attributes)


class PoseZAxis(PoseBase, ZAxis):
    """A full pose defined by a position and a Z axis."""

    attributes = (*PoseBase.attributes, *ZAxis.attributes)


# Unified type for MJCF elements that support any orientation type
AnyPose = Annotated[
    PoseQuat | PoseAxisAngle | PoseEuler | PoseXYAxes | PoseZAxis,
    Field(discriminator="type"),
]
"""Discriminated union for type hinting the various types of Orientations."""
