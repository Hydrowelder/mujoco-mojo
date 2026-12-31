# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<framepos>` sensor."""

from mujoco_mojo.mjcf.mujoco_attr.sensor_attr.base import SensorBase
from mujoco_mojo.typing import SensorAttachableName, SensorObjectType

__all__ = ["SensorFramepos"]


class SensorFramepos(SensorBase):
    """This element creates a sensor that returns the 3D position of the spatial frame of the object, in global coordinates or optionally with respect to a given frame-of-reference."""

    tag = "framepos"

    attributes = (*SensorBase.attributes, "objtype", "objname", "reftype", "refname")

    objtype: SensorObjectType
    """The type of object to which the sensor is attached. This must be an object type that has a spatial frame. "body" refers to the inertial frame of the body, while "xbody" refers to the regular frame of the body (usually centered at the joint with the parent body)."""

    objname: SensorAttachableName
    """The name of the object to which the sensor is attached."""

    reftype: SensorObjectType | None = None
    """The type of object to which the frame-of-reference is attached. The semantics are identical to the objtype attribute. If reftype and refname are given, the sensor values will be measured with respect to this frame. If they are not given, sensor values will be measured with respect to the global frame."""

    refname: SensorAttachableName | None = None
    """The name of the object to which the frame-of-reference is attached."""
