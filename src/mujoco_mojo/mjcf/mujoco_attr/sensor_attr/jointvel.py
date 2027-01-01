# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<jointvel>` sensor."""

from pydantic import Field

from mujoco_mojo.mjcf.mujoco_attr.sensor_attr.base import SensorBase
from mujoco_mojo.typing import JointName

__all__ = ["SensorJointvel"]


class SensorJointvel(SensorBase):
    """This element creates a joint velocity sensor. It can be attached to scalar joints (slide or hinge). Its output is scalar."""

    tag = "jointvel"

    attributes = (
        *SensorBase.attributes,
        "joint",
    )

    joint: JointName = Field(strict=True)
    """The joint whose velocity will be sensed. Only scalar joints can be referenced here. The sensor output is copied from mjData.qvel."""
