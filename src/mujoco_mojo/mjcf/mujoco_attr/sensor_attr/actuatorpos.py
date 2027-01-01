# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<actuatorpos>` sensor."""

from pydantic import Field

from mujoco_mojo.mjcf.mujoco_attr.sensor_attr.base import SensorBase
from mujoco_mojo.typing import ActuatorName

__all__ = ["SensorActuatorpos"]


class SensorActuatorpos(SensorBase):
    """This element creates an actuator length sensor. Recall that each actuator has a transmission which has length. This sensor can be attached to any actuator. Its output is scalar."""

    tag = "actuatorpos"

    attributes = (
        *SensorBase.attributes,
        "actuator",
    )

    actuator: ActuatorName = Field(strict=True)
    """The actuator whose transmission's length will be sensed. The sensor output is copied from mjData.actuator_length."""
