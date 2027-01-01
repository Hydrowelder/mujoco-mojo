# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<tendonactuatorfrc>` sensor."""

from pydantic import Field

from mujoco_mojo.mjcf.mujoco_attr.sensor_attr.base import SensorBase
from mujoco_mojo.typing import TendonName

__all__ = ["SensorTendonactuatorfrc"]


class SensorTendonactuatorfrc(SensorBase):
    """This element creates an actuator force sensor, measured at a tendon. The quantity being sensed is the total force contributed by all actuators to a single tendon. This type of sensor is important when multiple actuators act on a single tendon. See Force limits for details."""

    tag = "tendonactuatorfrc"

    attributes = (
        *SensorBase.attributes,
        "tendon",
    )

    tendon: TendonName = Field(strict=True)
    """The tendon where actuator forces will be sensed."""
