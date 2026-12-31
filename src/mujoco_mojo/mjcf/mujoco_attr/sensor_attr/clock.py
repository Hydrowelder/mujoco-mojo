# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<clock>` sensor."""

from mujoco_mojo.mjcf.mujoco_attr.sensor_attr.base import SensorBase

__all__ = ["SensorClock"]


class SensorClock(SensorBase):
    """This element creates sensor that returns the simulation time."""

    tag = "clock"

    attributes = (*SensorBase.attributes,)
