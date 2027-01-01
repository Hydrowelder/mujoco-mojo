# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<subtreecom>` sensor."""

from pydantic import Field

from mujoco_mojo.mjcf.mujoco_attr.sensor_attr.base import SensorBase
from mujoco_mojo.typing import BodyName

__all__ = ["SensorSubtreecom"]


class SensorSubtreecom(SensorBase):
    """This element creates sensor that returns the center of mass of the kinematic subtree rooted at a specified body, in global coordinates."""

    tag = "subtreecom"

    attributes = (
        *SensorBase.attributes,
        "body",
    )

    body: BodyName = Field(strict=True)
    """Name of the body where the kinematic subtree is rooted."""
