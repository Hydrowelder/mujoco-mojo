# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<subtreeangmom>` sensor."""

from pydantic import Field

from mujoco_mojo.mjcf.mujoco_attr.sensor_attr.base import SensorBase
from mujoco_mojo.typing import BodyName

__all__ = ["SensorSubtreeangmom"]


class SensorSubtreeangmom(SensorBase):
    """This element creates sensor that returns the angular momentum around the center of mass of the kinematic subtree rooted at a specified body, in global coordinates.

    The presence of this sensor in a model triggers a call to mj_subtreeVel during sensor computation.
    """

    tag = "subtreeangmom"

    attributes = (
        *SensorBase.attributes,
        "body",
    )

    body: BodyName = Field(strict=True)
    """Name of the body where the kinematic subtree is rooted."""
