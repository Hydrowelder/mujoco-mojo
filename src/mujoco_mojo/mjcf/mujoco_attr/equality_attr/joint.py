# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<joint>` equality constraint."""

from __future__ import annotations

import numpy as np

from pydantic import Field

from mujoco_mojo.mjcf.mujoco_attr.equality_attr.equality_base import EqualityBase
from mujoco_mojo.typing import JointName, PartialVec5

__all__ = ["EqualityJoint"]


class EqualityJoint(EqualityBase):
    """This element constrains the position or angle of one joint to be a quartic polynomial of another joint. Only scalar joint types (slide and hinge) can be used."""

    tag = "joint"
    attributes = (*EqualityBase.attributes, "joint1", "joint2", "polycoef")

    joint1: JointName = Field(strict=True)
    """Name of the first joint."""

    joint2: JointName | None = Field(default=None, strict=True)
    """Name of the second joint. If this attribute is omitted, the first joint is fixed to a constant."""

    polycoef: PartialVec5 = np.array((0, 1, 0, 0, 0))
    """Coefficients a0...a4 of the quartic polynomial. If the joint values of joint1 and joint2 are respectively yy and xx, and their reference positions (corresponding to the joint values in the initial model configuration) are y0 and x0, the constraint is:

    > `y-y0 = a0 + a1(x-x0) + a2(x-x0)^2 + a3(x-x0)^3 + a4(x-x0)^4`

    Omitting joint2 is equivalent to setting x=x0, in which case the constraint is y=y0+a0.
    """
