# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<joint>` element of a fixed tendon."""

from __future__ import annotations

from pydantic import Field

from mujoco_mojo.mjcf.xml_model import XMLModel
from mujoco_mojo.typing import JointName

__all__ = ["TendonJoint"]


class TendonJoint(XMLModel):
    """This element adds a joint to the computation of the fixed tendon length. The position or angle of each included joint is multiplied by the corresponding coef value, and added up to obtain the tendon length."""

    tag = "joint"

    attributes = ("joint", "coef")

    joint: JointName = Field(strict=True)
    """Name of the joint to be added to the fixed tendon. Only scalar joints (slide and hinge) can be referenced here."""

    coef: float
    """Scalar coefficient multiplying the position or angle of the specified joint."""
