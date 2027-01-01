# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<tendon>` equality constraint."""

from __future__ import annotations

import numpy as np

from pydantic import Field

from mujoco_mojo.mjcf.mujoco_attr.equality_attr.equality_base import EqualityBase
from mujoco_mojo.typing import PartialVec5, TendonName

__all__ = ["EqualityTendon"]


class EqualityTendon(EqualityBase):
    """This element constrains the length of one tendon to be a quartic polynomial of another tendon."""

    tag = "tendon"
    attributes = (*EqualityBase.attributes, "tendon1", "tendon2", "polycoef")

    tendon1: TendonName = Field(strict=True)
    """Name of the first tendon."""

    tendon2: TendonName | None = Field(default=None, strict=True)
    """Name of the second tendon. If this attribute is omitted, the first tendon is fixed to a constant."""

    polycoef: PartialVec5 = np.array((0, 1, 0, 0, 0))
    """Same as in the EqualityJoint element, but applied to tendon lengths instead of joint positions."""
