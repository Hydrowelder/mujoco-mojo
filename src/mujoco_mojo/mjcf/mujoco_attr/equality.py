# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<equality>` element."""

from __future__ import annotations

from pydantic import Field

from mujoco_mojo.mjcf.mujoco_attr.equality_attr.connect import AnyEqualityConnect
from mujoco_mojo.mjcf.mujoco_attr.equality_attr.flex import EqualityFlex
from mujoco_mojo.mjcf.mujoco_attr.equality_attr.flexstrain import EqualityFlexStrain
from mujoco_mojo.mjcf.mujoco_attr.equality_attr.joint import EqualityJoint
from mujoco_mojo.mjcf.mujoco_attr.equality_attr.tendon import EqualityTendon
from mujoco_mojo.mjcf.mujoco_attr.equality_attr.weld import AnyEqualityWeld
from mujoco_mojo.mjcf.xml_model import XMLModel
from mujoco_mojo.utils.utils import is_empty_list

__all__ = ["Equality"]


class Equality(XMLModel):
    """This is a grouping element for equality constraints. It does not have attributes. See the Equality section of the Computation chapter for a detailed description of equality constraints. Several attributes are common to all equality constraint types, thus we document them only once, under the connect element."""

    tag = "equality"

    children = (
        "connects",
        "welds",
        "joints",
        "tendons",
        "flexes",
        "flexstrains",
    )
    """The fields written as child elements."""

    connects: list[AnyEqualityConnect] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """Connect elements assigned to Equality."""

    welds: list[AnyEqualityWeld] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """Weld elements assigned to Equality."""

    joints: list[EqualityJoint] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """Joint elements assigned to Equality."""

    tendons: list[EqualityTendon] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """Tendon elements assigned to Equality."""

    flexes: list[EqualityFlex] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """Flex elements assigned to Equality."""

    flexstrains: list[EqualityFlexStrain] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """Flexstrain elements assigned to Equality."""
