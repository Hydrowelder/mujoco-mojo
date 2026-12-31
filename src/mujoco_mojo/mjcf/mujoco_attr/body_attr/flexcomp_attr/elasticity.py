# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<elasticity>` element of a flexcomp."""

from copy import deepcopy

import numpy as np
from pydantic import Field

from mujoco_mojo.mjcf.mujoco_attr.deformable_attr.flex_attr.elasticity import (
    FlexElasticity,
)
from mujoco_mojo.mjcf.xml_model import XMLModel
from mujoco_mojo.typing import FlexElastic2D, FlexSection, PartialVec2, Vec2


class FlexCompElasticity(XMLModel):
    """The elastic properties of the flex that a flexcomp creates."""

    tag = "elasticity"

    attributes = (
        "young",
        "poisson",
        "shear",
        "damping",
        "thickness",
        "yield_",
        "elastic2d",
        "section",
        "sectionsize",
    )

    young: float | Vec2 = Field(
        default_factory=lambda: deepcopy(FlexElasticity.model_fields["young"].default),
    )
    """Same as in flex/elasticity. All attributes are passed through to the automatically-generated flex."""

    poisson: float = Field(
        default_factory=lambda: deepcopy(
            FlexElasticity.model_fields["poisson"].default,
        ),
    )
    """Same as in flex/elasticity. All attributes are passed through to the automatically-generated flex."""

    shear: float = 0
    """Same as in flex/elasticity. All attributes are passed through to the automatically-generated flex."""

    damping: float = Field(
        default_factory=lambda: deepcopy(
            FlexElasticity.model_fields["damping"].default,
        ),
    )
    """Same as in flex/elasticity. All attributes are passed through to the automatically-generated flex."""

    thickness: float = Field(
        default_factory=lambda: deepcopy(
            FlexElasticity.model_fields["thickness"].default,
        ),
    )
    """Same as in flex/elasticity. All attributes are passed through to the automatically-generated flex."""

    yield_: PartialVec2 = np.array((0, 0))
    """Same as in flex/elasticity. All attributes are passed through to the automatically-generated flex."""

    elastic2d: FlexElastic2D = Field(
        default_factory=lambda: deepcopy(
            FlexElasticity.model_fields["elastic2d"].default,
        ),
    )
    """Same as in flex/elasticity. All attributes are passed through to the automatically-generated flex."""

    section: FlexSection = Field(
        default_factory=lambda: deepcopy(
            FlexElasticity.model_fields["section"].default,
        ),
    )
    """Same as in flex/elasticity. All attributes are passed through to the automatically-generated flex."""

    sectionsize: Vec2 = Field(
        default_factory=lambda: deepcopy(
            FlexElasticity.model_fields["sectionsize"].default,
        ),
    )
    """Same as in flex/elasticity. All attributes are passed through to the automatically-generated flex."""
