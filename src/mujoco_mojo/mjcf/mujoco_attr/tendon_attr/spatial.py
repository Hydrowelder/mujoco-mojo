# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<spatial>` tendon."""

from __future__ import annotations

import numpy as np
from pydantic import ConfigDict, Field

from mujoco_mojo.mjcf.mujoco_attr.tendon_attr.spatial_attr.geom import SpatialGeom
from mujoco_mojo.mjcf.mujoco_attr.tendon_attr.spatial_attr.pulley import SpatialPulley
from mujoco_mojo.mjcf.mujoco_attr.tendon_attr.spatial_attr.site import SpatialSite
from mujoco_mojo.mjcf.mujoco_attr.tendon_attr.tendon_base import TendonBase
from mujoco_mojo.typing import (
    ActuatorForceLimited,
    MaterialName,
    TendonRef,
    Vec2,
    Vec4,
)
from mujoco_mojo.utils.utils import is_empty_list

__all__ = ["Spatial"]


class Spatial(TendonBase):
    """This element creates a spatial tendon, which is a minimum-length path passing through specified via-points and wrapping around specified obstacle geoms. The objects along the path are defined with the sub-elements site and geom below. One can also define pulleys which split the path in multiple branches. Each branch of the tendon path must start and end with a site. Obstacle geoms are either separated by sites, or form a wrapping chain of consecutive cylinders; both cases are solved without an iterative solver at the tendon level. This example illustrates a multi-branch tendon acting as a finger extensor, with a counter-weight instead of an actuator: tendon.xml. See Tendon wrapping for an overview.

    A cylinder on a hinge can also act as a spool, which the tendon is anchored to and winds around by any number of turns, like the drum of a winch. See the turns attribute of the geom sub-element.

    A second form of wrapping is where the tendon is constrained to pass through a geom rather than wrap around it. This is enabled automatically when a sidesite is specified and its position is inside the volume of the obstacle geom.

    **Visualization:** Tendon paths are visualized as in the image above, respecting the width, material and rgba attributes below. A special kind of visualization is used for unactuated 2-point tendons with range or springlength of the form [0 X], with positive X. Such tendons act like a cable, applying force only when stretched (including damped cables, whose damper does not act while slack). Therefore when not stretched, they are drawn as a catenary of length X, as in the clip on the right of this example model.
    """

    model_config = ConfigDict(extra="forbid")

    tag = "spatial"

    attributes = (
        *TendonBase.attributes,
        "actuatorfrclimited",
        "actuatorfrcrange",
        "tensionref",
        "width",
        "material",
        "rgba",
        "armature",
    )

    children = ("path",)
    """The fields written as child elements."""

    actuatorfrclimited: ActuatorForceLimited = ActuatorForceLimited.AUTO
    """This attribute specifies whether actuator forces acting on the tendon should be clamped. See Force limits for details. This attribute interacts with the actuatorfrcrange attribute. If this attribute is "false", actuator force clamping is disabled. If it is "true", actuator force clamping is enabled. If this attribute is "auto", and autolimits is set in compiler, actuator force clamping will be enabled if actuatorfrcrange is defined."""

    actuatorfrcrange: Vec2 = np.array((0, 0))
    """Range for clamping total actuator forces acting on this tendon. See Force limits for details; to limit several commands of one physical actuator, prefer a single multi-input actuator such as pid with forcerange. The compiler expects the lower bound to be nonpositive and the upper bound to be nonnegative. Setting this attribute without specifying actuatorfrclimited is an error if compiler-autolimits is "false"."""

    tensionref: TendonRef = TendonRef.MEAN
    """With capstan friction, the tension of the tendon changes at each frictional bend. This attribute selects the reference tension that the scalar force of the tendon sets; friction determines the tensions around it. `mean` is the average tension over the length of the tendon, not counting turns wound on a spool, which is unchanged when the path is reversed; `first` and `last` are the tensions at the start and at the end of the path. The attribute has no effect without capstan friction. See panel (c) of the capstan friction figure."""

    width: float = 0.003
    """Radius of the cross-section area of the spatial tendon, used for rendering. Parts of the tendon that wrap around geom obstacles are rendered with reduced width."""

    material: MaterialName | None = Field(default=None, strict=True)
    """Material used to set the appearance of the tendon."""

    rgba: Vec4 = np.array((0.5, 0.5, 0.5, 1))
    """Color and transparency of the tendon. When this value is different from the internal default, it overrides the corresponding material properties. If a material is unspecified and rgba has the default value, limited tendons whose length exceeds the limit are recolored using the value of the constraint impedance dd to mix the default color and rgba/constraint."""

    armature: float = 0
    """Inertia associated with changes in tendon length. Setting this attribute to a positive value mm adds a kinetic energy term `1/2mv^2`, where v is the tendon velocity. Tendon inertia is most valuable when modeling the armature inertia in a linear actuator which contains a spinning element or the inertial motion of a fluid in a linear hydraulic actuator. In the illustration, we compare (left) a 3-dof system with a "tendon" implemented with a rotational joint and a slider joint with armature, attached to the world with a connect constraint and (right) an equivalent 1-dof model with an armature-bearing tendon. Like joint armature, this added inertia is only associated with changes in tendon length, and would not affect the dynamics of a moving fixed-length tendon. Because the tendon Jacobian J is position-dependent, tendon armature leads to an additional bias-force term `c = m * J * J_dot ^ T * q_dot`. Tendon armature is not supported on spatial tendons with geom wrapping. When a tendon's DOFs span multiple kinematic branches or trees, inertial coupling between branches is not included in the inertia matrix (each branch still receives its own contribution) and the compiler emits a warning."""

    path: list[SpatialSite | SpatialGeom | SpatialPulley] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """The sites, wrapping geoms, and pulleys of the tendon, in the order the tendon passes them."""
