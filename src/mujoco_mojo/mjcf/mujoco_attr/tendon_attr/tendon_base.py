# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""What both kinds of tendon have in common."""

from __future__ import annotations

from abc import ABC
from typing import ClassVar

import mujoco
import numpy as np

from pydantic import Field

from mujoco_mojo.mjcf.defaults import SOLIMP_DEFAULT, SOLREF_DEFAULT
from mujoco_mojo.mjcf.xml_model import XMLModel
from mujoco_mojo.typing import (
    PartialVec2,
    PartialVec3,
    PartialVec5,
    TendonLimited,
    TendonName,
    Vec2,
    VecN,
)

__all__ = ["TendonBase"]


class TendonBase(XMLModel, ABC):
    """Base model to be used for Tendons."""

    tag = ""

    attributes = (
        "name",
        "class_",
        "group",
        "limited",
        "range",
        "solreflimit",
        "solimplimit",
        "solreffriction",
        "solimpfriction",
        "margin",
        "frictionloss",
        "springlength",
        "stiffness",
        "springyield",
        "damping",
        "user",
    )

    _mjt_obj: ClassVar[mujoco.mjtObj | None] = mujoco.mjtObj.mjOBJ_TENDON

    name: TendonName | None = Field(default=None, strict=True)
    """Name of the tendon."""

    class_: str | None = None
    """Defaults class for setting unspecified attributes."""

    group: int = 0
    """Integer group to which the tendon belongs. This attribute can be used for custom tags. It is also used by the visualizer to enable and disable the rendering of entire groups of tendons."""

    limited: TendonLimited = TendonLimited.AUTO
    """If this attribute is "true", the length limits defined by the range attribute below are imposed by the constraint solver. If this attribute is "auto", and autolimits is set in compiler, length limits will be enabled if range is defined."""

    range: Vec2 = np.array((0, 0))
    """Range of allowed tendon lengths. Setting this attribute without specifying limited is an error, unless autolimits is set in compiler."""

    solreflimit: PartialVec2 = SOLREF_DEFAULT
    """Constraint solver parameters for simulating tendon limits. See Solver parameters."""

    solimplimit: PartialVec5 = SOLIMP_DEFAULT
    """Constraint solver parameters for simulating tendon limits. See Solver parameters."""

    solreffriction: PartialVec2 = SOLREF_DEFAULT
    """Constraint solver parameters for simulating dry friction in the tendon. See Solver parameters."""

    solimpfriction: PartialVec5 = SOLIMP_DEFAULT
    """Constraint solver parameters for simulating dry friction in the tendon. See Solver parameters."""

    margin: float = 0
    """The limit constraint becomes active when the absolute value of the difference between the tendon length and either limit of the specified range falls below this margin. Similar to contacts, the margin parameter is subtracted from the difference between the range limit and the tendon length. The resulting constraint distance is always negative when the constraint is active. This quantity is used to compute constraint impedance as a function of distance, as explained in Solver parameters."""

    frictionloss: float = 0
    """Friction loss caused by dry friction. To enable friction loss, set this attribute to a positive value."""

    springlength: PartialVec2 = np.array((-1, -1))
    """Spring resting position, can take either one or two values. If one value is given, it corresponds to the length of the tendon at rest. If it is -1, the tendon resting length is determined from the model reference configuration in mjModel.qpos0.

    Note that the default value of -1, which invokes the automatic length computation, was designed with spatial tendons in mind, which can only have nonegative length. In order to set the springlength of a fixed tendon to -1, use a nearby value like -0.99999.

    If two non-decreasing values are given, they define a dead-band range. If the tendon length is between the two values, the force is 0. If it is outside this range, the force behaves like a regular spring, with the rest-point corresponding to the nearest springlength value. A deadband can be used to define tendons whose limits are enforced by springs rather than constraints.

    A spatial tendon with a springlength of "0 L", L > 0, is a cable: its spring and damping combine into a pull-only tension that vanishes when the tendon is shorter than L. Such a cable needs positive stiffness: without it, it applies no force at all."""

    stiffness: PartialVec3 = np.array((0, 0, 0))
    """Tendon stiffness coefficients a,b,ca,b,c. A positive aa generates a linear spring force f(x)=-ax, acting along the tendon. Here xx is the tendon displacement defined by springlength.

    If the optional second and third components are set, they define a nonlinear polynomial spring force f(x)=-(ax+bx^2+cx^3). See Polynomial forces for details."""

    springyield: float = 0
    """Elastic yield threshold for the tendon spring. When positive, the tendon spring reference range is allocated in the mutable state vector `mjData.plastic` at offset `mjModel.tendon_plasticadr[i]` (2 entries, initialized from `mjModel.tendon_lengthspring`) and shifts permanently whenever the displacement outside the spring deadband exceeds springyield (ideal elasto-plasticity). For unilateral slack tendons with springlength="0 L" (L > 0), tensile yielding shifts only the upper bound L while keeping the lower bound pinned at 0. When 0 (default), plasticity is disabled (`mjModel.tendon_plasticadr[i] == -1`) and the spring is purely elastic; setting `mjModel.tendon_springyield[i] = 0` at runtime on an already-plastic tendon (`tendon_plasticadr[i] >= 0`) corresponds to zero yield threshold (full plastic slip)."""

    damping: PartialVec3 = np.array((0, 0, 0))
    """Damping coefficients a,b,ca,b,c. A positive aa produces the standard dissipative linear damping force f(v)=-av.

    If the optional second and third components are set, they define a nonlinear polynomial damping force f(v)=-(av+bv|v|+cv^3). Note the anti-symmetrization of the quadratic term, ensuring that the force is an odd function of velocity. See Polynomial forces for details."""

    user: VecN | None = None
    """See User parameters."""
