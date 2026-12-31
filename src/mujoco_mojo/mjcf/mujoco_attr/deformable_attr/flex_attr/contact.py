# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<contact>` element of a flex."""

from __future__ import annotations

from copy import deepcopy
from typing import Literal

from pydantic import Field

from mujoco_mojo.mjcf.mujoco_attr.body_attr.geom import GeomBase
from mujoco_mojo.mjcf.xml_model import XMLModel
from mujoco_mojo.typing import (
    AdhesionSide,
    PartialVec2,
    PartialVec3,
    PartialVec5,
    SelfCollide,
)

__all__ = ["FlexContact"]


class FlexContact(XMLModel):
    """This element adjusts the contact properties of the flex. It is mostly identical to geom contact properties, with some extensions specific to flexes."""

    tag = "contact"

    attributes = (
        "selfcollide",
        "activelayers",
        "contype",
        "conaffinity",
        "condim",
        "priority",
        "friction",
        "solmix",
        "solref",
        "solimp",
        "margin",
        "gap",
        "adhesion",
        "adhesionside",
        "ipc",
    )

    selfcollide: SelfCollide = SelfCollide.AUTO
    """This determines the strategy for midphase collision pruning of element pairs belonging to the same flex. none means flex elements cannot collide with each other. narrow means narrow phase only (i.e. all pairs are checked). This is a diagnostic tool and is never a good idea in practice. bvh and sap refer to bounding volume hierarchies and sweep-and-prune (which are two different strategies for midphase collision pruning). auto selects sap in 1D and 2D, and bvh in 3D. Which strategy performs better depends on the specifics of the model. The automatic setting is just a simple rule which we have found to perform well in general."""

    activelayers: int = 1
    """This only has an effect for 3D flexes. Each tetrahedron is labeled by the model compiler with an integer corresponding to (graph) distance to the outside surface of the flex. Thus outside-facing elements are in layer 0, their neighbors are in layer 1, etc. This attribute specifies how many layers will be allowed to participate in collisions. The default setting 1 means that only one layer (i.e. layer 0) can collide, with itself and with the rest of the world. This is usually sufficient, however if the outer layer is composed of small tetrahedra, another body can "pierce" it and get stuck. In that case the value should be increased."""

    contype: int = Field(
        default_factory=lambda: deepcopy(GeomBase.model_fields["contype"].default),
    )
    """Same meaning as regular geom attributes."""

    conaffinity: int = Field(
        default_factory=lambda: deepcopy(GeomBase.model_fields["conaffinity"].default),
    )
    """Same meaning as regular geom attributes."""

    condim: Literal[1, 3, 4, 6] = Field(
        default_factory=lambda: deepcopy(GeomBase.model_fields["condim"].default),
    )
    """Same meaning as regular geom attributes."""

    priority: int = Field(
        default_factory=lambda: deepcopy(GeomBase.model_fields["priority"].default),
    )
    """Same meaning as regular geom attributes."""

    friction: PartialVec3 = Field(
        default_factory=lambda: deepcopy(GeomBase.model_fields["friction"].default),
    )
    """Same meaning as regular geom attributes."""

    solmix: float | None = Field(
        None,
        deprecated="FlexContact.solmix is deprecated and MuJoCo ignores it. Set `Option.solmix` instead.",
    )
    """Same meaning as regular geom attributes."""

    solref: PartialVec2 = Field(
        default_factory=lambda: deepcopy(GeomBase.model_fields["solref"].default),
    )
    """Same meaning as regular geom attributes."""

    solimp: PartialVec5 = Field(
        default_factory=lambda: deepcopy(GeomBase.model_fields["solimp"].default),
    )
    """Same meaning as regular geom attributes."""

    margin: float = Field(
        default_factory=lambda: deepcopy(GeomBase.model_fields["margin"].default),
    )
    """Same meaning as regular geom attributes."""

    gap: float = Field(
        default_factory=lambda: deepcopy(GeomBase.model_fields["gap"].default),
    )
    """Same meaning as regular geom attributes."""

    adhesion: float = 0
    """Peak adhesive stress (in N/m^2) for IPC flex adhesion. Requires `ipc="true"` (or the deprecated `option/flag/ipc`) and is ignored otherwise; applies only to IPC-supported `dim >= 2` flexes (2D shells and interpolated 3D flexes, not 1D rods or non-interpolated 3D flexes). When positive, activates a piecewise-quadratic cohesive potential across a detachment zone of width `gap` beyond the contact standoff (defaulting to twice the IPC detection band when `gap` is `0`), and couples tangential shear adhesion into lagged Coulomb friction when `condim >= 3`. Adhesion applies against static geoms (`body_weldid == 0`) and other flexes (not moving rigid bodies), latches upon physical contact, and exerts zero attractive force on approach before contact is established. Contact `priority` is respected as in standard contact parameter mixing: a higher-priority geom or flex overrides the lower-priority surface (so a non-stick release liner with higher `priority` and `adhesion="0"` disables adhesion), while equal priorities sum flex and geom forces on flex-geom pairs (`flex_adhesion * area + geom_adhesion`, where `geom/adhesion` is a mesh-dependent per-vertex force in N using `geom/gap` as its detachment range, while `flex_adhesion` is stress in N/m^2 multiplied by dual vertex area) and take the stronger surface on flex-flex pairs. Note that setting `gap` also expands non-IPC contact detection buffers for the flex."""

    adhesionside: AdhesionSide = AdhesionSide.BOTH
    """Sticky face selector for 2D IPC flex adhesion: `both` makes both faces sticky, `pos` makes the `+n` winding face sticky, and `neg` makes the `-n` face sticky."""

    ipc: bool = False
    """Enables IPC contact for this flex (requires `integrator="discrete"` and `solver="Newton"` or `"CG"`, without `fwdinv` or `sleep`). The default `false` uses standard constraint-solver contacts so IPC and constraint-solved flexes can coexist in the same model. Setting `true` resolves self-contacts, contacts with other IPC flexes, and contacts with supported static geoms via IPC for supported flex types (`dim="2"`, interpolated `dim="3"`, and positive-radius circular `dim="1"`); setting `true` on an unsupported flex type is a compile error. To enable IPC for all flexes in a model or default class, set `<default><flex><contact ipc="true"/></flex></default>`. The deprecated model-wide `<flag ipc="enable"/>` overrides `ipc="false"` for backward compatibility and will be removed in a future release."""
