# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<edge>` element of a flex."""

from __future__ import annotations

from mujoco_mojo.mjcf.xml_model import XMLModel

__all__ = ["FlexEdge"]


class FlexEdge(XMLModel):
    """This element adjusts the passive or constraint properties of all edges of the flex. A flex edge can have a damping passive force and an equality constraint associated with it, resulting in edge constraint forces. In the latter case, passive forces are usually unnecessary. For a 1D flex, an edge can also have a passive stiffness, while Solid or Membrane first-party plugins can be used for the 2D and 3D case, respectively. which would generally make edge constraints unnecessary. However these are modeling choices left to the user. MuJoCo allows all these mechanisms to be combined as desired."""

    tag = "edge"

    attributes = ("stiffness", "damping")

    stiffness: float = 0
    """Stiffness of all edges. Only for 1D flex. Integrated explicitly; not supported by the discrete integrator (use elasticity or edge equality instead)."""

    damping: float = 0
    """Damping of all edges. Integrated explicitly; not supported by the discrete integrator (use elasticity/damping instead)."""
