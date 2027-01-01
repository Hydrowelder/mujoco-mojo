# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<geom>` element of a spatial tendon."""

from __future__ import annotations

from pydantic import Field

from mujoco_mojo.mjcf.xml_model import XMLModel
from mujoco_mojo.typing import GeomName

__all__ = ["SpatialGeom"]


class SpatialGeom(XMLModel):
    """This element specifies a geom that acts as an obstacle for the tendon path. If the minimum-length path does not touch the geom it has no effect; otherwise the path wraps around the surface of the geom. Wrapping is computed analytically, which is why we restrict the geom types allowed here to spheres and cylinders. The latter are treated as having infinite length for tendon wrapping purposes. If a sidesite is defined, and its position is inside the geom, then the tendon is constrained to pass through the geom instead of passing around it.

    **Wrapping chains:** Consecutive cylinder geoms with no sites between them form a wrapping chain, which models a tendon running over several idlers, each of which it can lift off. The cylinders must have parallel axes and stay in one plane, and each geom in a wrapping chain needs a sidesite outside its cylinder, which selects the side of the geom that the tendon passes. See Wrapping chains and the wrapping chain figure for the path, the requirements and the limitations.
    """

    tag = "geom"

    attributes = ("geom", "sidesite", "turns", "capstan")

    geom: GeomName = Field(strict=True)
    """The name of a geom that acts as an obstacle for the tendon path. Only sphere and cylinder geoms can be referenced here."""

    sidesite: str | None = None
    """To prevent the tendon path from snapping from one side of the geom to the other as the model configuration varies, the user can define a preferred "side" of the geom. The tendon then goes around the geom the same way as the path from the first endpoint `p_1`, through the side site `s` (projected onto the surface of the geom), to the second endpoint `p_2`. If the straight segment between the endpoints already passes the geom that way, the tendon does not wrap. Formally, the tendon is the shortest path from `p_1` to `p_2` that is homotopic to the polyline `p_1 -> s -> p_2` in the wrapping plane with the geom removed, i.e., that has the same winding angle around the geom center.

    The tendon snaps off the geom when an endpoint crosses the ray opposite the side site, so side sites should be placed such that the endpoints do not cross this ray over the range of motion, typically near the middle of the wrapped arc. If the geom rotates, as a pulley on a hinge does, place the side site in a body that does not rotate with it; otherwise the rotation carries the side site around the geom and the tendon flips to the other side. Specifying a side site is often needed in practice. If the side site is inside the geom, the tendon is constrained to pass through the interior of the geom."""

    turns: float | None = None
    """If specified, the geom is a spool: a cylinder on a hinge joint that the tendon is anchored to and winds around by any number of turns, like the drum of a winch. The last joint of the geom's body must be a hinge parallel to the axis of the cylinder, and sidesite cannot be specified. The site before the geom is the anchor. It must be in the body of the geom and not on the axis of the cylinder. An anchor inside the cylinder is treated as on its surface while the tendon is wound; when paid out, the tendon runs straight from the anchor, so the length jumps at payout by the anchor's depth (put anchors on the surface). The element after the geom is either a site, the fairlead, which must be in a body that the hinge does not move and stay outside the infinite cylinder, or the first idler of a wrapping chain that starts at the spool and ends at the next site, where the idlers and the end site must be in bodies that the hinge does not move. The tendon follows the surface from the anchor around the cylinder and leaves it along the tangent to the fairlead, or along the common tangent to the first idler it touches. The turns are counted around the fairlead, or around the center of the first idler (see the spool figure). If the fairlead is displaced from the plane of the anchor along the axis of the cylinder, the turns form a helix. Rotating the hinge winds the tendon on or pays it out, with a moment arm equal to the radius of the cylinder. When all of it is paid out, the tendon starts straight from the anchor, and winds the other way if the rotation continues. See Spools for details and limitations.

    The value is the number of turns around the cylinder in the reference configuration qpos0. It is positive if the tendon, followed from the fairlead or the first idler to the anchor, turns around the hinge axis in the positive direction (by the right-hand rule). Positive turns are therefore those which a positive rotation of the hinge winds on, as in panel (a) of the spool figure. The path is the one with the nearest number of turns that the positions of the anchor and of the fairlead or the first idler allow, so the value only has to be accurate to within half a turn; 0 selects the shortest path."""

    capstan: float = 0
    """Capstan friction coefficient `mu` on this geom (sphere, cylinder, or wrapping-chain idler). When positive, the tensions of the tendon on the two sides of the geom can differ by up to a factor `e^(mu * theta)`, where `theta` is the angle through which the tendon turns on the geom, 0 while the tendon does not wrap it. Not allowed on a spool drum; the requirements on the tendon are listed in capstan friction. See panel (b) of the capstan friction figure."""
