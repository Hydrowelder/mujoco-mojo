# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""Defines child attributes of the Body class."""

from .attach import Attach
from .camera import Camera
from .flexcomp import FlexComp
from .flexcomp_attr import (
    FlexCompContact,
    FlexCompEdge,
    FlexCompElasticity,
    FlexCompPin,
)
from .free_joint import FreeJoint
from .geom import (
    AnyGeom,
    GeomBox,
    GeomCapsule,
    GeomCylinder,
    GeomEllipsoid,
    GeomHField,
    GeomMesh,
    GeomPlane,
    GeomSDF,
    GeomSphere,
)
from .inertial import Inertial
from .joint import Joint
from .light import Light
from .site import (
    AnySite,
    SiteBox,
    SiteCapsule,
    SiteCylinder,
    SiteEllipsoid,
    SiteMesh,
    SiteSphere,
)

__all__ = [
    "AnyGeom",
    "AnySite",
    "Attach",
    "Camera",
    "FlexComp",
    "FlexCompContact",
    "FlexCompEdge",
    "FlexCompElasticity",
    "FlexCompPin",
    "FreeJoint",
    "GeomBox",
    "GeomCapsule",
    "GeomCylinder",
    "GeomEllipsoid",
    "GeomHField",
    "GeomMesh",
    "GeomPlane",
    "GeomSDF",
    "GeomSphere",
    "Inertial",
    "Joint",
    "Light",
    "SiteBox",
    "SiteCapsule",
    "SiteCylinder",
    "SiteEllipsoid",
    "SiteMesh",
    "SiteSphere",
]
