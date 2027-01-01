# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<site>` element of a spatial tendon."""

from __future__ import annotations

from pydantic import Field

from mujoco_mojo.mjcf.xml_model import XMLModel
from mujoco_mojo.typing import SiteName

__all__ = ["SpatialSite"]


class SpatialSite(XMLModel):
    """This attribute specifies a site that the tendon path has to pass through. Recall that sites are rigidly attached to bodies."""

    tag = "site"

    attributes = ("site", "capstan")

    site: SiteName = Field(strict=True)
    """The name of the site that the tendon must pass through."""

    capstan: float = 0
    """Capstan friction coefficient `mu` at this site. When positive, the tensions of the tendon on the two sides of the site can differ by up to a factor `e^(mu * theta)`, where `theta` is the angle through which the tendon turns at the site. Not allowed on the first and last site of the path; the requirements on the tendon are listed in capstan friction. See panel (a) of the capstan friction figure."""
