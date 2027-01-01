# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""What the sensors that measure between geoms have in common."""

from __future__ import annotations

from abc import ABC
from typing import Self

from pydantic import Field, model_validator

from mujoco_mojo.mjcf.mujoco_attr.sensor_attr.base import SensorBase
from mujoco_mojo.typing import (
    BodyName,
    GeomName,
    SiteName,
)
from mujoco_mojo.utils.log import get_logger

logger = get_logger(__name__)

__all__ = ["SensorCollisionBase"]


class SensorCollisionBase(SensorBase, ABC):
    """This is a base class for collision sensors.

    MuJoCo can simulate a wide variety of sensors as described in the sensor element below. User sensor types can also be defined, and are evaluated by the callback mjcb_sensor. Sensors do not affect the simulation. Instead their outputs are copied in the array mjData.sensordata and are available for user processing.
    """

    tag = ""

    attributes = (
        *SensorBase.attributes,
        "geom1",
        "geom2",
        "body1",
        "body2",
        "site1",
        "site2",
    )

    cutoff: float = 0  # included again for the change in docstring
    """For most sensors, the cutoff attribute simply defines a clipping operation on sensor values. For collision sensors, it defines the maximum distance at which collisions will be detected, corresponding to the dismax argument of mj_geomDistance. For example, at the default value of 0, only negative distances (corresponding to geom-geom penetration) will be reported by sensor/distance. In order to determine collision properties of non-penetrating geom pairs, a positive cutoff is required.

    !!! warning "different (correct) behavior under `nativeccd`"
        As explained in Collision Detection, distances are inaccurate when using the legacy CCD pipeline, and its use is discouraged.
    """

    geom1: GeomName | None = Field(default=None, strict=True)
    """Name of the first geom. Exactly one of (`geom1`, `body1`, `site1`) must be specified.

    For all 3 collision sensor types, each colliding shape can be specified explicitly using `geom1`/`geom2` or `site1`/`site2`, or implicitly using `body1`/`body2`. In the body case the sensor iterates over all geoms of the specified body or bodies (mixed specifications like `geom1`, `site2` or `body1`, `site2` are allowed), and selects the pair with the smallest signed distance. Sites must be compact convex shapes (sphere, capsule, ellipsoid, cylinder, box, or mesh) and cannot be paired with hfield or SDF geoms. Pairs involving a site always use native CCD, even when `nativeccd` is disabled."""

    geom2: GeomName | None = Field(default=None, strict=True)
    """Name of the second geom. Exactly one of (`geom2`, `body2`, `site2`) must be specified.

    For all 3 collision sensor types, each colliding shape can be specified explicitly using `geom1`/`geom2` or `site1`/`site2`, or implicitly using `body1`/`body2`. In the body case the sensor iterates over all geoms of the specified body or bodies (mixed specifications like `geom1`, `site2` or `body1`, `site2` are allowed), and selects the pair with the smallest signed distance. Sites must be compact convex shapes (sphere, capsule, ellipsoid, cylinder, box, or mesh) and cannot be paired with hfield or SDF geoms. Pairs involving a site always use native CCD, even when `nativeccd` is disabled."""

    body1: BodyName | None = Field(default=None, strict=True)
    """Name of the first body. Exactly one of (`geom1`, `body1`, `site1`) must be specified.

    For all 3 collision sensor types, each colliding shape can be specified explicitly using `geom1`/`geom2` or `site1`/`site2`, or implicitly using `body1`/`body2`. In the body case the sensor iterates over all geoms of the specified body or bodies (mixed specifications like `geom1`, `site2` or `body1`, `site2` are allowed), and selects the pair with the smallest signed distance. Sites must be compact convex shapes (sphere, capsule, ellipsoid, cylinder, box, or mesh) and cannot be paired with hfield or SDF geoms. Pairs involving a site always use native CCD, even when `nativeccd` is disabled."""

    body2: BodyName | None = Field(default=None, strict=True)
    """Name of the second body. Exactly one of (`geom2`, `body2`, `site2`) must be specified.

    For all 3 collision sensor types, each colliding shape can be specified explicitly using `geom1`/`geom2` or `site1`/`site2`, or implicitly using `body1`/`body2`. In the body case the sensor iterates over all geoms of the specified body or bodies (mixed specifications like `geom1`, `site2` or `body1`, `site2` are allowed), and selects the pair with the smallest signed distance. Sites must be compact convex shapes (sphere, capsule, ellipsoid, cylinder, box, or mesh) and cannot be paired with hfield or SDF geoms. Pairs involving a site always use native CCD, even when `nativeccd` is disabled."""

    site1: SiteName | None = Field(default=None, strict=True)
    """Name of the first site. Exactly one of (`geom1`, `body1`, `site1`) must be specified.

    For all 3 collision sensor types, each colliding shape can be specified explicitly using `geom1`/`geom2` or `site1`/`site2`, or implicitly using `body1`/`body2`. In the body case the sensor iterates over all geoms of the specified body or bodies (mixed specifications like `geom1`, `site2` or `body1`, `site2` are allowed), and selects the pair with the smallest signed distance. Sites must be compact convex shapes (sphere, capsule, ellipsoid, cylinder, box, or mesh) and cannot be paired with hfield or SDF geoms. Pairs involving a site always use native CCD, even when `nativeccd` is disabled."""

    site2: SiteName | None = Field(default=None, strict=True)
    """Name of the second site. Exactly one of (`geom2`, `body2`, `site2`) must be specified.

    For all 3 collision sensor types, each colliding shape can be specified explicitly using `geom1`/`geom2` or `site1`/`site2`, or implicitly using `body1`/`body2`. In the body case the sensor iterates over all geoms of the specified body or bodies (mixed specifications like `geom1`, `site2` or `body1`, `site2` are allowed), and selects the pair with the smallest signed distance. Sites must be compact convex shapes (sphere, capsule, ellipsoid, cylinder, box, or mesh) and cannot be paired with hfield or SDF geoms. Pairs involving a site always use native CCD, even when `nativeccd` is disabled."""

    @model_validator(mode="after")
    def validate_targets(self) -> Self:
        """Requires exactly one object on each side."""
        if sum(t is not None for t in (self.geom1, self.body1, self.site1)) != 1:
            msg = "Exactly one of geom1, body1 or site1 must be specified"
            logger.error(msg)
            raise ValueError(msg)

        if sum(t is not None for t in (self.geom2, self.body2, self.site2)) != 1:
            msg = "Exactly one of geom2, body2 or site2 must be specified"
            logger.error(msg)
            raise ValueError(msg)

        return self
